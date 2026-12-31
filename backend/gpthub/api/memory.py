"""Opt-in session memory for a single backend process. No client-supplied ACLs."""

import hashlib
import html
import re
from dataclasses import dataclass
from uuid import UUID

from gpthub.memory import MemoryAccessContext, MemoryResult, ScopeRef
from gpthub.memory.enums import MemoryIntent, MemoryStatus


@dataclass
class MemoryTurn:
    answer: str | None = None
    access: MemoryAccessContext | None = None
    result: MemoryResult | None = None


REVIEW_COMMAND = re.compile(
    r"^/memory\s+(approve|reject|replace)(?:\s+(.*))?$", re.IGNORECASE
)


def review(engine, access, command):
    action = command[1].casefold()
    args = (command[2] or "").split()
    if len(args) != (2 if action == "replace" else 1):
        return MemoryTurn("Неверное число идентификаторов. Откройте «Покажи память».")
    try:
        ids = [UUID(value) for value in args]
    except ValueError:
        return MemoryTurn("Неверный ID.")
    if action == "replace":
        result = engine.accept_replacement(ids[0], ids[1], access)
    elif action == "approve":
        result = engine.confirm(ids[0], access)
    else:
        result = engine.reject(ids[0], access)
    if not result:
        return MemoryTurn(
            "Запись недоступна или уже изменилась. Проверьте список памяти."
        )
    return MemoryTurn(
        "Предложение отклонено."
        if action == "reject"
        else "Изменение принято в памяти сеанса."
    )


def prepare_memory(engine, user_id, claims, query):
    """Only original text from a signed, saved user message is eligible."""
    if not engine or not isinstance(claims, dict) or not query:
        return MemoryTurn()
    if claims.get("saved") is not True or claims.get("allowed") is not True:
        return MemoryTurn()
    if claims.get("sha256") != hashlib.sha256(query.encode()).hexdigest():
        return MemoryTurn()
    if not all(
        isinstance(claims.get(k), str) and claims[k].strip()
        for k in ("chat_id", "message_id")
    ):
        return MemoryTurn()
    scope = ScopeRef(scope_type="user", scope_id=str(user_id))
    access = MemoryAccessContext(
        user_id=str(user_id),
        chat_id=claims["chat_id"],
        message_id=claims["message_id"],
        allowed_scopes=[scope],
        writable_scopes=[scope],
        mode="explicit",
    )
    command = REVIEW_COMMAND.fullmatch(query)
    if command:
        return review(engine, access, command)
    route = engine.router.route(query)
    if route.intent == MemoryIntent.SUPPRESS:
        if re.match(r"^(?:запомни|сохрани в памяти|remember)\b", query, re.IGNORECASE):
            return MemoryTurn("Ничего не сохранено по вашему запросу.")
        return MemoryTurn()
    if route.intent in (MemoryIntent.REMEMBER, MemoryIntent.CORRECT):
        observed = engine.observe(query, access, scope)
        if observed.failed_count or observed.degraded and not observed.saved_count:
            return MemoryTurn("Ошибка сохранения в памяти сеанса.")
        if observed.pending_count:
            return MemoryTurn(
                f"Сохранено в памяти процесса — {observed.saved_count}. Ожидают проверки — {observed.pending_count}. Откройте «Покажи память»."
            )
        if observed.saved_count:
            return MemoryTurn(
                f"В памяти текущего процесса сохранено фактов — {observed.saved_count}. После перезапуска они исчезнут."
            )
        if observed.ignored_count and "already_processed" not in observed.warnings:
            return MemoryTurn("Этот факт уже есть в памяти сеанса.")
        if "already_processed" in observed.warnings:
            return MemoryTurn("Это сообщение уже обработано. Повторных изменений нет.")
        return MemoryTurn(
            "Ничего не сохранено. Укажите факт отдельным утверждением без вопроса и секретных данных."
        )
    if route.intent == MemoryIntent.INSPECT:
        page = engine.inspect(
            access, statuses=[MemoryStatus.ACTIVE, MemoryStatus.PENDING], limit=100
        )
        rows = [
            f"• <code>{html.escape(r.content)}</code> ({r.logical_id})"
            for r in page.records
            if r.is_active()
        ]
        for record in page.records:
            if record.status != MemoryStatus.PENDING or not record.is_valid_at():
                continue
            target = record.metadata.get("conflict_target_id")
            command = (
                f"/memory replace {record.id} {target}"
                if target
                else f"/memory approve {record.id}"
            )
            rows.append(
                f"• Предложение <code>{html.escape(record.content)}</code>\nПринять — {command}\nОтклонить — /memory reject {record.id}"
            )
        return MemoryTurn(
            "Память сеанса, до 100 последних записей. Для удаления напишите «Забудь ID».\n"
            + "\n".join(rows)
            if rows
            else "В памяти сеанса нет доступных фактов."
        )
    if route.intent == MemoryIntent.FORGET:
        try:
            logical_id = UUID(route.payload)
        except ValueError:
            return MemoryTurn(
                "Уточните ID из списка «Покажи память». Команда удаления — «Забудь ID»."
            )
        result = engine.forget(logical_id, access)
        return MemoryTurn(
            "Все версии удалены из памяти сеанса."
            if result.success
            else "Доступная запись с этим ID не найдена."
        )
    result = engine.ask(query, access)
    return MemoryTurn(access=access, result=result)
