"""Разбор диалога Open WebUI для поиска и текстовой генерации.

Ход начинается с сообщения user. Только предыдущие реплики диалога
передаются поиску. Профиль и результаты инструментов идут в генерацию.
"""

import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field


logger = logging.getLogger(__name__)
MessageRole = Literal["system", "developer", "user", "assistant", "tool"]
TextMessage = dict[str, str]
TEXT_CONTENT_TYPES = ("text", "input_text", "output_text")
MEMORY_PREFIX = "Личные факты пользователя из памяти."


class Message(BaseModel):
    """Формат одного сообщения. Наличие вложений проверяет API."""

    role: MessageRole
    content: str | list[dict] | None = None
    tool_calls: list[dict] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None

    def text(self) -> str:
        if isinstance(self.content, str):
            return self.content
        return "\n".join(
            part["text"] for part in self.content or []
            if part.get("type") in TEXT_CONTENT_TYPES
            and isinstance(part.get("text"), str)
        )

    def has_text(self) -> bool:
        return bool(self.text().strip())

    def has_non_text_content(self) -> bool:
        return isinstance(self.content, list) and any(
            part.get("type") not in TEXT_CONTENT_TYPES for part in self.content
        )

    def as_text_message(self) -> TextMessage:
        return {"role": self.role, "content": self.text()}


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str | dict | None = None
    message_index: int = -1


@dataclass(frozen=True)
class ToolResult:
    call_id: str | None
    name: str | None
    content: str
    message_index: int
    current_turn: bool = False


@dataclass
class ParsedConversation:
    """Результат единственного разбора входного массива сообщений."""

    query: str
    history: list[TextMessage] = field(default_factory=list)
    system_messages: list[TextMessage] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)
    ordered_history: list[TextMessage] = field(default_factory=list)
    non_text_messages: int = 0
    memory: list[str] = field(default_factory=list)
    assistant_steps: dict[int, str] = field(default_factory=dict)

    @property
    def current_tool_results(self) -> list[ToolResult]:
        """Только однозначно связанные результаты текущего хода."""
        return [r for r in self.tool_results if r.current_turn]

    @property
    def has_memory(self) -> bool:
        return bool(self.memory)

    def generation_data(self) -> list[TextMessage]:
        """Данные для модели отдельно от истории и системных инструкций."""
        data = [{"type": "profile", "content": item} for item in self.memory]
        steps = {
            index: {"type": "assistant", "content": text}
            for index, text in self.assistant_steps.items()
        }
        for result in self.current_tool_results:
            # Адаптер Open WebUI мог уже добавить профиль в этот запрос.
            if self.has_memory and result.name == "recall_memories":
                continue
            steps[result.message_index] = {
                "type": "tool",
                "call_id": result.call_id or "",
                "name": result.name or "",
                "content": result.content,
            }
        data.extend(steps[index] for index in sorted(steps))
        return data


def extract_tool_calls(message: Message, *, message_index: int = -1) -> list[ToolCall]:
    """Принимаем только вызовы ассистента с непустыми ID и именем."""
    if message.role != "assistant":
        return []

    calls = []
    for raw in message.tool_calls:
        call_id = raw.get("id")
        function = raw.get("function")
        if not isinstance(call_id, str) or not call_id.strip():
            continue
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        arguments = function.get("arguments")
        if not isinstance(arguments, (str, dict)):
            arguments = None
        calls.append(ToolCall(call_id, name, arguments, message_index))
    return calls


def find_current_query(messages: list[Message]) -> int:
    """Последний user может содержать только файл. Проверка текста будет позже."""
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].role == "user":
            return index
    raise ValueError("Отсутствует сообщение пользователя")


def parse_messages(messages: list[Message]) -> ParsedConversation:
    """Не изменяет входные сообщения, не выполняет инструменты и поиск."""
    query_index = find_current_query(messages)
    turn = ParsedConversation(query=messages[query_index].text().strip())

    # Сначала узнаём все ID. Даже повтор после первого результата делает
    # связь неоднозначной. Старые вызовы не могут ответить на новый вопрос.
    for index, message in enumerate(messages):
        turn.tool_calls.extend(extract_tool_calls(message, message_index=index))
    counts = Counter(call.id for call in turn.tool_calls)
    unique = {call.id: call for call in turn.tool_calls if counts[call.id] == 1}
    answered: set[str] = set()

    for index, message in enumerate(messages):
        if message.has_non_text_content():
            turn.non_text_messages += 1
        if index == query_index:
            continue
        content = message.text()
        if not content.strip():
            continue

        role = message.role
        entry = {"role": role, "content": content}
        if role in ("system", "developer"):
            # Совместимость с форматом profile_memory.py до отдельного Memory Engine.
            if role == "system" and content.lstrip().startswith(MEMORY_PREFIX):
                if content not in turn.memory:
                    turn.memory.append(content)
            else:
                turn.system_messages.append(entry)
                turn.ordered_history.append(entry)
            continue

        if role == "tool":
            call = unique.get(message.tool_call_id)
            current = (
                call is not None
                and query_index < call.message_index < index
                and call.id not in answered
                and (not message.name or message.name == call.name)
            )
            if current:
                answered.add(call.id)
            # Для диагностики сохраняем и пропущенные результаты в объекте
            # запроса. Их содержимое не попадает в лог или в generation_data.
            turn.tool_results.append(ToolResult(
                call_id=message.tool_call_id,
                name=call.name if call else message.name,
                content=content,
                message_index=index,
                current_turn=current,
            ))
            continue

        if role == "assistant" and message.tool_calls:
            # Промежуточный текст сопровождает инструмент. В поиске он
            # не должен подменять итоговый ответ предыдущего хода.
            if index > query_index:
                turn.assistant_steps[index] = content
            continue

        if index < query_index:
            turn.history.append(entry)
            turn.ordered_history.append(entry)

    logger.debug(
        "Разбор хода | messages=%d history=%d calls=%d results=%d current=%d non_text=%d",
        len(messages), len(turn.history), len(turn.tool_calls), len(turn.tool_results),
        len(turn.current_tool_results), turn.non_text_messages,
    )
    return turn


def text_messages(messages: list[Message]) -> tuple[str, list[TextMessage]]:
    """Совместимость со старым текстовым клиентом. Для поиска используй turn.history."""
    turn = parse_messages(messages)
    history = [entry.copy() for entry in turn.ordered_history]
    data = turn.generation_data()
    if data:
        history.append({
            "role": "user",
            "content": "Дополнительные данные хода (JSON).\n" + json.dumps(data, ensure_ascii=False),
        })
    return turn.query, history
