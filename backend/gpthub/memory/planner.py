"""Plan explicit property questions and resolve short follow-ups in the same chat."""

import re
from collections import OrderedDict
from dataclasses import dataclass
from threading import RLock
from time import monotonic
from uuid import UUID

from .enums import Cardinality, MemoryStatus
from .models import MemoryAccessContext, MemoryQuery, MemoryResult
from .properties import normalize_identifier


@dataclass(frozen=True)
class Focus:
    logical_id: UUID
    deadline: float


class WorkingMemory:
    """Bounded chat focus. No text or permissions are cached."""

    def __init__(self, config, clock=monotonic):
        self.capacity = config.working_memory_capacity
        self.ttl = config.working_memory_ttl
        self.clock = clock
        self._topics = OrderedDict()
        self._lock = RLock()

    def get(self, access: MemoryAccessContext):
        if not access.chat_id:
            return None
        key = (access.user_id, access.chat_id)
        with self._lock:
            focus = self._topics.get(key)
            if focus and focus.deadline > self.clock():
                self._topics.move_to_end(key)
                return focus.logical_id
            self._topics.pop(key, None)
            return None

    def set(self, access: MemoryAccessContext, logical_id: UUID | None):
        if not access.chat_id:
            return
        key = (access.user_id, access.chat_id)
        with self._lock:
            self._topics.pop(key, None)
            if logical_id is not None:
                self._topics[key] = Focus(logical_id, self.clock() + self.ttl)
            while len(self._topics) > self.capacity:
                self._topics.popitem(last=False)

    def forget(self, logical_id):
        with self._lock:
            for key, focus in list(self._topics.items()):
                if focus.logical_id == logical_id:
                    self._topics.pop(key)


class MemoryQueryPlanner:
    PREVIOUS = re.compile(
        r"\b(?:раньше|до этого|предыдущ\w*|прежде|previously|before that)\b",
        re.IGNORECASE,
    )
    FOLLOW_UP = re.compile(
        r"(?:а\s+)?(?:что было до этого|раньше|до этого|почему(?: поменяли| изменили)?|зачем|кто (?:поменял|изменил)|сейчас|теперь|какой размер сейчас|что сейчас|what about before|why)[?!. ]*",
        re.IGNORECASE,
    )

    def __init__(self, structured, config):
        self.structured = structured
        self.config = config

    def plan(self, query: MemoryQuery):
        planned = query.model_copy(deep=True)
        if "top_k" not in query.model_fields_set:
            planned.top_k = self.config.retrieval_top_k
        if not planned.predicate:
            fields = self.structured.detect_predicates(query.text)
            if len(fields) == 1 and not (query.categories or query.memory_types):
                planned.predicate = next(iter(fields))
        return planned

    def ask(self, engine, text: str, access: MemoryAccessContext):
        """Stateful entry point. Plain engine.recall always remains stateless."""
        query = self.plan(MemoryQuery(text=text))
        scopes = engine._readable_scopes(access)
        if not scopes:
            engine.working.set(access, None)
            return MemoryResult(query=query)
        if query.predicate in {"context_window", "embedding_model", "vector_database"}:
            match = re.search(
                r"\b(?:в|для)\s+(?:проект[еа]\s+)?([a-zA-Z][\w.-]*)",
                text,
                re.IGNORECASE,
            )
            if match:
                name = match[1].rstrip(".")
                shared = [
                    s
                    for s in scopes
                    if s.scope_type == "project"
                    and s.scope_id.casefold() == name.casefold()
                ]
                if shared:
                    query.scopes = shared
                    query.subject = "project"
                else:
                    query.subject = normalize_identifier(name)
        previous = self.PREVIOUS.search(text)
        focused = engine.working.get(access)
        follow = not query.predicate and self.FOLLOW_UP.fullmatch(text.strip())
        if follow:
            versions = (
                engine.repository.get_versions(focused, scopes=scopes)
                if focused
                else []
            )
            current = next((v for v in versions if v.is_active()), None)
            if not current or not current.key:
                engine.working.set(access, None)
                return self._empty(query, "no_active_topic")
            query.predicate = current.key.predicate
            query.subject = current.key.subject
            query.scopes = [current.scope]
        result = engine.recall(query, access)
        if follow:
            result.hits = [h for h in result.hits if h.record.logical_id == focused]
            result.diagnostics.returned_candidates = len(result.hits)
        if len(result.hits) != 1:
            engine.working.set(access, None)
            if previous or (
                query.predicate
                and len(result.hits) > 1
                and any(
                    h.record.key and h.record.key.cardinality == Cardinality.SINGLE
                    for h in result.hits
                )
            ):
                return self._empty(query, "ambiguous_or_missing_topic")
            return result
        current = result.hits[0].record
        if (
            not current.key
            or current.key.cardinality != Cardinality.SINGLE
            or not query.predicate
        ):
            engine.working.set(access, None)
            return self._empty(query, "no_previous_version") if previous else result
        engine.working.set(access, current.logical_id)
        if not previous:
            return result
        prior = (
            engine.repository.get(current.supersedes_id, scopes=[current.scope])
            if current.supersedes_id
            else None
        )
        if (
            not prior
            or prior.logical_id != current.logical_id
            or prior.status != MemoryStatus.SUPERSEDED
        ):
            return self._empty(query, "no_previous_version")
        historical = MemoryQuery(
            predicate=current.key.predicate,
            subject=current.key.subject,
            scopes=[current.scope],
            as_of=prior.valid_from,
            include_historical=True,
        )
        history = engine.recall(historical, access)
        history.hits = [hit for hit in history.hits if hit.record.id == prior.id]
        history.diagnostics.returned_candidates = len(history.hits)
        return history

    @staticmethod
    def _empty(query, reason):
        result = MemoryResult(query=query)
        result.diagnostics.warnings.append(reason)
        return result
