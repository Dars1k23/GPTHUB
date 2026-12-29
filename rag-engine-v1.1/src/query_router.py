"""Conservative, deterministic routing. No LLM, scores or model calls."""
from dataclasses import dataclass
import re
from typing import Callable, Literal, TypeVar

Mode = Literal["dense", "bm25"]
T = TypeVar("T")

# Semantic intent wins over the presence of identifiers.
_SEMANTIC = re.compile(
    r"^(?:почему|зачем|как|что|чем|когда|объясни|объясните|расскажи|"
    r"сравни|опиши|поясни|why|how|what|when|explain|compare|describe)\b",
    re.IGNORECASE,
)
_EXPLANATION_LOOKUP = re.compile(
    r"^(?:найди(?:те)?|найти|покажи(?:те)?|отыщи|find|show|locate)\s+"
    r"(?:как|почему|что|объяснение|описание|информацию|обзор|how|why|what|"
    r"explanation|information|description|an overview)\b", re.IGNORECASE)
_LOOKUP = re.compile(
    r"\b(?:найди(?:те)?|найти|покажи(?:те)?|отыщи|поиск|ищи|"
    r"где\s+(?:упоминается|встречается|определена|определён|объявлен[ао]?|находится)|"
    r"find|locate|search|show|where\s+is)\b", re.IGNORECASE,
)
_EXACT_INTENT = re.compile(
    r"\b(?:точн\w*\s+(?:цитат\w*|фраз\w*|строк\w*|совпаден\w*)|"
    r"дословн\w*|exact\s+(?:phrase|match|quote|string)|verbatim|"
    r"имя\s+файла|название\s+файла)\b", re.IGNORECASE,
)
_LITERAL = re.compile(r'`[^`\n]+`|«[^»\n]+»|"[^"\n]+"')
_IDENTIFIER = re.compile(
    r"(?<![\w.])(?:[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+|"
    r"[A-Za-z][a-z0-9]+(?:[A-Z][A-Za-z0-9]+)+|"
    r"[A-Za-z_][\w-]*(?:\.[A-Za-z_][\w-]*)+|"
    r"(?:[A-Za-z_][\w.]*)\([^\n()]*\))(?!\w)"
)
_FILE = re.compile(r"(?<!\w)[\w-]+\.(?:py|js|ts|cpp|c|h|java|rs|go|swift|"
                   r"md|txt|pdf|docx|xlsx|csv|json|yaml|yml|sql|xml|html)\b", re.I)


@dataclass(frozen=True)
class RouteDecision:
    mode: Mode
    reason: str


@dataclass(frozen=True)
class RoutedResult:
    points: list
    requested: Mode
    selected: Mode
    reason: str
    fallback: bool = False


class QueryRouter:
    def route(self, query: str) -> RouteDecision:
        q = query.strip()
        if not q:
            raise ValueError("Empty query")
        if _SEMANTIC.match(q) or _EXPLANATION_LOOKUP.match(q):
            return RouteDecision("dense", "semantic_intent")
        if _EXACT_INTENT.search(q) or _LITERAL.fullmatch(q):
            return RouteDecision("bm25", "explicit_literal")
        if _IDENTIFIER.fullmatch(q) or _FILE.fullmatch(q):
            return RouteDecision("bm25", "standalone_identifier")
        if _LOOKUP.search(q) and (_LITERAL.search(q) or _IDENTIFIER.search(q) or _FILE.search(q)):
            return RouteDecision("bm25", "literal_lookup")
        return RouteDecision("dense", "semantic_default")

    def retrieve(
        self, query: str, *, dense: Callable[[], list[T]], bm25: Callable[[], list[T]],
    ) -> RoutedResult:
        decision = self.route(query)
        if decision.mode == "bm25":
            points = bm25()
            if points:
                return RoutedResult(points, "bm25", "bm25", decision.reason)
            return RoutedResult(dense(), "bm25", "dense", decision.reason, True)
        return RoutedResult(dense(), "dense", "dense", decision.reason)
