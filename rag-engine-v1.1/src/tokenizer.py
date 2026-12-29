import re
import unicodedata

from collections import Counter
from dataclasses import dataclass, field
from enum import StrEnum
from functools import lru_cache

import pymorphy3
from nltk.stem.snowball import SnowballStemmer


TOKENIZER_VERSION = "3.0.0"


# Типы токенов и признаков


class TokenKind(StrEnum):
    WORD = "word"
    IDENTIFIER = "identifier"
    NUMBER = "number"
    OPERATOR = "operator"
    TECHNICAL = "technical"
    PATH = "path"
    URL = "url"

    LATEX = "latex"
    MATH_SYMBOL = "math_symbol"
    SUPERSCRIPT = "superscript"
    SUBSCRIPT = "subscript"


class FeatureKind(StrEnum):
    EXACT = "exact"
    MORPHOLOGY = "morphology"
    COMPONENT = "component"
    CASE_SENSITIVE = "case_sensitive"
    ALIAS = "alias"


# Структуры данных


@dataclass(frozen=True)
class TokenFeature:
    term: str
    weight: float
    kind: FeatureKind


@dataclass(frozen=True)
class Token:
    text: str
    normalized: str
    kind: TokenKind

    position: int
    start: int
    end: int

    features: tuple[TokenFeature, ...]


@dataclass
class TokenizationResult:
    tokens: list[Token] = field(default_factory=list)

    @property
    def length(self) -> int:
        return len(self.tokens)

    @property
    def feature_count(self) -> int:
        return sum(len(token.features) for token in self.tokens)

    def frequencies(self) -> Counter[str]:
        return Counter(
            feature.term for token in self.tokens for feature in token.features
        )

    def weighted_frequencies(self) -> dict[str, float]:

        frequencies: dict[str, float] = {}

        for token in self.tokens:
            for feature in token.features:
                frequencies[feature.term] = (
                    frequencies.get(feature.term, 0.0) + feature.weight
                )

        return frequencies

    def terms(self) -> list[str]:
        return [feature.term for token in self.tokens for feature in token.features]


# Конфигурация


@dataclass(frozen=True)
class TokenizerConfig:
    lemmatize_russian: bool = True
    stem_english: bool = True

    split_identifiers: bool = True
    preserve_case: bool = True
    include_operators: bool = True
    normalize_yo: bool = True

    include_math_aliases: bool = True
    math_alias_weight: float = 0.6

    exact_weight: float = 1.0
    morphology_weight: float = 0.85
    component_weight: float = 0.5
    case_weight: float = 0.5

    def __post_init__(self):

        weights = (
            self.exact_weight,
            self.morphology_weight,
            self.component_weight,
            self.case_weight,
            self.math_alias_weight,
        )

        if not all(0 <= w <= 1 for w in weights):
            raise ValueError("Веса должны принадлежать [0, 1]")

        if self.exact_weight == 0:
            raise ValueError("exact_weight должен быть больше нуля")


# Вспомогательные регулярные выражения

RUSSIAN_PATTERN = re.compile(r"[а-яё]+")
ENGLISH_PATTERN = re.compile(r"[a-z]+")

CAMEL_CASE_1 = re.compile(r"([A-Z]+)([A-Z][a-z])")

CAMEL_CASE_2 = re.compile(r"([a-z0-9])([A-Z])")

NUMBER_BOUNDARY = re.compile(r"(?<=\D)(?=\d)|(?<=\d)(?=\D)")

COMPONENT_SEPARATOR = re.compile(r"[\W_]+")


# =========================================================
# Математические символы
# =========================================================

SUPERSCRIPT_CHARS = "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ"

SUBSCRIPT_CHARS = "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ"

GREEK_CHARS = "αβγδεζηθικλμνξοπρσςτυφχψωΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩϵϑϕϱϖϰ"

SET_CHARS = "ℕℤℚℝℂℍℙ"

MATH_SYMBOL_CHARS = (
    "∂∇∆∑∏∐∫∬∭∮√∛∜∞≈≃≅≡≠≢≤≥≪≫±∓×÷·⋅∈∉∋∌⊂⊃⊆⊇⊄⊅∪∩∅∀∃∄∧∨¬⇒⇔⇐→←↔↦⊗⊕⊙⊥∥∝†‡⌊⌋⌈⌉‖∠−"
)

SPECIAL_MATH_CHARS = (
    SUPERSCRIPT_CHARS + SUBSCRIPT_CHARS + GREEK_CHARS + SET_CHARS + MATH_SYMBOL_CHARS
)


WORD_CHAR = rf"(?:(?![{re.escape(SPECIAL_MATH_CHARS)}])\w)"

IDENTIFIER_START = rf"(?:(?![{re.escape(SPECIAL_MATH_CHARS)}])[^\W\d])"

# Главный лексический паттерн

TOKEN_PATTERN = re.compile(
    rf"""
    (?P<url>
        https?://[^\s<>"']+
    )
    |
    (?P<latex>
        \\[A-Za-z]+
    )
    |
    (?P<superscript>
        [{re.escape(SUPERSCRIPT_CHARS)}]+
    )
    |
    (?P<subscript>
        [{re.escape(SUBSCRIPT_CHARS)}]+
    )
    |
    (?P<math_symbol>
        [{re.escape(GREEK_CHARS + SET_CHARS + MATH_SYMBOL_CHARS)}]
    )
    |
    (?P<technical>
        (?<!\w)
        (?:
            C\+\+ |
            C\# |
            F\# |
            \.NET |
            Node\.js |
            TF-IDF |
            BM25 |
            UTF-8 |
            UTF-16 |
            UTF-32 |
            FP16 |
            FP32 |
            FP64 |
            BF16 |
            INT4 |
            INT8 |
            L1 |
            L2 |
            (?:
                GPT |
                Qwen |
                DeepSeek |
                Llama |
                Claude |
                Gemini |
                Mistral |
                Gemma
            )
            [A-Za-z0-9]*
            (?:[-.][A-Za-z0-9]+)+
        )
        (?!\w)
    )
    |
    (?P<path>
        (?:
            (?:
                [A-Za-z]:[\\/] |
                \.{{1,2}}/ |
                ~/ |
                (?<![\w)])/
            )
            [\w.\-]+
            (?:[\\/][\w.\-]+)*
            |
            (?:[\w.\-]+[\\/])+
            [\w.\-]+\.[A-Za-z0-9]+
            |
            (?<!\w)
            [\w\-]+
            \.
            (?:
                py|pyi|ipynb|js|ts|jsx|tsx|
                cpp|hpp|c|h|rs|go|java|
                json|jsonl|yaml|yml|toml|
                txt|md|pdf|docx|xlsx|csv|
                sql|html|css|xml|sh|
                log|ini|cfg|tex|parquet
            )
            (?![\w.])
            |
            (?<!\w)
            (?:
                \.env |
                \.gitignore |
                Dockerfile |
                Makefile
            )
            (?!\w)
        )
    )
    |
    (?P<number>
        (?<!\w)
        (?:
            0[xX][0-9a-fA-F]+
            (?:_[0-9a-fA-F]+)*
            |
            0[bB][01]+
            (?:_[01]+)*
            |
            0[oO][0-7]+
            (?:_[0-7]+)*
            |
            (?:
                \d+(?:_\d+)*
                (?:\.\d+(?:_\d+)*)?
                |
                \.\d+(?:_\d+)*
            )
            (?:[eE][+-]?\d+(?:_\d+)*)?
        )
        (?!
            (?![{re.escape(SPECIAL_MATH_CHARS)}])
            \w
        )
    )
    |
    (?P<identifier>
        {IDENTIFIER_START}
        {WORD_CHAR}*
        (?:
            (?:\.|::)
            {IDENTIFIER_START}
            {WORD_CHAR}*
        )+
    )
    |
    (?P<word>
        {WORD_CHAR}+
        (?:[-'’]{WORD_CHAR}+)*
    )
    |
    (?P<operator>
        \*\*= | //=
        | <<= | >>=
        | === | !==
        | \.\.\.
        | \+= | -= | \*= | /= | %=
        | &= | \|= | \^=
        | \?\? | \?\.
        | \*\* | //
        | == | != | >= | <=
        | -> | => | :=
        | \+\+ | --
        | && | \|\|
        | << | >>
        | [+\-*/%=<>!&|^~@?]
    )
    """,
    re.VERBOSE | re.UNICODE,
)


# Эквивалентные операторы


OPERATOR_ALIASES = {
    "≥": ">=",
    "≤": "<=",
    "≠": "!=",
    "×": "*",
    "÷": "/",
    "−": "-",
    "⋅": "*",
}


# Математические алиасы

MATH_ALIAS_GROUPS = {
    # Арифметика
    "math:add": (
        "+",
        r"\plus",
    ),
    "math:subtract": (
        "-",
        "−",
        r"\minus",
    ),
    "math:multiply": (
        "*",
        "×",
        "⋅",
        "·",
        r"\times",
        r"\cdot",
        "multiply",
        "умножение",
    ),
    "math:divide": (
        "/",
        "÷",
        r"\div",
        "divide",
        "деление",
    ),
    "math:fraction": (
        r"\frac",
        r"\dfrac",
        r"\tfrac",
        "fraction",
        "дробь",
    ),
    "math:power": (
        "**",
        "pow",
        "power",
        r"\pow",
        "степень",
    ),
    "math:sqrt": (
        "√",
        "sqrt",
        r"\sqrt",
    ),
    "math:cbrt": (
        "∛",
        "cbrt",
    ),
    "math:fourth_root": ("∜",),
    "math:root": (
        "√",
        "∛",
        "∜",
        "sqrt",
        "cbrt",
        r"\sqrt",
        "root",
        "корень",
    ),
    "math:modulo": (
        "%",
        "mod",
        r"\mod",
        r"\bmod",
    ),
    # Математический анализ
    "math:sum": (
        "∑",
        r"\sum",
        "sum",
        "summation",
        "сумма",
        "суммирование",
    ),
    "math:product": (
        "∏",
        r"\prod",
        "prod",
        "product",
        "произведение",
    ),
    "math:integral": (
        "∫",
        r"\int",
        "integral",
        "интеграл",
    ),
    "math:double_integral": (
        "∬",
        r"\iint",
    ),
    "math:triple_integral": (
        "∭",
        r"\iiint",
    ),
    "math:contour_integral": (
        "∮",
        r"\oint",
    ),
    "math:partial": (
        "∂",
        r"\partial",
    ),
    "math:derivative": (
        "derivative",
        "производная",
        "differentiate",
    ),
    "math:nabla": (
        "∇",
        r"\nabla",
        "nabla",
    ),
    "math:gradient": (
        "∇",
        r"\nabla",
        "gradient",
        "grad",
        "градиент",
    ),
    "math:divergence": (
        "divergence",
        "дивергенция",
    ),
    "math:limit": (
        "lim",
        r"\lim",
        "limit",
        "предел",
    ),
    "math:infinity": (
        "∞",
        r"\infty",
        "inf",
        "infinity",
        "бесконечность",
    ),
    "math:log": (
        "log",
        r"\log",
        "logarithm",
        "логарифм",
    ),
    "math:ln": (
        "ln",
        r"\ln",
    ),
    "math:exp": (
        "exp",
        r"\exp",
        "exponential",
        "экспонента",
    ),
    # Тригонометрия
    "math:sin": (
        "sin",
        r"\sin",
        "sine",
        "синус",
    ),
    "math:cos": (
        "cos",
        r"\cos",
        "cosine",
        "косинус",
    ),
    "math:tan": (
        "tan",
        "tg",
        r"\tan",
        "тангенс",
    ),
    "math:cot": (
        "cot",
        "ctg",
        r"\cot",
        "котангенс",
    ),
    "math:arcsin": (
        "arcsin",
        "asin",
        r"\arcsin",
    ),
    "math:arccos": (
        "arccos",
        "acos",
        r"\arccos",
    ),
    "math:arctan": (
        "arctan",
        "atan",
        r"\arctan",
    ),
    "math:sinh": (
        "sinh",
        r"\sinh",
    ),
    "math:cosh": (
        "cosh",
        r"\cosh",
    ),
    "math:tanh": (
        "tanh",
        r"\tanh",
    ),
    # Отношения
    "math:equal": (
        "=",
        "==",
    ),
    "math:not_equal": (
        "!=",
        "≠",
        r"\neq",
        r"\ne",
    ),
    "math:greater_equal": (
        ">=",
        "≥",
        r"\ge",
        r"\geq",
    ),
    "math:less_equal": (
        "<=",
        "≤",
        r"\le",
        r"\leq",
    ),
    "math:greater": (
        ">",
        r"\gt",
    ),
    "math:less": (
        "<",
        r"\lt",
    ),
    "math:approx": (
        "≈",
        r"\approx",
    ),
    "math:equivalent": (
        "≡",
        r"\equiv",
    ),
    "math:proportional": (
        "∝",
        r"\propto",
    ),
    "math:plus_minus": (
        "±",
        r"\pm",
    ),
    "math:minus_plus": (
        "∓",
        r"\mp",
    ),
    # Теория множеств
    "math:membership": (
        "∈",
        r"\in",
    ),
    "math:not_membership": (
        "∉",
        r"\notin",
    ),
    "math:subset": (
        "⊂",
        r"\subset",
    ),
    "math:subset_equal": (
        "⊆",
        r"\subseteq",
    ),
    "math:superset": (
        "⊃",
        r"\supset",
    ),
    "math:superset_equal": (
        "⊇",
        r"\supseteq",
    ),
    "math:union": (
        "∪",
        r"\cup",
        "union",
        "объединение",
    ),
    "math:intersection": (
        "∩",
        r"\cap",
        "intersection",
        "пересечение",
    ),
    "math:empty_set": (
        "∅",
        r"\emptyset",
        r"\varnothing",
    ),
    # Математическая логика
    "math:forall": (
        "∀",
        r"\forall",
    ),
    "math:exists": (
        "∃",
        r"\exists",
    ),
    "math:not_exists": (
        "∄",
        r"\nexists",
    ),
    "math:and": (
        "∧",
        "&&",
        r"\land",
        r"\wedge",
    ),
    "math:or": (
        "∨",
        "||",
        r"\lor",
        r"\vee",
    ),
    "math:not": (
        "¬",
        "!",
        r"\neg",
        r"\lnot",
    ),
    "math:implies": (
        "⇒",
        r"\implies",
        r"\Rightarrow",
    ),
    "math:iff": (
        "⇔",
        r"\iff",
        r"\Leftrightarrow",
    ),
    # Линейная алгебра
    "math:tensor_product": (
        "⊗",
        r"\otimes",
        "kron",
    ),
    "math:direct_sum": (
        "⊕",
        r"\oplus",
    ),
    "math:odot": (
        "⊙",
        r"\odot",
    ),
    "math:orthogonal": (
        "⊥",
        r"\perp",
        "orthogonal",
        "ортогональность",
    ),
    "math:parallel": (
        "∥",
        r"\parallel",
    ),
    "math:norm": (
        "‖",
        r"\Vert",
        "norm",
        "норма",
    ),
    "math:dagger": (
        "†",
        r"\dagger",
    ),
    "math:determinant": (
        "det",
        r"\det",
        "determinant",
        "определитель",
    ),
    "math:trace": (
        "trace",
        "tr",
        r"\operatorname{tr}",
    ),
    # Округление
    "math:floor": (
        "⌊",
        "⌋",
        r"\lfloor",
        r"\rfloor",
        "floor",
    ),
    "math:ceil": (
        "⌈",
        "⌉",
        r"\lceil",
        r"\rceil",
        "ceil",
    ),
    # Теория вероятностей и статистика
    "math:expectation": (
        "expectation",
        "expected_value",
        "матожидание",
    ),
    "math:variance": (
        "var",
        "variance",
        "дисперсия",
    ),
    "math:covariance": (
        "cov",
        "covariance",
        "ковариация",
    ),
    "math:correlation": (
        "corr",
        "correlation",
        "корреляция",
    ),
    "math:standard_deviation": (
        "std",
        "stdev",
        "standard_deviation",
    ),
    "math:argmax": (
        "argmax",
        r"\argmax",
    ),
    "math:argmin": (
        "argmin",
        r"\argmin",
    ),
    "math:max": (
        "max",
        r"\max",
    ),
    "math:min": (
        "min",
        r"\min",
    ),
}

# Греческий алфавит


GREEK_LETTERS = {
    "alpha": ("α", "Α"),
    "beta": ("β", "Β"),
    "gamma": ("γ", "Γ"),
    "delta": ("δ", "Δ"),
    "epsilon": ("ε", "Ε", "ϵ"),
    "zeta": ("ζ", "Ζ"),
    "eta": ("η", "Η"),
    "theta": ("θ", "Θ", "ϑ"),
    "iota": ("ι", "Ι"),
    "kappa": ("κ", "Κ", "ϰ"),
    "lambda": ("λ", "Λ"),
    "mu": ("μ", "Μ"),
    "nu": ("ν", "Ν"),
    "xi": ("ξ", "Ξ"),
    "omicron": ("ο", "Ο"),
    "pi": ("π", "Π", "ϖ"),
    "rho": ("ρ", "Ρ", "ϱ"),
    "sigma": ("σ", "Σ", "ς"),
    "tau": ("τ", "Τ"),
    "upsilon": ("υ", "Υ"),
    "phi": ("φ", "Φ", "ϕ"),
    "chi": ("χ", "Χ"),
    "psi": ("ψ", "Ψ"),
    "omega": ("ω", "Ω"),
}

GREEK_VARIANTS = {
    r"\varepsilon": "epsilon",
    r"\vartheta": "theta",
    r"\varphi": "phi",
    r"\varrho": "rho",
    r"\varpi": "pi",
    r"\varsigma": "sigma",
    r"\varkappa": "kappa",
}


# Математические множества

SET_ALIASES = {
    "ℕ": "math:set:natural",
    "ℤ": "math:set:integer",
    "ℚ": "math:set:rational",
    "ℝ": "math:set:real",
    "ℂ": "math:set:complex",
    "ℍ": "math:set:quaternion",
}


# Верхние и нижние индексы

SUPERSCRIPT_TRANSLATION = str.maketrans(
    SUPERSCRIPT_CHARS,
    "0123456789+-=()ni",
)

SUBSCRIPT_TRANSLATION = str.maketrans(
    SUBSCRIPT_CHARS,
    "0123456789+-=()aehijklmnoprstuvx",
)


# Построение обратного словаря алиасов


def build_math_aliases() -> dict[str, tuple[str, ...]]:

    aliases: dict[str, set[str]] = {}

    def add(source: str, target: str) -> None:

        aliases.setdefault(source, set()).add(target)

    for target, sources in MATH_ALIAS_GROUPS.items():
        for source in sources:
            add(source, target)

    for name, letters in GREEK_LETTERS.items():
        target = f"greek:{name}"

        for letter in letters:
            add(letter, target)

        add("\\" + name, target)
        add("\\" + name.capitalize(), target)

    for source, name in GREEK_VARIANTS.items():
        add(source, f"greek:{name}")

    for source, target in SET_ALIASES.items():
        add(source, target)

    return {source: tuple(sorted(targets)) for source, targets in aliases.items()}


MATH_ALIASES = build_math_aliases()


# LexicalTokenizer


class LexicalTokenizer:
    def __init__(
        self,
        config: TokenizerConfig | None = None,
    ):

        self.config = config or TokenizerConfig()

        self.morph = (
            pymorphy3.MorphAnalyzer() if self.config.lemmatize_russian else None
        )

        self.stemmer = SnowballStemmer("english") if self.config.stem_english else None

    # -----------------------------------------------------
    # Unicode-нормализация
    # -----------------------------------------------------

    def normalize(self, text: str) -> str:

        text = unicodedata.normalize("NFKC", text)
        text = text.casefold()

        if self.config.normalize_yo:
            text = text.replace("ё", "е")

        return text

    def normalize_token(
        self,
        text: str,
        kind: TokenKind,
    ) -> str:

        # Не уничтожаем математический смысл
        # символов при NFKC-нормализации.

        if kind == TokenKind.SUPERSCRIPT:
            return "sup:" + text.translate(SUPERSCRIPT_TRANSLATION)

        if kind == TokenKind.SUBSCRIPT:
            return "sub:" + text.translate(SUBSCRIPT_TRANSLATION)

        if kind in {
            TokenKind.MATH_SYMBOL,
            TokenKind.LATEX,
        }:
            return unicodedata.normalize("NFC", text)

        if kind == TokenKind.NUMBER:
            return self.normalize(text).replace("_", "")

        return self.normalize(text)

    # -----------------------------------------------------
    # Морфологическая обработка
    # -----------------------------------------------------

    @lru_cache(maxsize=100_000)
    def morphology(self, word: str) -> str:

        word = unicodedata.normalize(
            "NFKC",
            word,
        ).casefold()

        if self.morph is not None and RUSSIAN_PATTERN.fullmatch(word):
            parses = self.morph.parse(word)

            if parses:
                word = parses[0].normal_form

        elif self.stemmer is not None and ENGLISH_PATTERN.fullmatch(word):
            word = self.stemmer.stem(word)

        return self.normalize(word)

    # -----------------------------------------------------
    # Разбиение идентификаторов
    # -----------------------------------------------------

    @staticmethod
    def split_identifier(text: str) -> list[str]:

        text = CAMEL_CASE_1.sub(r"\1 \2", text)
        text = CAMEL_CASE_2.sub(r"\1 \2", text)

        text = NUMBER_BOUNDARY.sub(" ", text)

        return [part for part in COMPONENT_SEPARATOR.split(text) if part]

    @staticmethod
    def is_identifier(text: str) -> bool:

        if "_" in text:
            return True

        if CAMEL_CASE_1.search(text):
            return True

        if CAMEL_CASE_2.search(text):
            return True

        if any(c.isalpha() for c in text) and any(c.isdigit() for c in text):
            return True

        return False

    # -----------------------------------------------------
    # Классификация
    # -----------------------------------------------------

    def classify(
        self,
        text: str,
        group: str,
    ) -> TokenKind:

        if group != "word":
            return TokenKind(group)

        if text.isdecimal():
            return TokenKind.NUMBER

        if self.is_identifier(text):
            return TokenKind.IDENTIFIER

        return TokenKind.WORD

    # -----------------------------------------------------
    # Получение математических алиасов
    # -----------------------------------------------------

    def get_math_aliases(
        self,
        text: str,
        kind: TokenKind,
    ) -> tuple[str, ...]:

        aliases = set(MATH_ALIASES.get(text, ()))

        if kind in {
            TokenKind.WORD,
            TokenKind.IDENTIFIER,
        }:
            normalized = self.normalize(text)

            aliases.update(MATH_ALIASES.get(normalized, ()))

            if kind == TokenKind.WORD:
                lemma = self.morphology(text)

                aliases.update(MATH_ALIASES.get(lemma, ()))

            # math.sqrt -> sqrt
            # numpy.log -> log
            # torch.sum -> sum

            if "." in text or "::" in text:
                last_part = re.split(
                    r"\.|::",
                    text,
                )[-1]

                aliases.update(
                    MATH_ALIASES.get(
                        self.normalize(last_part),
                        (),
                    )
                )

        if kind == TokenKind.SUPERSCRIPT:
            value = text.translate(SUPERSCRIPT_TRANSLATION)

            aliases.add("math:power")
            aliases.add(f"math:exponent:{value}")

        if kind == TokenKind.SUBSCRIPT:
            value = text.translate(SUBSCRIPT_TRANSLATION)

            aliases.add(f"math:index:{value}")

        return tuple(sorted(aliases))

    # -----------------------------------------------------
    # Построение поисковых признаков
    # -----------------------------------------------------

    def build_features(
        self,
        text: str,
        kind: TokenKind,
    ) -> tuple[TokenFeature, ...]:

        config = self.config

        normalized = self.normalize_token(
            text,
            kind,
        )

        features: dict[str, TokenFeature] = {}

        def add(
            term: str,
            weight: float,
            feature_kind: FeatureKind,
        ) -> None:

            if not term or weight <= 0:
                return

            existing = features.get(term)

            if existing is None or weight > existing.weight:
                features[term] = TokenFeature(
                    term=term,
                    weight=weight,
                    kind=feature_kind,
                )

        # 1. Основной признак

        add(
            normalized,
            config.exact_weight,
            FeatureKind.EXACT,
        )

        # 2. Морфология

        if kind == TokenKind.WORD:
            add(
                self.morphology(text),
                config.morphology_weight,
                FeatureKind.MORPHOLOGY,
            )

        # 3. Компоненты идентификаторов

        if config.split_identifiers and kind in {
            TokenKind.WORD,
            TokenKind.IDENTIFIER,
            TokenKind.TECHNICAL,
            TokenKind.PATH,
            TokenKind.URL,
        }:
            parts = self.split_identifier(text)

            if len(parts) > 1:
                for part in parts:
                    add(
                        self.normalize(part),
                        config.component_weight,
                        FeatureKind.COMPONENT,
                    )

                    add(
                        self.morphology(part),
                        config.component_weight * config.morphology_weight,
                        FeatureKind.MORPHOLOGY,
                    )

        # 4. Регистрозависимые признаки

        if config.preserve_case and kind in {
            TokenKind.IDENTIFIER,
            TokenKind.TECHNICAL,
            TokenKind.PATH,
            TokenKind.URL,
        }:
            original = unicodedata.normalize(
                "NFKC",
                text,
            )

            add(
                f"case:{original}",
                config.case_weight,
                FeatureKind.CASE_SENSITIVE,
            )

        # 5. Эквивалентные операторы

        if kind in {
            TokenKind.OPERATOR,
            TokenKind.MATH_SYMBOL,
        }:
            alias = OPERATOR_ALIASES.get(text)

            if alias is not None:
                add(
                    alias,
                    config.exact_weight,
                    FeatureKind.ALIAS,
                )

        # 6. Математические алиасы

        if config.include_math_aliases:
            for alias in self.get_math_aliases(
                text,
                kind,
            ):
                add(
                    alias,
                    config.math_alias_weight,
                    FeatureKind.ALIAS,
                )

        return tuple(features.values())

    # -----------------------------------------------------
    # Основной метод токенизации
    # -----------------------------------------------------

    def tokenize(
        self,
        text: str,
    ) -> TokenizationResult:

        tokens: list[Token] = []

        for match in TOKEN_PATTERN.finditer(text):
            group = match.lastgroup

            if group is None:
                continue

            raw = match.group()

            start = match.start()
            end = match.end()

            if group == "url":
                raw = raw.rstrip(".,;:!?)]}")
                end = start + len(raw)

            if not raw:
                continue

            kind = self.classify(raw, group)

            if not self.config.include_operators:
                if kind == TokenKind.OPERATOR:
                    continue

                if kind == TokenKind.MATH_SYMBOL and raw in MATH_SYMBOL_CHARS:
                    continue

            features = self.build_features(
                raw,
                kind,
            )

            tokens.append(
                Token(
                    text=raw,
                    normalized=self.normalize_token(
                        raw,
                        kind,
                    ),
                    kind=kind,
                    position=len(tokens),
                    start=start,
                    end=end,
                    features=features,
                )
            )

        return TokenizationResult(tokens=tokens)

    # -----------------------------------------------------
    # Пакетная токенизация
    # -----------------------------------------------------

    def tokenize_batch(
        self,
        texts: list[str],
    ) -> list[TokenizationResult]:

        return [self.tokenize(text) for text in texts]
