"""Conservative first-person facts from the user's own message only."""
import re
from functools import lru_cache


_EXAMPLE = re.compile(
    r"\b(?:например|допустим|представь|предположим|если бы|вымышлен\w*|"
    r"пример\w*|цитат\w*|переведи|придумай|сыграй|не запоминай|"
    r"парол\w*|токен\w*|секрет\w*|ключ\w*|паспорт\w*|адрес\w*|"
    r"password|secret|token|api key|"
    r"for example|pretend|imagine|suppose|hypothetical)\b|[\x60«»“”\"]",
    re.IGNORECASE,
)
_INTRO = re.compile(
    r"^(?:(?:привет|здравствуй(?:те)?|кстати|вообще|на самом деле|нет|теперь|сейчас)[,!:.\s]+)*",
    re.IGNORECASE,
)
_NAME = re.compile(r"^(?:меня зовут|моё имя|мое имя|my name is)\s+([а-яёa-z][а-яёa-z-]{1,39})$", re.I)
_SHORT_NAME = re.compile(r"^[Яя]\s+([а-яёА-ЯЁa-zA-Z][а-яёА-ЯЁa-zA-Z-]{1,39})$")
_AGE = re.compile(r"^(?:мне|мне уже|мне сейчас|мне теперь)\s+(\d{1,3})(?:\s+(?:год|года|лет))?$", re.I)
_DETAILS = (
    ("study", r"я (?:учусь|обучаюсь|изучаю)\s+.+"),
    ("work", r"я работаю (?:в|на|как|в качестве|[а-яё]+ом|[а-яё]+ем)\b.*"),
    ("project", r"я (?:разрабатываю|делаю|веду|создаю) (?:свой )?проект\s+.+"),
    ("interest", r"я (?:увлекаюсь|интересуюсь|люблю)\s+.+"),
    ("preference", r"(?:я предпочитаю|мне нравится|мне удобнее)\s+.+"),
    ("tools", r"я (?:обычно |в основном )?(?:использую|пользуюсь)\s+.+"),
)
_CLAUSES = re.compile(
    r"(?<=[.!;\n])\s*|(?:\s*,\s*|\s+и\s+)(?=(?:мне|меня зовут|я |мо[её] имя)\b)",
    re.I,
)


@lru_cache(maxsize=1)
def _name_dictionary():
    from pymorphy3 import MorphAnalyzer
    return MorphAnalyzer(lang="ru")


def _is_given_name(value):
    if not re.fullmatch(r"[а-яё-]+", value, re.I):
        return value[0].isupper()
    dictionary = _name_dictionary()
    return dictionary.word_is_known(value) and any(
        "Name" in parsed.tag and "nomn" in parsed.tag for parsed in dictionary.parse(value)
    )


def profile_facts(text):
    if _EXAMPLE.search(text):
        return {}
    facts = {}
    parts = [
        _INTRO.sub("", part).strip(" .!,;\n")
        for part in _CLAUSES.split(text.strip()) if "?" not in part
    ]
    for part in parts:
        if not part or len(part) > 160:
            continue
        name = _NAME.fullmatch(part)
        if not name:
            short = _SHORT_NAME.fullmatch(part)
            if short and _is_given_name(short[1]):
                name = short
        age = _AGE.fullmatch(part)
        if name:
            facts["name"] = f"Меня зовут {name[1].capitalize()}."
        elif age and 1 <= int(age[1]) <= 120:
            value = int(age[1])
            unit = "лет"
            if not 11 <= value % 100 <= 14:
                if value % 10 == 1:
                    unit = "год"
                elif value % 10 in (2, 3, 4):
                    unit = "года"
            facts["age"] = f"Мне {value} {unit}."
        elif re.fullmatch(r"[а-яёa-z0-9 .\-/+#]{3,160}", part, re.I):
            if re.search(r"\b(?:этот|эта|это|эти|сегодня|вчера|завтра|срочно)\b", part, re.I):
                continue
            for key, pattern in _DETAILS:
                if re.fullmatch(pattern, part, re.I):
                    facts[key] = part[0].upper() + part[1:] + "."
                    break
    return facts
