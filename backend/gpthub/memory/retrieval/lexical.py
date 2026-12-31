import math
import re
import unicodedata
from collections import Counter
from collections.abc import Callable

from gpthub.memory.enums import SearchMethod
from gpthub.memory.models import (
    MemoryQuery,
    MemoryRecord,
)

from .models import SearchHit

STOP_WORDS = frozenset(
    """
    как какой какая какие какого каком что чем где когда мой мои моё мое мне меня у мы вы нам нас
    я он она это про на и в а о по ли ты твой был было сейчас is my me i the an a of how what
""".split()
)


def default_tokenizer(text: str) -> list[str]:

    text = unicodedata.normalize("NFC", text).casefold()

    return re.findall(
        r"[\w]+(?:\+\+|#)?",
        text,
        flags=re.UNICODE,
    )


class BM25Retriever:
    def __init__(
        self,
        tokenizer: Callable[[str], list[str]] | None = None,
        k1: float = 1.5,
        b: float = 0.75,
    ):

        if k1 <= 0:
            raise ValueError("k1 must be positive")

        if not 0 <= b <= 1:
            raise ValueError("b must be in [0, 1]")

        self.tokenizer = tokenizer or default_tokenizer

        self.k1 = k1
        self.b = b

    @staticmethod
    def record_text(
        record: MemoryRecord,
    ) -> str:

        parts = [
            record.content,
            record.category,
        ]

        if record.key is not None:
            parts.extend(
                [
                    record.key.subject,
                    record.key.predicate.replace("_", " "),
                ]
            )

        if record.normalized_value:
            parts.append(record.normalized_value)

        return " ".join(parts)

    def search(
        self,
        query: MemoryQuery,
        records: list[MemoryRecord],
        top_k: int = 30,
    ) -> list[SearchHit]:

        if not records:
            return []

        query_tokens = set(self.tokenizer(query.text)) - STOP_WORDS

        if not query_tokens:
            return []

        documents = [self.tokenizer(self.record_text(record)) for record in records]

        frequencies = [Counter(document) for document in documents]

        lengths = [len(document) for document in documents]

        n = len(documents)

        avgdl = sum(lengths) / n

        if avgdl == 0:
            return []

        df = Counter()

        for frequency in frequencies:
            df.update(frequency.keys())

        idf = {
            token: math.log1p((n - df[token] + 0.5) / (df[token] + 0.5))
            for token in query_tokens
            if token in df
        }

        hits = []

        for record, frequency, dl in zip(
            records,
            frequencies,
            lengths,
        ):
            score = 0.0

            for token, weight in idf.items():
                tf = frequency[token]

                if tf == 0:
                    continue

                denominator = tf + self.k1 * (1 - self.b + self.b * dl / avgdl)

                score += weight * tf * (self.k1 + 1) / denominator

            if score > 0:
                hits.append(
                    SearchHit(
                        record=record,
                        method=SearchMethod.LEXICAL,
                        score=score,
                    )
                )

        hits.sort(
            key=lambda hit: (
                -hit.score,
                str(hit.record.id),
            )
        )

        return hits[:top_k]
