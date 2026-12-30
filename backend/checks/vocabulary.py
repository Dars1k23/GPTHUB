from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from gpthub.rag.retrieval.tokenizer import LexicalTokenizer
from gpthub.rag.storage.vocabulary import Vocabulary


# =========================================================
# Базовые операции
# =========================================================

with Vocabulary() as vocab:
    assert vocab.size == 0

    assert vocab.add("python") == 0
    assert vocab.add("нейросеть") == 1
    assert vocab.add("python") == 0

    assert vocab.size == 2

    assert vocab.get_id("python") == 0
    assert vocab.get_token(1) == "нейросеть"

    assert vocab.get_id("unknown") is None
    assert vocab.get_token(100) is None

    assert "python" in vocab
    assert "unknown" not in vocab

    print("Basic operations: OK")


# =========================================================
# Пакетное добавление
# =========================================================

with Vocabulary() as vocab:
    mapping = vocab.add_many(
        [
            "python",
            "embedding",
            "python",
            "qdrant",
        ]
    )

    assert mapping == {
        "python": 0,
        "embedding": 1,
        "qdrant": 2,
    }

    assert vocab.size == 3

    print("Batch insertion: OK")


# =========================================================
# Кодирование и декодирование
# =========================================================

with Vocabulary() as vocab:
    tokens = [
        "python",
        "embedding",
        "python",
    ]

    encoded = vocab.encode(
        tokens,
        add_new=True,
    )

    assert encoded == [0, 1, 0]
    assert vocab.decode(encoded) == tokens

    size_before = vocab.size

    query = vocab.encode(
        [
            "python",
            "unknown",
            "embedding",
        ]
    )

    assert query == [0, 1]
    assert vocab.size == size_before

    print("Encoding and decoding: OK")


# =========================================================
# Интеграция с токенизатором
# =========================================================

tokenizer = LexicalTokenizer()

with Vocabulary() as vocab:
    result = tokenizer.tokenize("VectorStore VectorStore")

    frequencies = result.weighted_frequencies()

    encoded = vocab.encode_frequencies(
        frequencies,
        add_new=True,
    )

    print("\nOriginal frequencies:")

    for token, weight in frequencies.items():
        print(token, weight)

    print("\nEncoded frequencies:")

    for token_id, weight in encoded.items():
        print(
            token_id,
            vocab.get_token(token_id),
            weight,
        )

    for token, weight in frequencies.items():
        token_id = vocab.get_id(token)

        assert token_id is not None
        assert encoded[token_id] == weight

    print("\nTokenizer integration: OK")


# =========================================================
# Персистентность
# =========================================================

with TemporaryDirectory() as directory:
    path = Path(directory) / "vocabulary.db"

    with Vocabulary(path) as vocab:
        original = vocab.add_many(
            [
                "python",
                "embedding",
                "нейросеть",
            ]
        )

    # Имитируем перезапуск приложения

    with Vocabulary(path) as vocab:
        assert vocab.snapshot() == original

        assert vocab.add("qdrant") == 3

        assert vocab.get_id("python") == 0
        assert vocab.size == 4

        print("\nPersistent vocabulary:")
        print(vocab.stats())

    print("Persistence: OK")

    # Несовместимая версия токенизатора

    try:
        with Vocabulary(
            path,
            tokenizer_signature="incompatible",
        ):
            pass

    except ValueError:
        print("Version validation: OK")

    else:
        raise AssertionError("Несовместимый словарь был открыт")


# =========================================================
# Некорректные данные
# =========================================================

with Vocabulary() as vocab:
    try:
        vocab.add_many(["python", ""])
    except ValueError:
        pass
    else:
        raise AssertionError("Пустой токен принят")

    assert vocab.size == 0

    try:
        vocab.decode([100])
    except KeyError:
        pass
    else:
        raise AssertionError("Неизвестный ID принят")

    print("Validation: OK")


# =========================================================
# Производительность
# =========================================================

N = 100_000

tokens = [f"token_{i}" for i in range(N)]

with Vocabulary() as vocab:
    start = perf_counter()

    vocab.add_many(tokens)

    insertion_time = perf_counter() - start

    start = perf_counter()

    encoded = vocab.encode(tokens)

    encoding_time = perf_counter() - start

    assert vocab.size == N
    assert encoded == list(range(N))

    print("\n" + "=" * 50)
    print("PERFORMANCE")
    print("=" * 50)

    print("Vocabulary size:", vocab.size)

    print(
        "Insertion time:",
        round(insertion_time, 4),
        "sec",
    )

    print(
        "Encoding time:",
        round(encoding_time, 4),
        "sec",
    )

    print(
        "Insertions/sec:",
        round(N / insertion_time),
    )

    print(
        "Lookups/sec:",
        round(N / encoding_time),
    )

print("\nВсе технические проверки пройдены!")
