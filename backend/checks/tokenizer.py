from time import perf_counter

from gpthub.rag.retrieval.tokenizer import (
    LexicalTokenizer,
    TokenizerConfig,
    TokenKind,
)


start = perf_counter()

tokenizer = LexicalTokenizer()

print(
    "Initialization:",
    round(perf_counter() - start, 3),
    "sec",
)


examples = [
    "Нейронными сетями обучаются модели.",
    "Нейронная сеть обучает модель.",
    "Programming languages and embeddings",
    "get_embedding_dimension",
    "VectorStore",
    "HTTPResponse",
    "torch.nn.Linear",
    "HTTP_404",
    "Qwen3-Embedding-0.6B",
    "CUDA_ERROR_OUT_OF_MEMORY",
    "C++ C# F# .NET Node.js",
    "3.14159 1e-5 0xFF 0b1010",
    "x**2 + y**2 >= 0",
    "∂L/∂w ≈ 0",
    "src/models.py",
    "/usr/local/bin/python",
    "https://example.com/docs",
    "Python Python Python",
    "Ёлка и ёлки",
    "",
]


# =========================================================
# Демонстрация
# =========================================================

for text in examples:
    result = tokenizer.tokenize(text)

    print("\n" + "=" * 60)
    print("Input:", repr(text))
    print("Length:", result.length)
    print("Features:", result.feature_count)

    for token in result.tokens:
        print(
            f"\n{token.text!r}",
            f"[{token.kind.value}]",
            f"{token.start}:{token.end}",
        )

        for feature in token.features:
            print(
                f"  {feature.term:30}",
                f"{feature.weight:.3f}",
                feature.kind.value,
            )


# =========================================================
# Русская морфология
# =========================================================

a = tokenizer.tokenize("нейронными сетями")
b = tokenizer.tokenize("нейронная сеть")

common = set(a.terms()) & set(b.terms())

assert "нейронный" in common
assert "сеть" in common


# =========================================================
# Английская морфология
# =========================================================

a = tokenizer.tokenize("languages")
b = tokenizer.tokenize("language")

assert set(a.terms()) & set(b.terms())


# =========================================================
# Идентификаторы
# =========================================================

result = tokenizer.tokenize("VectorStore")

assert result.length == 1
assert result.tokens[0].kind == TokenKind.IDENTIFIER

assert "vectorstore" in result.terms()
assert "vector" in result.terms()
assert "store" in result.terms()
assert "case:VectorStore" in result.terms()


result = tokenizer.tokenize("get_embedding_dimension")

assert result.length == 1

assert {
    "get_embedding_dimension",
    "get",
    "embedding",
    "dimension",
}.issubset(result.terms())


# =========================================================
# Технические термины
# =========================================================

result = tokenizer.tokenize("C++ C# .NET")

assert result.length == 3

assert all(token.kind == TokenKind.TECHNICAL for token in result.tokens)

assert "c++" in result.terms()
assert "c#" in result.terms()
assert ".net" in result.terms()


# =========================================================
# Числа
# =========================================================

result = tokenizer.tokenize("3.14159 1e-5 0xFF 0b1010")

assert result.length == 4

assert all(token.kind == TokenKind.NUMBER for token in result.tokens)


# =========================================================
# Математика
# =========================================================

result = tokenizer.tokenize("x**2 >= 0")

assert "**" in result.terms()
assert ">=" in result.terms()

result = tokenizer.tokenize("x ≥ 0")

assert ">=" in result.terms()


# =========================================================
# Пути и URL
# =========================================================

result = tokenizer.tokenize("src/models.py")

assert result.tokens[0].kind == TokenKind.PATH

result = tokenizer.tokenize("https://example.com/docs.")

assert result.tokens[0].kind == TokenKind.URL

assert result.tokens[0].text == "https://example.com/docs"


# =========================================================
# Частоты
# =========================================================

result = tokenizer.tokenize("Python Python Python")

assert result.length == 3
assert result.frequencies()["python"] == 3
assert result.weighted_frequencies()["python"] == 3.0


result = tokenizer.tokenize("VectorStore VectorStore")

frequencies = result.weighted_frequencies()

assert result.length == 2
assert frequencies["vectorstore"] == 2.0
assert frequencies["vector"] == 1.0
assert frequencies["store"] == 1.0


# =========================================================
# Позиции
# =========================================================

for text in examples:
    result = tokenizer.tokenize(text)

    for i, token in enumerate(result.tokens):
        assert token.position == i

        assert text[token.start : token.end] == token.text


# =========================================================
# Unicode
# =========================================================

assert (
    tokenizer.tokenize("Ｐｙｔｈｏｎ").terms() == tokenizer.tokenize("Python").terms()
)

assert tokenizer.tokenize("ёлка").terms() == tokenizer.tokenize("елка").terms()


# =========================================================
# Конфигурация
# =========================================================

simple_tokenizer = LexicalTokenizer(
    TokenizerConfig(
        lemmatize_russian=False,
        stem_english=False,
        split_identifiers=False,
        preserve_case=False,
        include_operators=False,
    )
)

result = simple_tokenizer.tokenize("VectorStore + Python")

assert result.terms() == [
    "vectorstore",
    "python",
]


# =========================================================
# Пустой текст и детерминированность
# =========================================================

assert tokenizer.tokenize("").length == 0

assert tokenizer.tokenize("").terms() == []

for text in examples:
    assert tokenizer.tokenize(text) == tokenizer.tokenize(text)


# =========================================================
# Производительность
# =========================================================

large_text = "\n".join(examples) * 1000

start = perf_counter()

result = tokenizer.tokenize(large_text)

elapsed = perf_counter() - start

print("\n" + "=" * 60)
print("PERFORMANCE")
print("=" * 60)

print("Characters:", len(large_text))
print("Tokens:", result.length)
print("Features:", result.feature_count)
print("Time:", round(elapsed, 3), "sec")

if elapsed > 0:
    print(
        "Tokens/sec:",
        round(result.length / elapsed),
    )

print("\nВсе технические проверки пройдены!")
