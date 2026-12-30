import math

from gpthub.rag.retrieval.tokenizer import (
    LexicalTokenizer,
    TokenizerConfig,
    TokenKind,
    TOKENIZER_VERSION,
)


tokenizer = LexicalTokenizer()

print("Tokenizer version:", TOKENIZER_VERSION)


# =========================================================
# Демонстрация
# =========================================================

examples = [
    "x² + y³ = z⁴",
    "x₁ + x₂ + xₙ",
    r"\sqrt{x} + sqrt(x) + √x",
    r"\int f(x) dx + ∫ f(x) dx",
    r"\alpha + α + \beta + β",
    "x ∈ ℝ, n ∈ ℕ",
    r"\frac{1}{2} \sum_{i=1}^{n} x_i",
    "torch.sqrt(x) >= 1.5e-8",
    "Qwen3-Embedding-0.6B",
    "GPT-4o TF-IDF BM25 BF16",
    "1_000_000 + 0xFF + 0b1010",
    "config.yaml .env Dockerfile",
    "x **= 2",
    "a/b",
    "a − b ≥ 0",
]


for text in examples:
    result = tokenizer.tokenize(text)

    print("\n" + "=" * 70)
    print("TEXT:", text)

    for token in result.tokens:
        print(
            f"\n{token.text!r}",
            f"[{token.kind.value}]",
        )

        print("Normalized:", token.normalized)

        for feature in token.features:
            print(
                f"  {feature.term:<35}",
                f"{feature.weight:.3f}",
                feature.kind.value,
            )

        assert text[token.start : token.end] == token.text


# =========================================================
# Вспомогательная функция
# =========================================================


def terms(text: str) -> set[str]:

    return set(tokenizer.tokenize(text).terms())


# =========================================================
# Математические алиасы
# =========================================================

assert "math:sqrt" in terms("√")
assert "math:sqrt" in terms("sqrt")
assert "math:sqrt" in terms(r"\sqrt")
assert "math:sqrt" in terms("torch.sqrt")

assert "math:root" in terms("∛")
assert "math:cbrt" in terms("∛")

assert "math:sqrt" not in terms("∛")

assert "math:power" in terms("**")
assert "math:power" in terms("pow")
assert "math:power" in terms("²")

# XOR не считаем степенью.

assert "math:power" not in terms("^")

assert "math:integral" in terms("∫")
assert "math:integral" in terms(r"\int")

assert "math:sum" in terms("∑")
assert "math:sum" in terms(r"\sum")

assert "math:gradient" in terms("∇")
assert "math:gradient" in terms("gradient")

print("\nMathematical aliases: OK")


# =========================================================
# Верхние и нижние индексы
# =========================================================

assert "sup:2" in terms("x²")
assert "sub:2" in terms("x₂")

assert "sup:2" not in terms("x2")
assert "sub:2" not in terms("x2")

assert "sup:-1" in terms("x⁻¹")
assert "sub:12" in terms("x₁₂")

assert "math:exponent:2" in terms("x²")
assert "math:index:2" in terms("x₂")

print("Superscripts and subscripts: OK")


# =========================================================
# Греческие буквы
# =========================================================

assert "greek:alpha" in terms("α")
assert "greek:alpha" in terms(r"\alpha")

assert "greek:theta" in terms("ϑ")
assert "greek:theta" in terms(r"\vartheta")

assert "greek:sigma" in terms("σ")
assert "greek:sigma" in terms("Σ")

print("Greek letters: OK")


# =========================================================
# Математические множества
# =========================================================

assert "math:set:real" in terms("ℝ")
assert "math:set:natural" in terms("ℕ")

assert "math:set:real" not in terms("R")

assert "r" not in terms("ℝ")

print("Mathematical sets: OK")


# =========================================================
# Операторы
# =========================================================

assert ">=" in terms("≥")
assert "<=" in terms("≤")
assert "!=" in terms("≠")
assert "-" in terms("−")

result = tokenizer.tokenize("a/b")

assert [token.text for token in result.tokens] == [
    "a",
    "/",
    "b",
]

result = tokenizer.tokenize("x **= 2")

assert result.tokens[1].text == "**="

print("Operators: OK")


# =========================================================
# Числа
# =========================================================

assert "1000000" in terms("1_000_000")
assert "0xff" in terms("0xFF")
assert "1.5e-8" in terms("1.5e-8")

print("Numbers: OK")


# =========================================================
# Технические термины
# =========================================================

result = tokenizer.tokenize("Qwen3-Embedding-0.6B")

assert result.length == 1

assert result.tokens[0].kind == TokenKind.TECHNICAL

result = tokenizer.tokenize("config.yaml .env Dockerfile")

assert all(token.kind == TokenKind.PATH for token in result.tokens)

print("Technical terms and files: OK")


# =========================================================
# Настройки алиасов
# =========================================================

no_alias_tokenizer = LexicalTokenizer(
    TokenizerConfig(
        include_math_aliases=False,
    )
)

result = no_alias_tokenizer.tokenize("√")

assert "math:sqrt" not in result.terms()

weighted_tokenizer = LexicalTokenizer(
    TokenizerConfig(
        math_alias_weight=0.3,
    )
)

result = weighted_tokenizer.tokenize("√")

frequencies = result.weighted_frequencies()

assert math.isclose(
    frequencies["math:sqrt"],
    0.3,
)

print("Alias configuration: OK")


# =========================================================
# Детерминированность
# =========================================================

text = r"\sqrt{x} + α² + x₁"

assert tokenizer.tokenize(text) == tokenizer.tokenize(text)

print("Determinism: OK")


print("\nВсе математические проверки пройдены!")
