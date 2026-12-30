import time
import numpy as np

from gpthub.embeddings.model import EmbeddingModel


start = time.perf_counter()

model = EmbeddingModel()

print("Model:", model.model_name)
print("Device:", model.device)
print("Dimension:", model.dimension)
print("Query prompt:", model.query_prompt_name)
print("Loading time:", round(time.perf_counter() - start, 2))

texts = [
    "Python — язык программирования.",
    "Нейронные сети используются в машинном обучении.",
    "Кошки являются домашними животными.",
    "Python is widely used in software development.",
    "Дифференциальные уравнения описывают динамические системы.",
]

query = "Какой язык используется для написания программ?"

start = time.perf_counter()

vectors = model.embed_texts(texts)
query_vector = model.embed_query(query)

print("\nVectors shape:", vectors.shape)
print("Query shape:", query_vector.shape)
print("Embedding time:", round(time.perf_counter() - start, 2))

assert vectors.shape == (len(texts), model.dimension)
assert query_vector.shape == (model.dimension,)

assert np.allclose(
    np.linalg.norm(vectors, axis=1),
    1.0,
    atol=1e-4,
)

assert np.isclose(
    np.linalg.norm(query_vector),
    1.0,
    atol=1e-4,
)

scores = vectors @ query_vector
indices = np.argsort(-scores)

print("\nQuery:", query)
print("\nSearch results:")

for rank, index in enumerate(indices, start=1):
    print(f"{rank}. {scores[index]:.4f} | {texts[index]}")

print("\nВсе технические проверки пройдены!")
