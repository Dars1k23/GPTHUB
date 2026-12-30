import numpy as np

from qdrant_client import QdrantClient, models

from gpthub.rag.models import Chunk
from gpthub.rag.retrieval.bm25 import SparseVector


DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"


class VectorStore:
    def __init__(
        self,
        dimension: int,
        collection_name: str = "rag_hybrid_chunks",
        path: str | None = None,
        url: str | None = None,
        api_key: str | None = None,
    ):
        if dimension <= 0:
            raise ValueError("Некорректная размерность")

        self.dimension = dimension
        self.collection_name = collection_name

        if url and path is not None:
            raise ValueError("Укажите либо url сервера, либо локальный path")
        if url:
            self.client = QdrantClient(url=url, api_key=api_key, timeout=60)
        elif path is None:
            self.client = QdrantClient(":memory:")
        else:
            self.client = QdrantClient(path=path)

        try:
            self.create_collection()
        except Exception:
            self.client.close()
            raise

    def create_collection(self) -> None:

        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    DENSE_VECTOR_NAME: models.VectorParams(
                        size=self.dimension,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    SPARSE_VECTOR_NAME: models.SparseVectorParams(
                        modifier=models.Modifier.IDF,
                    )
                },
            )

            return

        info = self.client.get_collection(self.collection_name)

        params = info.config.params

        dense_config = params.vectors
        sparse_config = params.sparse_vectors

        if not isinstance(dense_config, dict):
            raise ValueError("Коллекция не содержит именованных векторов")

        dense = dense_config.get(DENSE_VECTOR_NAME)

        if (
            dense is None
            or dense.size != self.dimension
            or dense.distance != models.Distance.COSINE
        ):
            raise ValueError("Несовместимая конфигурация dense-вектора")

        if sparse_config is None:
            raise ValueError("Отсутствует sparse-конфигурация")

        sparse = sparse_config.get(SPARSE_VECTOR_NAME)

        if sparse is None or sparse.modifier != models.Modifier.IDF:
            raise ValueError("Несовместимая конфигурация sparse-вектора")

    @staticmethod
    def convert_sparse(
        vector: SparseVector,
    ) -> models.SparseVector:

        return models.SparseVector(
            indices=vector.indices,
            values=vector.values,
        )

    def validate_dense_query(
        self,
        vector: np.ndarray,
    ) -> np.ndarray:

        vector = np.asarray(vector, dtype=np.float32)

        if vector.shape != (self.dimension,):
            raise ValueError("Некорректная размерность запроса")

        if not np.all(np.isfinite(vector)) or np.linalg.norm(vector) == 0:
            raise ValueError("Некорректный dense-вектор")

        return vector

    @staticmethod
    def validate_limit(top_k: int) -> None:
        if top_k <= 0:
            raise ValueError("top_k должен быть больше нуля")

    @staticmethod
    def document_filter(
        document_id: str | list[str] | None,
    ) -> models.Filter | None:

        if document_id is None:
            return None

        if isinstance(document_id, list):
            if not document_id:
                raise ValueError("Пустой список документов")
            match = models.MatchAny(any=document_id)
        else:
            match = models.MatchValue(value=document_id)
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=match,
                )
            ]
        )

    def add_chunks(
        self,
        chunks: list[Chunk],
        dense_vectors: np.ndarray,
        sparse_vectors: list[SparseVector],
        batch_size: int = 128,
    ) -> None:

        if batch_size <= 0:
            raise ValueError("Некорректный batch_size")

        dense_vectors = np.asarray(
            dense_vectors,
            dtype=np.float32,
        )

        expected_shape = (
            len(chunks),
            self.dimension,
        )

        if dense_vectors.shape != expected_shape:
            raise ValueError(
                f"Ожидалась форма {expected_shape}, получена {dense_vectors.shape}"
            )

        if len(sparse_vectors) != len(chunks):
            raise ValueError("Количество sparse-векторов не совпадает")

        if not np.all(np.isfinite(dense_vectors)):
            raise ValueError("Некорректные dense-векторы")

        if np.any(np.linalg.norm(dense_vectors, axis=1) == 0):
            raise ValueError("Обнаружены нулевые векторы")

        for start in range(0, len(chunks), batch_size):
            end = min(start + batch_size, len(chunks))

            points: list[models.PointStruct] = []

            for i in range(start, end):
                chunk = chunks[i]

                vectors: dict[str, list[float] | models.SparseVector] = {
                    DENSE_VECTOR_NAME: dense_vectors[i].tolist()
                }

                sparse = sparse_vectors[i]

                if not sparse.is_empty:
                    vectors[SPARSE_VECTOR_NAME] = self.convert_sparse(sparse)

                points.append(
                    models.PointStruct(
                        id=chunk.id,
                        vector=vectors,
                        payload={
                            "document_id": chunk.document_id,
                            "text": chunk.text,
                            "index": chunk.index,
                            "metadata": chunk.metadata,
                        },
                    )
                )

            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True,
            )

    def search_dense(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        score_threshold: float | None = None,
        document_id: str | None = None,
    ) -> list[models.ScoredPoint]:

        self.validate_limit(top_k)

        query_vector = self.validate_dense_query(query_vector)

        result = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector.tolist(),
            using=DENSE_VECTOR_NAME,
            limit=top_k,
            score_threshold=score_threshold,
            query_filter=self.document_filter(document_id),
            with_payload=True,
            with_vectors=False,
        )

        return result.points

    def search_sparse(
        self,
        query_vector: SparseVector,
        top_k: int = 5,
        score_threshold: float | None = None,
        document_id: str | None = None,
    ) -> list[models.ScoredPoint]:

        self.validate_limit(top_k)

        if query_vector.is_empty:
            return []

        result = self.client.query_points(
            collection_name=self.collection_name,
            query=self.convert_sparse(query_vector),
            using=SPARSE_VECTOR_NAME,
            limit=top_k,
            score_threshold=score_threshold,
            query_filter=self.document_filter(document_id),
            with_payload=True,
            with_vectors=False,
        )

        return result.points

    def search_hybrid(
        self,
        dense_query: np.ndarray,
        sparse_query: SparseVector,
        top_k: int = 5,
        candidate_k: int = 50,
        document_id: str | None = None,
    ) -> list[models.ScoredPoint]:

        self.validate_limit(top_k)
        self.validate_limit(candidate_k)

        if candidate_k < top_k:
            raise ValueError("candidate_k должен быть не меньше top_k")

        dense_query = self.validate_dense_query(dense_query)

        if sparse_query.is_empty:
            return self.search_dense(
                query_vector=dense_query,
                top_k=top_k,
                document_id=document_id,
            )

        query_filter = self.document_filter(document_id)

        prefetch = [
            models.Prefetch(
                query=dense_query.tolist(),
                using=DENSE_VECTOR_NAME,
                limit=candidate_k,
                filter=query_filter,
            ),
            models.Prefetch(
                query=self.convert_sparse(sparse_query),
                using=SPARSE_VECTOR_NAME,
                limit=candidate_k,
                filter=query_filter,
            ),
        ]

        result = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=prefetch,
            query=models.FusionQuery(
                fusion=models.Fusion.RRF,
            ),
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
            with_vectors=False,
        )

        return result.points

    def get_chunk(
        self,
        chunk_id: str,
    ) -> models.Record | None:

        records = self.client.retrieve(
            collection_name=self.collection_name,
            ids=[chunk_id],
            with_payload=True,
            with_vectors=False,
        )

        return records[0] if records else None

    def delete_document(
        self,
        document_id: str,
    ) -> None:

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="document_id",
                            match=models.MatchValue(value=document_id),
                        )
                    ]
                )
            ),
            wait=True,
        )

    def document_counts(self) -> dict[str, int]:
        """Check the persisted catalog without fetching vectors or text."""
        counts = {}
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection_name,
                offset=offset,
                limit=512,
                with_payload=["document_id"],
                with_vectors=False,
            )
            for point in points:
                document_id = point.payload["document_id"]
                counts[document_id] = counts.get(document_id, 0) + 1
            if offset is None:
                return counts

    def count(self) -> int:

        result = self.client.count(
            collection_name=self.collection_name,
            exact=True,
        )

        return result.count

    def close(self) -> None:
        self.client.close()

    def __enter__(self):
        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):
        self.close()
