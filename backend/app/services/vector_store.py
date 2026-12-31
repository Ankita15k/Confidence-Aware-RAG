import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
INDEX_DIR = PROJECT_ROOT / "artifacts" / "indexes"


class VectorStore:
    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self.index = faiss.IndexIDMap2(
            faiss.IndexFlatIP(dimension)
        )
        self.metadata: dict[int, dict[str, Any]] = {}
        self.next_id = 0

    def add(
        self,
        embeddings: np.ndarray,
        chunks: list[dict[str, Any]],
    ) -> None:
        embeddings = np.asarray(embeddings, dtype=np.float32)

        if embeddings.ndim != 2 or embeddings.shape[1] != self.dimension:
            raise ValueError("Embedding dimension mismatch.")

        if len(embeddings) != len(chunks):
            raise ValueError("Embeddings and chunks count must match.")

        if len(embeddings) == 0:
            return

        if not np.isfinite(embeddings).all():
            raise ValueError("Embeddings contain invalid values.")

        vectors = embeddings.copy()
        faiss.normalize_L2(vectors)

        ids = np.arange(
            self.next_id,
            self.next_id + len(chunks),
            dtype=np.int64,
        )

        self.index.add_with_ids(vectors, ids)

        for vector_id, chunk in zip(ids, chunks):
            self.metadata[int(vector_id)] = chunk

        self.next_id += len(chunks)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if self.index.ntotal == 0:
            return []

        query = np.asarray(query_embedding, dtype=np.float32)

        if query.ndim == 1:
            query = query.reshape(1, -1)

        if query.shape != (1, self.dimension):
            raise ValueError("Query embedding dimension mismatch.")

        if not np.isfinite(query).all():
            raise ValueError("Query embedding contains invalid values.")

        faiss.normalize_L2(query)

        scores, ids = self.index.search(
            query,
            min(top_k, self.index.ntotal),
        )

        results = []

        for score, vector_id in zip(scores[0], ids[0]):
            if vector_id == -1:
                continue

            results.append({
                "score": float(score),
                "metadata": self.metadata[int(vector_id)],
            })

        return results

    def save(self, name: str = "rag_index") -> None:
        INDEX_DIR.mkdir(parents=True, exist_ok=True)

        faiss.write_index(
            self.index,
            str(INDEX_DIR / f"{name}.faiss"),
        )

        with (INDEX_DIR / f"{name}.json").open(
            "w", encoding="utf-8"
        ) as file:
            json.dump(
                {
                    "dimension": self.dimension,
                    "next_id": self.next_id,
                    "metadata": self.metadata,
                },
                file,
                indent=2,
            )

    @classmethod
    def load(cls, name: str = "rag_index") -> "VectorStore":
        index_path = INDEX_DIR / f"{name}.faiss"
        metadata_path = INDEX_DIR / f"{name}.json"

        if not index_path.exists() or not metadata_path.exists():
            raise FileNotFoundError("Saved vector index not found.")

        with metadata_path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        store = cls(dimension=data["dimension"])
        store.index = faiss.read_index(str(index_path))
        store.next_id = data["next_id"]
        store.metadata = {
            int(key): value
            for key, value in data["metadata"].items()
        }

        if store.index.ntotal != len(store.metadata):
            raise ValueError("Index and metadata are inconsistent.")

        return store
