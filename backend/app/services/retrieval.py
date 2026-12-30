from typing import Any

from backend.app.services.embeddings import generate_embeddings
from backend.app.services.vector_store import VectorStore


def index_chunks(
    chunks: list[dict[str, Any]],
    store: VectorStore,
) -> int:
    if not chunks:
        return 0

    texts = [chunk["text"] for chunk in chunks]
    embeddings = generate_embeddings(texts)

    store.add(embeddings, chunks)

    return len(chunks)


def retrieve_chunks(
    query: str,
    store: VectorStore,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    query_embedding = generate_embeddings([query])

    return store.search(
        query_embedding[0],
        top_k=top_k,
    )
