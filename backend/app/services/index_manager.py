import logging
from typing import Any

from backend.app.services.database import get_all_chunks
from backend.app.services.retrieval import index_chunks
from backend.app.services.vector_store import INDEX_DIR, VectorStore


logger = logging.getLogger(__name__)

DEFAULT_INDEX_NAME = "rag_index"

_active_store: VectorStore | None = None


def get_active_store(index_name: str = DEFAULT_INDEX_NAME) -> VectorStore:
    """Return the cached active VectorStore, loading from disk if present."""
    global _active_store

    if _active_store is not None:
        return _active_store

    index_path = INDEX_DIR / f"{index_name}.faiss"
    metadata_path = INDEX_DIR / f"{index_name}.json"

    if index_path.exists() and metadata_path.exists():
        _active_store = VectorStore.load(index_name)
    else:
        _active_store = VectorStore()

    return _active_store


def set_active_store(store: VectorStore | None) -> None:
    """Set or reset the cached active VectorStore (useful for tests)."""
    global _active_store
    _active_store = store


def rebuild_index_from_db(
    document_ids: list[str] | None = None,
    index_name: str = DEFAULT_INDEX_NAME,
    persist: bool = True,
) -> dict[str, Any]:
    """
    Rebuild the FAISS index from stored database chunks so deleted documents
    can never remain searchable.
    """
    chunks = get_all_chunks(document_ids=document_ids)
    store = VectorStore()

    if chunks:
        formatted = [
            {
                "chunk_id": chunk["chunk_id"],
                "document_id": chunk["document_id"],
                "document_name": chunk.get("original_filename"),
                "page_number": chunk.get("page_number"),
                "text": chunk["text"],
                "word_count": chunk.get("word_count"),
                "start_word": chunk.get("start_word"),
                "end_word": chunk.get("end_word"),
            }
            for chunk in chunks
        ]
        index_chunks(formatted, store)

    if persist:
        store.save(index_name)

    set_active_store(store)
    logger.info(
        "Rebuilt FAISS index '%s' with %d vectors.",
        index_name,
        store.index.ntotal,
    )

    return {
        "index_name": index_name,
        "indexed_chunks": store.index.ntotal,
        "document_ids": document_ids,
    }
