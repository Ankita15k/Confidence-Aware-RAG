from datetime import datetime, timezone
import hashlib
import json
import logging
from typing import Any

from backend.app.services.database import get_all_chunks
from backend.app.services.retrieval import index_chunks
from backend.app.services.vector_store import INDEX_DIR, VectorStore


logger = logging.getLogger(__name__)

DEFAULT_INDEX_NAME = "rag_index"

_active_store: VectorStore | None = None


def _compute_corpus_checksum(chunks: list[dict[str, Any]]) -> str:
    """Compute a deterministic SHA-256 checksum over indexed chunk IDs and text."""
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(str(chunk.get("chunk_id", "")).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(chunk.get("text", "")).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _write_manifest(
    index_name: str,
    store: VectorStore,
    chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Persist an index manifest alongside the FAISS index for reproducibility."""
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {
        "index_name": index_name,
        "vector_count": int(store.index.ntotal),
        "dimension": int(store.dimension),
        "document_ids": sorted(
            {c["document_id"] for c in chunks if c.get("document_id")}
        ),
        "corpus_checksum_sha256": _compute_corpus_checksum(chunks),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = INDEX_DIR / f"{index_name}.manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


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

    manifest = None
    if persist:
        store.save(index_name)
        manifest = _write_manifest(index_name, store, chunks)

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
        "corpus_checksum_sha256": manifest["corpus_checksum_sha256"]
        if manifest
        else _compute_corpus_checksum(chunks),
    }
