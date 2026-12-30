from pathlib import Path
from typing import Any

import yaml

from backend.app.services.ingestion import extract_document
from backend.app.services.chunking import chunk_document


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = PROJECT_ROOT / "experiments" / "configs" / "base.yaml"


def load_chunking_config(
    config_path: str | Path = DEFAULT_CONFIG,
) -> dict[str, Any]:
    path = Path(config_path)

    if not path.exists():
        raise FileNotFoundError(f"Configuration not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    return {
        "chunk_size": int(config.get("chunk_size", 500)),
        "chunk_overlap": int(config.get("chunk_overlap", 80)),
    }


def process_document(
    file_path: str | Path,
    config_path: str | Path = DEFAULT_CONFIG,
) -> dict[str, Any]:
    document = extract_document(file_path)
    config = load_chunking_config(config_path)

    chunks = chunk_document(
        document,
        chunk_size=config["chunk_size"],
        chunk_overlap=config["chunk_overlap"],
    )

    return {
        "document": {
            "document_name": document["document_name"],
            "file_type": document["file_type"],
            "metadata": document["metadata"],
            "page_count": document["page_count"],
        },
        "chunks": chunks,
        "processing_report": {
            "is_empty": document["is_empty"],
            "total_pages": document["page_count"],
            "total_chunks": len(chunks),
            "chunk_size": config["chunk_size"],
            "chunk_overlap": config["chunk_overlap"],
            "status": "empty" if document["is_empty"] else "success",
        },
    }
