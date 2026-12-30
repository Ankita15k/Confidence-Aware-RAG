from pathlib import Path
from typing import Any

import pymupdf


SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


def extract_document(file_path: str | Path) -> dict[str, Any]:
    path = Path(file_path)

    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Document not found: {path}")

    extension = path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {extension}")

    pages = []

    if extension == ".pdf":
        with pymupdf.open(path) as document:
            for index, page in enumerate(document):
                text = page.get_text("text").strip()

                pages.append({
                    "page_number": index + 1,
                    "text": text,
                })

            metadata = document.metadata or {}

    else:
        text = path.read_text(encoding="utf-8-sig").strip()

        pages.append({
            "page_number": 1,
            "text": text,
        })

        metadata = {}

    full_text = "\n\n".join(
        page["text"] for page in pages if page["text"]
    )

    return {
        "document_name": path.name,
        "file_type": extension.lstrip("."),
        "metadata": metadata,
        "pages": pages,
        "full_text": full_text,
        "page_count": len(pages),
        "is_empty": not bool(full_text.strip()),
    }
