import re
from typing import Any


def normalize_text(text: str) -> str:
    """Normalize extracted document text."""
    text = text.replace("\x00", "")
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def chunk_document(
    document: dict[str, Any],
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> list[dict[str, Any]]:
    """Split document text into overlapping word-based chunks."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be non-negative and smaller than chunk_size"
        )

    chunks = []
    step = chunk_size - chunk_overlap

    for page in document["pages"]:
        text = normalize_text(page["text"])
        words = text.split()

        for start in range(0, len(words), step):
            chunk_words = words[start:start + chunk_size]

            if not chunk_words:
                continue

            chunks.append({
                "chunk_id": f'{document["document_name"]}_p{page["page_number"]}_c{len(chunks) + 1}',
                "document_name": document["document_name"],
                "page_number": page["page_number"],
                "text": " ".join(chunk_words),
                "word_count": len(chunk_words),
                "start_word": start,
                "end_word": start + len(chunk_words),
            })

    return chunks
