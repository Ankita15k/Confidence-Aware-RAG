from functools import lru_cache
from typing import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer

from backend.app.services.pipeline import load_chunking_config


@lru_cache(maxsize=1)
def load_embedding_model() -> SentenceTransformer:
    config = load_chunking_config()
    model_name = "sentence-transformers/all-MiniLM-L6-v2"

    return SentenceTransformer(model_name)


def generate_embeddings(
    texts: Sequence[str],
    normalize: bool = True,
) -> np.ndarray:
    if not texts:
        return np.empty((0, 384), dtype=np.float32)

    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("All input texts must be non-empty strings.")

    model = load_embedding_model()

    embeddings = model.encode(
        list(texts),
        convert_to_numpy=True,
        normalize_embeddings=normalize,
        show_progress_bar=False,
    )

    return np.asarray(embeddings, dtype=np.float32)

