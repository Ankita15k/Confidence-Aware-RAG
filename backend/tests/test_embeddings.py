import numpy as np
import pytest

from backend.app.services.embeddings import generate_embeddings


def test_generate_embeddings_shape():
    result = generate_embeddings(["First test sentence.", "Second test sentence."])

    assert result.shape == (2, 384)
    assert result.dtype == np.float32


def test_embeddings_are_normalized():
    result = generate_embeddings(["Testing normalized embeddings."])

    assert np.linalg.norm(result[0]) == pytest.approx(1.0, abs=1e-5)


def test_empty_input():
    result = generate_embeddings([])

    assert result.shape == (0, 384)


def test_invalid_text():
    with pytest.raises(ValueError):
        generate_embeddings(["Valid text", ""])
