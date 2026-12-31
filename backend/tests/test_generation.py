import pytest

from backend.app.services import generation


def test_generate_with_empty_results():
    result = generation.generate_answer(
        "What is RAG?",
        [],
    )

    assert "insufficient evidence" in result["answer"].lower()
    assert result["sources"] == []


def test_generate_with_missing_text():
    result = generation.generate_answer(
        "What is RAG?",
        [{"score": 0.8, "metadata": {}}],
    )

    assert result["answer"] == "No usable evidence was retrieved."
    assert result["sources"] == []


def test_generate_rejects_empty_query():
    with pytest.raises(ValueError):
        generation.generate_answer("", [])


def test_generate_extracts_source_metadata(monkeypatch):
    class FakeTokenizer:
        eos_token_id = 0

        def apply_chat_template(self, messages, **kwargs):
            return "fake prompt"

        def __call__(self, prompt, **kwargs):
            import torch
            return {"input_ids": torch.tensor([[1, 2]])}

        def decode(self, tokens, **kwargs):
            return "RAG retrieves relevant evidence. [Source 1]"

    class FakeModel:
        def generate(self, **kwargs):
            import torch
            return torch.tensor([[1, 2, 3, 4]])

    class FakeGenerator:
        tokenizer = FakeTokenizer()
        model = FakeModel()

        def generate(self, query, results):
            return generation.AnswerGenerator.generate(
                self, query, results
            )

    monkeypatch.setattr(
        generation,
        "_generator",
        FakeGenerator(),
    )

    result = generation.generate_answer(
        "What is RAG?",
        [{
            "score": 0.91,
            "metadata": {
                "chunk_id": "doc1_p1_c1",
                "document_name": "doc1.pdf",
                "page_number": 1,
                "text": "RAG combines retrieval with generation.",
            },
        }],
    )

    assert result["answer"] == "RAG retrieves relevant evidence. [Source 1]"
    assert result["abstained"] is False
    assert result["cited_source_ids"] == [1]
    assert result["invalid_citations"] == []
    assert result["citations_valid"] is True
    assert len(result["sources"]) == 1
    assert result["sources"][0]["score"] == 0.91
    assert result["sources"][0]["metadata"]["chunk_id"] == "doc1_p1_c1"


def test_validate_citations_flags_unknown_source_ids():
    sources = [{"source_id": 1}, {"source_id": 2}]
    report = generation.validate_citations(
        "Supported [Source 1] and hallucinated [Source 99].",
        sources,
    )

    assert report["cited_source_ids"] == [1]
    assert report["invalid_citations"] == [99]
    assert report["citations_valid"] is False
