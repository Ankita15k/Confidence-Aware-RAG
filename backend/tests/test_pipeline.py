import yaml

from backend.app.services.pipeline import process_document


def test_process_txt_document(tmp_path):
    file = tmp_path / "sample.txt"
    file.write_text("Confidence aware retrieval testing.", encoding="utf-8")

    result = process_document(file)

    assert result["processing_report"]["status"] == "success"
    assert result["processing_report"]["total_chunks"] == 1
    assert result["chunks"][0]["document_name"] == "sample.txt"


def test_process_empty_document(tmp_path):
    file = tmp_path / "empty.txt"
    file.write_text("", encoding="utf-8")

    result = process_document(file)

    assert result["processing_report"]["status"] == "empty"
    assert result["processing_report"]["total_chunks"] == 0


def test_custom_chunking_config(tmp_path):
    file = tmp_path / "sample.txt"
    file.write_text(" ".join(f"word{i}" for i in range(100)))

    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump({
            "chunk_size": 30,
            "chunk_overlap": 5,
        }),
        encoding="utf-8",
    )

    result = process_document(file, config)

    report = result["processing_report"]

    assert report["chunk_size"] == 30
    assert report["chunk_overlap"] == 5
    assert report["total_chunks"] == 4

