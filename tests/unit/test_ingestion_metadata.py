from unittest.mock import Mock

import pytest

from src.ingestion.pipeline import IngestionPipeline


@pytest.mark.parametrize(
    "source_name",
    [
        "report.txt",
        r"C:\Documents\report.txt",
        "/home/user/report.txt",
    ],
)
def test_original_filename_preserved(tmp_path, source_name):
    temporary_file = tmp_path / "temporary_upload.txt"
    temporary_file.write_text(
        "RAG metadata regression testing.",
        encoding="utf-8",
    )

    manager = Mock()
    manager.add_documents.return_value = 1

    pipeline = IngestionPipeline(
        chunking_strategy="recursive",
        embedding_manager=manager,
    )

    count = pipeline.ingest_file(
        temporary_file,
        source_name=source_name,
    )

    chunks = manager.add_documents.call_args.args[0]

    assert count == 1
    assert chunks

    for chunk in chunks:
        assert chunk.metadata["file_name"] == "report.txt"
        assert chunk.metadata["source"] == "upload://report.txt"
