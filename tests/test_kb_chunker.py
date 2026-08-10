from pathlib import Path

from app.rag.chunker import KnowledgeBaseChunker
from app.rag.loader import KnowledgeBaseLoader
from app.utils.logger import logger


def test_kb_chunker() -> None:
    """Verify structure-aware KB chunking."""

    loader = KnowledgeBaseLoader()

    documents = loader.load()

    chunker = KnowledgeBaseChunker()

    chunks = chunker.chunk(documents)

    logger.info(
        "Documents loaded: {}",
        len(documents),
    )

    logger.info(
        "Total chunks generated: {}",
        len(chunks),
    )

    # --------------------------------------------------------------
    # Basic validation
    # --------------------------------------------------------------

    assert len(documents) == 9
    assert len(chunks) > len(documents)

    # --------------------------------------------------------------
    # Validate every chunk
    # --------------------------------------------------------------

    chunk_ids = set()

    for chunk in chunks:
        assert chunk["chunk_id"]
        assert chunk["chunk_index"] >= 0
        assert chunk["text"].strip()

        metadata = chunk["metadata"]

        assert metadata["source"]
        assert metadata["document_type"]
        assert metadata["document_title"]

        assert "heading_path" in metadata
        assert isinstance(
            metadata["heading_path"],
            list,
        )

        # Chunk IDs must be unique.
        assert chunk["chunk_id"] not in chunk_ids

        chunk_ids.add(
            chunk["chunk_id"]
        )

    # --------------------------------------------------------------
    # Validate generated tracking files
    # --------------------------------------------------------------

    chunks_dir = Path("tracking/chunks")

    assert chunks_dir.exists()

    generated_files = list(
        chunks_dir.glob("*.json")
    )

    assert len(generated_files) == 9

    logger.info(
        "Chunk tracking files generated: {}",
        len(generated_files),
    )

    # --------------------------------------------------------------
    # Validate specific document
    # --------------------------------------------------------------

    analyticshub_chunks = [
        chunk
        for chunk in chunks
        if chunk["metadata"]["source"]
        == "knowledge_base/products/analyticshub.md"
    ]

    assert analyticshub_chunks

    logger.info(
        "AnalyticsHub chunks: {}",
        len(analyticshub_chunks),
    )

    # --------------------------------------------------------------
    # Validate tables remain intact
    # --------------------------------------------------------------

    table_chunks = [
        chunk
        for chunk in analyticshub_chunks
        if "| Feature | Starter |" in chunk["text"]
    ]

    assert len(table_chunks) == 1

    table = table_chunks[0]["text"]

    assert "|---------|---------|--------------|----------|" in table
    assert "| Dashboards |" in table
    assert "| Scheduled reports |" in table
    assert "| Export row limit |" in table

    logger.success(
        "Table preservation test passed."
    )

    # --------------------------------------------------------------
    # Validate heading metadata
    # --------------------------------------------------------------

    for chunk in analyticshub_chunks:
        heading_path = chunk["metadata"][
            "heading_path"
        ]

        assert heading_path

    logger.success(
        "Heading metadata validation passed."
    )

    # --------------------------------------------------------------
    # Validate deterministic chunk IDs
    # --------------------------------------------------------------

    first_run_ids = [
        chunk["chunk_id"]
        for chunk in chunks
    ]

    second_run_chunks = chunker.chunk(
        documents
    )

    second_run_ids = [
        chunk["chunk_id"]
        for chunk in second_run_chunks
    ]

    assert first_run_ids == second_run_ids

    logger.success(
        "Deterministic chunk ID test passed."
    )

    logger.success(
        "KB chunker test passed: {} chunks generated.",
        len(chunks),
    )


if __name__ == "__main__":
    test_kb_chunker()