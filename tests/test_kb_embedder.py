import json
from pathlib import Path

from app.rag.chunker import KnowledgeBaseChunker
from app.rag.embedder import KnowledgeBaseEmbedder
from app.rag.loader import KnowledgeBaseLoader
from app.rag.model_manager import EmbeddingModelManager
from app.utils.logger import logger


def test_kb_embedder() -> None:
    """Verify KB embedding, caching, and ingestion tracking."""

    # --------------------------------------------------------------
    # Load documents
    # --------------------------------------------------------------

    loader = KnowledgeBaseLoader()

    documents = loader.load()

    assert len(documents) == 9

    logger.info(
        "Documents loaded: {}",
        len(documents),
    )

    # --------------------------------------------------------------
    # Chunk documents
    # --------------------------------------------------------------

    chunker = KnowledgeBaseChunker()

    chunks = chunker.chunk(documents)

    assert len(chunks) > len(documents)

    logger.info(
        "Chunks generated: {}",
        len(chunks),
    )

    # --------------------------------------------------------------
    # Generate embeddings
    # --------------------------------------------------------------

    embedder = KnowledgeBaseEmbedder()

    embedded_chunks = embedder.embed(chunks)

    # --------------------------------------------------------------
    # Basic validation
    # --------------------------------------------------------------

    assert len(embedded_chunks) == len(chunks)

    logger.info(
        "Embeddings generated: {}",
        len(embedded_chunks),
    )

    # --------------------------------------------------------------
    # Validate embedding dimension
    # --------------------------------------------------------------

    assert embedder.embedding_dimension == 384

    logger.success(
        "Embedding dimension validation passed: {}",
        embedder.embedding_dimension,
    )

    # --------------------------------------------------------------
    # Validate every embedded chunk
    # --------------------------------------------------------------

    chunk_ids = set()

    for chunk in embedded_chunks:

        # Original chunk fields must remain.
        assert chunk["chunk_id"]
        assert chunk["chunk_index"] >= 0
        assert chunk["text"].strip()
        assert chunk["metadata"]

        # Embedding must exist.
        assert "embedding" in chunk
        assert chunk["embedding"]

        # Embedding dimension must match the loaded model.
        assert len(chunk["embedding"]) == (
            embedder.embedding_dimension
        )

        # Embedding values should be numeric.
        assert all(
            isinstance(value, (int, float))
            for value in chunk["embedding"]
        )

        # Chunk IDs must remain unique.
        assert chunk["chunk_id"] not in chunk_ids

        chunk_ids.add(
            chunk["chunk_id"]
        )

    logger.success(
        "Embedding structure validation passed."
    )

    # --------------------------------------------------------------
    # Verify metadata preservation
    # --------------------------------------------------------------

    for original, embedded in zip(
        chunks,
        embedded_chunks,
    ):
        assert (
            original["chunk_id"]
            == embedded["chunk_id"]
        )

        assert (
            original["chunk_index"]
            == embedded["chunk_index"]
        )

        assert (
            original["text"]
            == embedded["text"]
        )

        assert (
            original["metadata"]
            == embedded["metadata"]
        )

    logger.success(
        "Chunk and metadata preservation test passed."
    )

    # --------------------------------------------------------------
    # Verify ingestion tracker
    # --------------------------------------------------------------

    tracker_path = Path(
        "tracking/ingestion_tracker.json"
    )

    assert tracker_path.exists()

    with tracker_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        tracker = json.load(file)

    documents_tracker = tracker["documents"]

    assert len(documents_tracker) == 9

    for source, document in documents_tracker.items():

        assert document["status"] == "embedded"

        assert document["chunk_count"] > 0

        assert (
            document["embedding_count"]
            == document["chunk_count"]
        )

        assert (
            document["embedding_model"]
            == embedder.model_name
        )

        assert (
            document["embedding_dimension"]
            == embedder.embedding_dimension
        )

        assert document["embedding_at"]

        # Qdrant has not happened yet.
        assert document["qdrant_points"] == 0
        assert document["qdrant_collection"] is None

        assert document["error"] is None

    logger.success(
        "Ingestion tracker embedding metadata validation passed."
    )

    # --------------------------------------------------------------
    # Verify model caching
    # --------------------------------------------------------------

    first_embedder = KnowledgeBaseEmbedder()

    second_embedder = KnowledgeBaseEmbedder()

    assert EmbeddingModelManager.is_cached(
        first_embedder.model_name
    )

    # Both embedders must use the exact same
    # SentenceTransformer instance.
    assert first_embedder.model is second_embedder.model

    logger.success(
        "Embedding model caching test passed."
    )

    # --------------------------------------------------------------
    # Verify deterministic embeddings
    # --------------------------------------------------------------

    second_run = embedder.embed(chunks)

    assert len(second_run) == len(
        embedded_chunks
    )

    for first, second in zip(
        embedded_chunks,
        second_run,
    ):
        assert (
            first["chunk_id"]
            == second["chunk_id"]
        )

        assert (
            first["embedding"]
            == second["embedding"]
        )

    logger.success(
        "Embedding determinism test passed."
    )

    # --------------------------------------------------------------
    # Final validation
    # --------------------------------------------------------------

    logger.success(
        "KB embedder test passed: {} embeddings generated.",
        len(embedded_chunks),
    )


if __name__ == "__main__":
    test_kb_embedder()