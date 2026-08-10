from app.rag.loader import KnowledgeBaseLoader
from app.rag.chunker import KnowledgeBaseChunker
from app.rag.embedder import KnowledgeBaseEmbedder
from app.rag.vector_store import KnowledgeBaseVectorStore
from app.utils.logger import logger


def test_kb_vector_store() -> None:
    """Verify KB vector storage in Qdrant."""

    # ----------------------------------------------------------
    # Load documents
    # ----------------------------------------------------------

    loader = KnowledgeBaseLoader()

    documents = loader.load()

    assert len(documents) == 9

    logger.info(
        "Documents loaded: {}",
        len(documents),
    )

    # ----------------------------------------------------------
    # Chunk documents
    # ----------------------------------------------------------

    chunker = KnowledgeBaseChunker()

    chunks = chunker.chunk(documents)

    assert len(chunks) > len(documents)

    logger.info(
        "Chunks generated: {}",
        len(chunks),
    )

    # ----------------------------------------------------------
    # Generate embeddings
    # ----------------------------------------------------------

    embedder = KnowledgeBaseEmbedder()

    embedded_chunks = embedder.embed(
        chunks
    )

    assert len(embedded_chunks) == len(chunks)

    logger.info(
        "Embeddings generated: {}",
        len(embedded_chunks),
    )

    # ----------------------------------------------------------
    # Initialize vector store
    # ----------------------------------------------------------

    vector_store = KnowledgeBaseVectorStore()

    vector_store.initialize()

    logger.success(
        "Qdrant initialization test passed."
    )

    # ----------------------------------------------------------
    # Upsert vectors
    # ----------------------------------------------------------

    upserted_count = vector_store.upsert(
        embedded_chunks
    )

    assert upserted_count == len(
        embedded_chunks
    )

    logger.success(
        "Qdrant upsert test passed: {} points",
        upserted_count,
    )

    # ----------------------------------------------------------
    # Verify collection count
    # ----------------------------------------------------------

    qdrant_count = vector_store.count()

    assert qdrant_count == len(
        embedded_chunks
    )

    logger.success(
        "Qdrant point count validation passed: {}",
        qdrant_count,
    )

    # ----------------------------------------------------------
    # Verify collection name
    # ----------------------------------------------------------

    assert (
        vector_store.collection_name
        == "support_knowledge_base"
    )

    logger.success(
        "Qdrant collection validation passed."
    )

    # ----------------------------------------------------------
    # Verify idempotent upsert
    # ----------------------------------------------------------

    second_count = vector_store.upsert(
        embedded_chunks
    )

    assert second_count == len(
        embedded_chunks
    )

    final_count = vector_store.count()

    assert final_count == len(
        embedded_chunks
    )

    logger.success(
        "Idempotent upsert test passed."
    )

    logger.success(
        "KB vector store test passed: {} points stored.",
        final_count,
    )


if __name__ == "__main__":
    test_kb_vector_store()