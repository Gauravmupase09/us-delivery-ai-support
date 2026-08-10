from app.rag.loader import KnowledgeBaseLoader
from app.rag.chunker import KnowledgeBaseChunker
from app.rag.embedder import KnowledgeBaseEmbedder
from app.rag.vector_store import KnowledgeBaseVectorStore
from app.rag.retriever import KnowledgeBaseRetriever
from app.utils.logger import logger


def _log_retrieval_results(
    query: str,
    results: list[dict],
) -> None:
    """Log retrieved chunks with ranking and similarity scores."""

    logger.info(
        "=========================================================="
    )
    logger.info(
        "Retrieval results | query={!r} | results={}",
        query,
        len(results),
    )

    for rank, result in enumerate(results, start=1):

        metadata = result["metadata"]

        text_preview = (
            result["text"]
            .replace("\n", " ")
            .strip()
        )

        if len(text_preview) > 150:
            text_preview = (
                text_preview[:150]
                + "..."
            )

        logger.info(
            "Rank {} | score={:.4f} | chunk_id={} | source={}",
            rank,
            result["score"],
            result["chunk_id"],
            metadata.get("source"),
        )

        logger.info(
            "         heading={} | text={}",
            metadata.get("heading_path"),
            text_preview,
        )

    logger.info(
        "=========================================================="
    )


def test_kb_retriever() -> None:
    """Verify semantic retrieval from the KB."""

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

    embedded_chunks = embedder.embed(chunks)

    assert len(embedded_chunks) == len(chunks)

    logger.info(
        "Embeddings generated: {}",
        len(embedded_chunks),
    )

    # ----------------------------------------------------------
    # Initialize Qdrant
    # ----------------------------------------------------------

    vector_store = KnowledgeBaseVectorStore()

    vector_store.initialize()

    upserted_count = vector_store.upsert(
        embedded_chunks
    )

    assert upserted_count == len(
        embedded_chunks
    )

    logger.success(
        "Qdrant prepared with {} points.",
        upserted_count,
    )

    # ----------------------------------------------------------
    # Initialize retriever
    # ----------------------------------------------------------

    retriever = KnowledgeBaseRetriever(
        vector_store=vector_store
    )

    logger.success(
        "Retriever initialized."
    )

    # ----------------------------------------------------------
    # Test SSO retrieval
    # ----------------------------------------------------------

    sso_query = (
        "Users are unable to login through SSO"
    )

    results = retriever.retrieve(
        sso_query,
        top_k=5,
    )

    assert results
    assert len(results) <= 5

    _log_retrieval_results(
        sso_query,
        results,
    )

    for result in results:

        assert result["chunk_id"]
        assert result["text"].strip()
        assert result["metadata"]

        assert isinstance(
            result["score"],
            float,
        )

    assert any(
        result["metadata"]["source"]
        == (
            "knowledge_base/"
            "troubleshooting/"
            "authentication-sso.md"
        )
        for result in results
    )

    logger.success(
        "SSO retrieval validation passed."
    )

    # ----------------------------------------------------------
    # Verify score ordering
    # ----------------------------------------------------------

    scores = [
        result["score"]
        for result in results
    ]

    assert scores == sorted(
        scores,
        reverse=True,
    )

    logger.success(
        "Retrieval score ordering validation passed."
    )

    # ----------------------------------------------------------
    # Test billing retrieval
    # ----------------------------------------------------------

    billing_query = (
        "How do billing plans and pricing work?"
    )

    billing_results = retriever.retrieve(
        billing_query,
        top_k=5,
    )

    assert billing_results

    _log_retrieval_results(
        billing_query,
        billing_results,
    )

    assert any(
        result["metadata"]["source"]
        == (
            "knowledge_base/"
            "billing/"
            "billing-and-plans.md"
        )
        for result in billing_results
    )

    logger.success(
        "Billing retrieval validation passed."
    )

    # ----------------------------------------------------------
    # Test product retrieval
    # ----------------------------------------------------------

    product_query = (
        "How does CloudSync work?"
    )

    product_results = retriever.retrieve(
        product_query,
        top_k=5,
    )

    assert product_results

    _log_retrieval_results(
        product_query,
        product_results,
    )

    assert any(
        result["metadata"]["source"]
        == (
            "knowledge_base/"
            "products/"
            "cloudsync.md"
        )
        for result in product_results
    )

    logger.success(
        "Product retrieval validation passed."
    )

    # ----------------------------------------------------------
    # Test invalid queries
    # ----------------------------------------------------------

    try:
        retriever.retrieve(
            "",
            top_k=5,
        )

        assert False, (
            "Empty query should raise ValueError."
        )

    except ValueError:
        pass

    try:
        retriever.retrieve(
            "test query",
            top_k=0,
        )

        assert False, (
            "Invalid top_k should raise ValueError."
        )

    except ValueError:
        pass

    logger.success(
        "Invalid query validation passed."
    )

    # ----------------------------------------------------------
    # Final validation
    # ----------------------------------------------------------

    logger.success(
        "KB retriever test passed successfully."
    )


if __name__ == "__main__":
    test_kb_retriever()