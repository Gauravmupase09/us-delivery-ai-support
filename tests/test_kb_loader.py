from pathlib import Path

from app.rag.loader import KnowledgeBaseLoader
from app.utils.logger import logger


KNOWLEDGE_BASE_DIR = Path("knowledge_base")


def test_kb_loader() -> None:
    """Verify that all KB Markdown files are loaded successfully."""

    loader = KnowledgeBaseLoader(
        knowledge_base_dir=KNOWLEDGE_BASE_DIR,
    )

    documents = loader.load()

    expected_files = sorted(
        KNOWLEDGE_BASE_DIR.rglob("*.md")
    )

    logger.info(
        "Expected KB documents: {}",
        len(expected_files),
    )

    logger.info(
        "Loaded KB documents: {}",
        len(documents),
    )

    assert len(documents) == len(expected_files)

    assert len(documents) > 0

    for document in documents:
        source = document.metadata["source"]
        document_type = document.metadata["document_type"]
        title = document.metadata["document_title"]

        logger.info(
            "Loaded document | source={} | type={} | title={}",
            source,
            document_type,
            title,
        )

        assert source
        assert document_type
        assert title
        assert document.page_content.strip()

    logger.success(
        "Knowledge base loader test passed: "
        "{} documents loaded successfully.",
        len(documents),
    )

    product_documents = {
        document.metadata["document_title"]: document.metadata["product"]
        for document in documents
        if document.metadata["document_type"] == "product"
    }

    expected_products = {
        "AnalyticsHub — Product Reference": "AnalyticsHub",
        "CloudSync — Product Reference": "CloudSync",
        "DataBridge Pro — Product Reference": "DataBridge Pro",
        "SecureVault — Product Reference": "SecureVault",
        "WorkflowEngine — Product Reference": "WorkflowEngine",
    }

    assert product_documents == expected_products

    logger.success(
        "Canonical product metadata test passed."
    )


if __name__ == "__main__":
    test_kb_loader()