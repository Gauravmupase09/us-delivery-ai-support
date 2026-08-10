from __future__ import annotations

from typing import Any

from loguru import logger
from qdrant_client.models import ScoredPoint

from app.rag.model_manager import EmbeddingModelManager
from app.rag.vector_store import KnowledgeBaseVectorStore
from app.utils.config import settings


class KnowledgeBaseRetriever:
    """
    Retrieves the most relevant knowledge-base chunks
    from Qdrant using semantic similarity.
    """

    def __init__(
        self,
        vector_store: KnowledgeBaseVectorStore | None = None,
    ) -> None:

        self.vector_store = (
            vector_store
            if vector_store is not None
            else KnowledgeBaseVectorStore()
        )

        # ----------------------------------------------------------
        # Embedding model configuration
        # ----------------------------------------------------------

        self.model_name = settings.embedding_model

        logger.info(
            "Initializing KB retriever embedding model: {}",
            self.model_name,
        )

        # Reuse the SAME cached model used by KnowledgeBaseEmbedder.
        self.model = EmbeddingModelManager.get_model(
            self.model_name
        )

        # sentence-transformers current API.
        self.embedding_dimension = (
            self.model.get_embedding_dimension()
        )

        if self.embedding_dimension is None:
            raise RuntimeError(
                "Unable to determine embedding dimension "
                f"for model: {self.model_name}"
            )

        logger.info(
            "KB retriever initialized | "
            "model={} | dimension={} | collection={}",
            self.model_name,
            self.embedding_dimension,
            self.vector_store.collection_name,
        )

    # ------------------------------------------------------------------
    # Query embedding
    # ------------------------------------------------------------------

    def _embed_query(
        self,
        query: str,
    ) -> list[float]:
        """
        Convert a user query into an embedding vector.
        """

        if not query or not query.strip():
            raise ValueError(
                "Query cannot be empty."
            )

        embedding = self.model.encode(
            query.strip(),
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        vector = embedding.tolist()

        if len(vector) != self.embedding_dimension:
            raise RuntimeError(
                "Invalid query embedding dimension: "
                f"expected {self.embedding_dimension}, "
                f"got {len(vector)}"
            )

        return vector

    # ------------------------------------------------------------------
    # Result formatting
    # ------------------------------------------------------------------

    @staticmethod
    def _format_result(
        result: ScoredPoint,
    ) -> dict[str, Any]:
        """
        Convert a Qdrant result into an application-level result.
        """

        payload = result.payload or {}

        return {
            "chunk_id": payload.get(
                "chunk_id",
                str(result.id),
            ),
            "score": float(result.score),
            "text": payload.get(
                "text",
                "",
            ),
            "metadata": payload.get(
                "metadata",
                {},
            ),
        }

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """
        Retrieve the most relevant KB chunks for a query.

        Args:
            query:
                Natural-language user query.

            top_k:
                Maximum number of results to return.

        Returns:
            Ranked list of relevant knowledge-base chunks.
        """

        if not query or not query.strip():
            raise ValueError(
                "Query cannot be empty."
            )

        if top_k <= 0:
            raise ValueError(
                "top_k must be greater than 0."
            )

        logger.info(
            "Retrieving KB chunks | query={!r} | top_k={}",
            query,
            top_k,
        )

        # ----------------------------------------------------------
        # 1. Embed the user's query
        # ----------------------------------------------------------

        query_vector = self._embed_query(
            query
        )

        # ----------------------------------------------------------
        # 2. Search Qdrant
        # ----------------------------------------------------------

        results = self.vector_store.client.query_points(
            collection_name=(
                self.vector_store.collection_name
            ),
            query=query_vector,
            limit=top_k,
            with_payload=True,
        ).points

        # ----------------------------------------------------------
        # 3. Convert Qdrant results into clean dictionaries
        # ----------------------------------------------------------

        formatted_results = [
            self._format_result(result)
            for result in results
        ]

        logger.info(
            "KB retrieval complete | query={!r} | results={}",
            query,
            len(formatted_results),
        )

        return formatted_results