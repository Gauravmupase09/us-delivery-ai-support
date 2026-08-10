from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from loguru import logger

from app.rag.model_manager import EmbeddingModelManager
from app.utils.config import settings


class KnowledgeBaseEmbedder:
    """
    Generates vector embeddings for knowledge-base chunks
    using the embedding model configured in settings.

    Also updates ingestion_tracker.json with embedding
    status and embedding metadata.
    """

    def __init__(
        self,
        tracking_dir: str | Path = "tracking",
    ) -> None:
        self.tracking_dir = Path(tracking_dir)

        self.tracker_path = (
            self.tracking_dir / "ingestion_tracker.json"
        )

        # ----------------------------------------------------------
        # Embedding model configuration
        # ----------------------------------------------------------

        self.model_name = settings.embedding_model

        logger.info(
            "Initializing embedding model: {}",
            self.model_name,
        )

        # Use the shared model manager instead of creating a new
        # SentenceTransformer instance every time.
        self.model = EmbeddingModelManager.get_model(
            self.model_name
        )

        # sentence-transformers renamed this method.
        self.embedding_dimension = (
            self.model.get_embedding_dimension()
        )

        if self.embedding_dimension is None:
            raise RuntimeError(
                "Unable to determine embedding dimension "
                f"for model: {self.model_name}"
            )

        logger.info(
            "Embedding model ready: {} | dimension={}",
            self.model_name,
            self.embedding_dimension,
        )

    # ------------------------------------------------------------------
    # Tracker helpers
    # ------------------------------------------------------------------

    def _read_tracker(self) -> dict[str, Any]:
        """Read the ingestion tracker."""

        if not self.tracker_path.exists():
            raise FileNotFoundError(
                f"Ingestion tracker not found: "
                f"{self.tracker_path}"
            )

        try:
            with self.tracker_path.open(
                "r",
                encoding="utf-8",
            ) as file:
                return json.load(file)

        except json.JSONDecodeError as error:
            raise RuntimeError(
                f"Invalid ingestion tracker JSON: "
                f"{self.tracker_path}"
            ) from error

    def _write_tracker(
        self,
        tracker: dict[str, Any],
    ) -> None:
        """Write the ingestion tracker."""

        self.tracking_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        with self.tracker_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                tracker,
                file,
                indent=2,
                ensure_ascii=False,
            )

    def _update_tracker(
        self,
        embedded_chunks: list[dict[str, Any]],
    ) -> None:
        """
        Update embedding-related fields in the ingestion tracker.

        Existing loader/chunker information is preserved.
        """

        tracker = self._read_tracker()

        documents = tracker.get(
            "documents",
            {},
        )

        # Group embedded chunks by source document.
        chunks_by_source: dict[
            str,
            list[dict[str, Any]],
        ] = {}

        for chunk in embedded_chunks:
            source = chunk["metadata"]["source"]

            chunks_by_source.setdefault(
                source,
                [],
            ).append(chunk)

        embedding_timestamp = datetime.now(
            timezone.utc
        ).isoformat()

        for source, source_chunks in (
            chunks_by_source.items()
        ):
            if source not in documents:
                logger.warning(
                    "Source not found in tracker: {}",
                    source,
                )
                continue

            document = documents[source]

            document["status"] = "embedded"

            document["embedding_count"] = len(
                source_chunks
            )

            document["embedding_model"] = (
                self.model_name
            )

            document["embedding_dimension"] = (
                self.embedding_dimension
            )

            document["embedding_at"] = (
                embedding_timestamp
            )

            # Qdrant has not happened yet.
            # Preserve these values for Phase 3.4.
            document.setdefault(
                "qdrant_points",
                0,
            )

            document.setdefault(
                "qdrant_collection",
                None,
            )

            document["error"] = None

            logger.info(
                "Updated embedding tracker: {} | "
                "embeddings={} | dimension={}",
                source,
                len(source_chunks),
                self.embedding_dimension,
            )

        self._write_tracker(tracker)

    # ------------------------------------------------------------------
    # Embedding
    # ------------------------------------------------------------------

    def _embed_texts(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """
        Generate embeddings for a batch of texts.
        """

        if not texts:
            return []

        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        return embeddings.tolist()

    def embed(
        self,
        chunks: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Generate embeddings for all KB chunks.

        Existing chunk information is preserved and
        the generated embedding is added to each chunk.

        The ingestion tracker is updated after successful
        embedding.
        """

        if not chunks:
            logger.warning(
                "No chunks provided for embedding."
            )
            return []

        logger.info(
            "Starting KB embedding for {} chunks",
            len(chunks),
        )

        texts = [
            chunk["text"]
            for chunk in chunks
        ]

        embeddings = self._embed_texts(texts)

        if len(embeddings) != len(chunks):
            raise RuntimeError(
                "Embedding count does not match chunk count."
            )

        embedded_chunks: list[
            dict[str, Any]
        ] = []

        for chunk, embedding in zip(
            chunks,
            embeddings,
        ):
            if len(embedding) != (
                self.embedding_dimension
            ):
                raise RuntimeError(
                    f"Invalid embedding dimension for "
                    f"chunk {chunk['chunk_id']}: "
                    f"expected "
                    f"{self.embedding_dimension}, "
                    f"got {len(embedding)}"
                )

            embedded_chunk = {
                **chunk,
                "embedding": embedding,
            }

            embedded_chunks.append(
                embedded_chunk
            )

        # Update tracker only after ALL embeddings
        # have been generated and validated successfully.
        self._update_tracker(
            embedded_chunks
        )

        logger.success(
            "KB embedding complete: {} embeddings generated",
            len(embedded_chunks),
        )

        return embedded_chunks