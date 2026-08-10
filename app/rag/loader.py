from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from loguru import logger


class KnowledgeBaseLoader:
    """
    Loads Markdown knowledge-base documents and records
    ingestion status in the tracking directory.
    """

    def __init__(
        self,
        knowledge_base_dir: str | Path = "knowledge_base",
        tracking_dir: str | Path = "tracking",
    ) -> None:
        self.knowledge_base_dir = Path(knowledge_base_dir)
        self.tracking_dir = Path(tracking_dir)

        self.tracker_path = (
            self.tracking_dir / "ingestion_tracker.json"
        )
        self.chunks_dir = self.tracking_dir / "chunks"

        self._initialize_tracking()

    def _initialize_tracking(self) -> None:
        """Create tracking directories/files if they don't exist."""

        self.tracking_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.chunks_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        if not self.tracker_path.exists():
            self._write_tracker(
                {
                    "documents": {},
                    "summary": {
                        "total_documents": 0,
                        "loaded_documents": 0,
                        "failed_documents": 0,
                    },
                }
            )

    def _read_tracker(self) -> dict[str, Any]:
        """Read the ingestion tracker."""

        try:
            with self.tracker_path.open(
                "r",
                encoding="utf-8",
            ) as file:
                return json.load(file)

        except (
            json.JSONDecodeError,
            FileNotFoundError,
        ):
            logger.warning(
                "Tracker file missing or invalid. "
                "Creating a new tracker."
            )

            return {
                "documents": {},
                "summary": {
                    "total_documents": 0,
                    "loaded_documents": 0,
                    "failed_documents": 0,
                },
            }

    def _write_tracker(
        self,
        tracker: dict[str, Any],
    ) -> None:
        """Write the ingestion tracker to disk."""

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

    @staticmethod
    def _get_document_type(
        relative_path: Path,
    ) -> str:
        """
        Determine document type from the top-level KB directory.

        Example:
            knowledge_base/products/cloudsync.md
            -> product
        """

        category = relative_path.parts[0].lower()

        mapping = {
            "products": "product",
            "troubleshooting": "troubleshooting",
            "billing": "billing",
            "onboarding": "onboarding",
        }

        return mapping.get(
            category,
            category,
        )

    @staticmethod
    def _get_document_title(
        content: str,
    ) -> str | None:
        """Extract the first level-one Markdown heading."""

        for line in content.splitlines():
            stripped = line.strip()

            if (
                stripped.startswith("# ")
                and not stripped.startswith("## ")
            ):
                return stripped[2:].strip()

        return None

    @classmethod
    def _get_product(
        cls,
        document_type: str,
        document_title: str | None,
    ) -> str | None:
        """
        Determine the canonical product name from the document title.

        The document title is the source of truth.

        Example:
            AnalyticsHub — Product Reference
            -> AnalyticsHub

            DataBridge Pro — Product Reference
            -> DataBridge Pro
        """

        if document_type != "product":
            return None

        if not document_title:
            return None

        suffix = " — Product Reference"

        if document_title.endswith(suffix):
            return document_title.removesuffix(
                suffix
            ).strip()

        # Fallback:
        # If the title doesn't follow the expected naming
        # convention, preserve the title instead of deriving
        # a potentially incorrect product name from the filename.
        return document_title.strip()

    def _build_document_metadata(
        self,
        file_path: Path,
        content: str,
    ) -> dict[str, Any]:
        """Build document-level metadata."""

        relative_path = file_path.relative_to(
            self.knowledge_base_dir
        )

        document_type = self._get_document_type(
            relative_path
        )

        document_title = self._get_document_title(
            content
        )

        product = self._get_product(
            document_type,
            document_title,
        )

        return {
            "source": str(
                Path("knowledge_base") / relative_path
            ).replace("\\", "/"),
            "document_type": document_type,
            "product": product,
            "document_title": document_title,
        }

    def _update_tracker_success(
        self,
        tracker: dict[str, Any],
        metadata: dict[str, Any],
        content: str,
    ) -> None:
        """Record successful document loading."""

        source = metadata["source"]

        tracker["documents"][source] = {
            "status": "loaded",
            "source": source,
            "document_type": metadata[
                "document_type"
            ],
            "product": metadata["product"],
            "document_title": metadata[
                "document_title"
            ],
            "loaded_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "character_count": len(content),
            "chunk_count": 0,
            "embedding_count": 0,
            "qdrant_points": 0,
            "embedding_model": None,
            "embedding_dimension": None,
            "qdrant_collection": None,
            "error": None,
        }

    def _update_tracker_failure(
        self,
        tracker: dict[str, Any],
        source: str,
        error: Exception,
    ) -> None:
        """Record a failed document load."""

        tracker["documents"][source] = {
            "status": "load_failed",
            "source": source,
            "document_type": None,
            "product": None,
            "document_title": None,
            "loaded_at": None,
            "character_count": 0,
            "chunk_count": 0,
            "embedding_count": 0,
            "qdrant_points": 0,
            "embedding_model": None,
            "embedding_dimension": None,
            "qdrant_collection": None,
            "error": str(error),
        }

    @staticmethod
    def _update_summary(
        tracker: dict[str, Any],
    ) -> None:
        """Recalculate tracker summary."""

        documents = tracker["documents"]

        tracker["summary"] = {
            "total_documents": len(documents),
            "loaded_documents": sum(
                1
                for document in documents.values()
                if document["status"] == "loaded"
            ),
            "failed_documents": sum(
                1
                for document in documents.values()
                if document["status"]
                == "load_failed"
            ),
        }

    def load(self) -> list[Document]:
        """
        Load all Markdown files from the knowledge base.

        Returns:
            A list of LangChain Document objects.
        """

        if not self.knowledge_base_dir.exists():
            raise FileNotFoundError(
                "Knowledge base directory not found: "
                f"{self.knowledge_base_dir}"
            )

        markdown_files = sorted(
            self.knowledge_base_dir.rglob("*.md")
        )

        logger.info(
            "Found {} knowledge-base Markdown files",
            len(markdown_files),
        )

        tracker = self._read_tracker()

        documents: list[Document] = []

        for file_path in markdown_files:
            relative_path = file_path.relative_to(
                self.knowledge_base_dir
            )

            source = str(
                Path("knowledge_base")
                / relative_path
            ).replace("\\", "/")

            try:
                content = file_path.read_text(
                    encoding="utf-8"
                )

                metadata = (
                    self._build_document_metadata(
                        file_path,
                        content,
                    )
                )

                document = Document(
                    page_content=content,
                    metadata=metadata,
                )

                documents.append(document)

                self._update_tracker_success(
                    tracker,
                    metadata,
                    content,
                )

                logger.info(
                    "Loaded KB document: {}",
                    source,
                )

            except Exception as error:
                self._update_tracker_failure(
                    tracker,
                    source,
                    error,
                )

                logger.exception(
                    "Failed to load KB document: {}",
                    source,
                )

        self._update_summary(tracker)
        self._write_tracker(tracker)

        logger.info(
            "Knowledge base loading complete: "
            "{} documents loaded, {} failed",
            tracker["summary"][
                "loaded_documents"
            ],
            tracker["summary"][
                "failed_documents"
            ],
        )

        return documents