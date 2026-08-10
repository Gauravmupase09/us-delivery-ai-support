from __future__ import annotations

import json
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

from loguru import logger
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.utils.config import settings


class KnowledgeBaseVectorStore:
    """
    Manages the local Qdrant vector store for the knowledge base.

    Responsibilities:
    - Ensure the Qdrant Docker image exists.
    - Ensure the Qdrant container is running.
    - Connect to Qdrant.
    - Create the KB collection if it does not exist.
    - Validate collection configuration.
    - Upsert embedded KB chunks.
    - Update ingestion tracking metadata.
    """

    CONTAINER_NAME = "us-delivery-ai-qdrant"
    IMAGE_NAME = "qdrant/qdrant"
    STORAGE_VOLUME = "us-delivery-ai-qdrant-storage"

    VECTOR_DIMENSION = 384

    def __init__(
        self,
        host: str | None = None,
        port: int | None = None,
        collection_name: str | None = None,
        tracking_dir: str | Path = "tracking",
    ) -> None:

        self.host = host or settings.qdrant_host
        self.port = port or settings.qdrant_port
        self.collection_name = (
            collection_name
            or settings.qdrant_collection_name
        )

        self.tracking_dir = Path(tracking_dir)
        self.tracker_path = (
            self.tracking_dir / "ingestion_tracker.json"
        )

        self.client: QdrantClient | None = None

    # ----------------------------------------------------------
    # Docker helpers
    # ----------------------------------------------------------

    @staticmethod
    def _run_docker(
        *args: str,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        """
        Execute a Docker CLI command.
        """

        return subprocess.run(
            ["docker", *args],
            capture_output=True,
            text=True,
            check=check,
        )

    def _verify_docker(self) -> None:
        """Verify that Docker is installed and running."""

        try:
            result = self._run_docker(
                "info",
                check=False,
            )

        except FileNotFoundError as error:
            raise RuntimeError(
                "Docker CLI was not found. "
                "Please install Docker Desktop."
            ) from error

        if result.returncode != 0:
            raise RuntimeError(
                "Docker is not running. "
                "Please start Docker Desktop."
            )

        logger.info("Docker is available and running.")

    def _ensure_qdrant_image(self) -> None:
        """
        Pull qdrant/qdrant if the image does not exist locally.
        """

        result = self._run_docker(
            "image",
            "inspect",
            self.IMAGE_NAME,
            check=False,
        )

        if result.returncode == 0:
            logger.info(
                "Qdrant Docker image already exists: {}",
                self.IMAGE_NAME,
            )
            return

        logger.info(
            "Qdrant image not found. Pulling: {}",
            self.IMAGE_NAME,
        )

        self._run_docker(
            "pull",
            self.IMAGE_NAME,
        )

        logger.success(
            "Qdrant Docker image downloaded."
        )

    def _container_exists(self) -> bool:
        """Return whether our Qdrant container exists."""

        result = self._run_docker(
            "container",
            "inspect",
            self.CONTAINER_NAME,
            check=False,
        )

        return result.returncode == 0

    def _container_running(self) -> bool:
        """Return whether our Qdrant container is running."""

        result = self._run_docker(
            "inspect",
            "-f",
            "{{.State.Running}}",
            self.CONTAINER_NAME,
            check=False,
        )

        return (
            result.returncode == 0
            and result.stdout.strip().lower() == "true"
        )

    def _create_qdrant_container(self) -> None:
        """Create and start the Qdrant container."""

        logger.info(
            "Creating Qdrant container: {}",
            self.CONTAINER_NAME,
        )

        self._run_docker(
            "run",
            "-d",
            "--name",
            self.CONTAINER_NAME,
            "-p",
            f"{self.port}:6333",
            "-v",
            f"{self.STORAGE_VOLUME}:/qdrant/storage",
            self.IMAGE_NAME,
        )

        logger.success(
            "Qdrant container created: {}",
            self.CONTAINER_NAME,
        )

    def _ensure_qdrant_container(self) -> None:
        """Ensure the Qdrant container exists and is running."""

        if not self._container_exists():
            self._create_qdrant_container()
            return

        if not self._container_running():
            logger.info(
                "Qdrant container exists but is stopped. "
                "Starting it..."
            )

            self._run_docker(
                "start",
                self.CONTAINER_NAME,
            )

            logger.success(
                "Qdrant container started."
            )
        else:
            logger.info(
                "Qdrant container already running."
            )

    # ----------------------------------------------------------
    # Qdrant connection
    # ----------------------------------------------------------

    def _connect(self) -> None:
        """Connect to the local Qdrant instance."""

        url = f"http://{self.host}:{self.port}"

        logger.info(
            "Connecting to Qdrant: {}",
            url,
        )

        self.client = QdrantClient(
            url=url,
        )

    def _wait_for_qdrant(
        self,
        timeout_seconds: int = 30,
    ) -> None:
        """
        Wait until Qdrant becomes available.
        """

        if self.client is None:
            raise RuntimeError(
                "Qdrant client has not been initialized."
            )

        logger.info(
            "Waiting for Qdrant to become ready..."
        )

        start_time = time.time()

        while time.time() - start_time < timeout_seconds:
            try:
                self.client.get_collections()

                logger.success(
                    "Qdrant is ready."
                )
                return

            except Exception:
                time.sleep(1)

        raise RuntimeError(
            "Qdrant did not become ready within "
            f"{timeout_seconds} seconds."
        )

    # ----------------------------------------------------------
    # Collection management
    # ----------------------------------------------------------

    def _ensure_collection(self) -> None:
        """
        Create the KB collection if it does not exist.

        Collection configuration:
        - vector dimension: 384
        - distance: cosine
        """

        if self.client is None:
            raise RuntimeError(
                "Qdrant client has not been initialized."
            )

        if self.client.collection_exists(
            self.collection_name
        ):
            logger.info(
                "Qdrant collection already exists: {}",
                self.collection_name,
            )
            return

        logger.info(
            "Creating Qdrant collection: {}",
            self.collection_name,
        )

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(
                size=self.VECTOR_DIMENSION,
                distance=Distance.COSINE,
            ),
        )

        logger.success(
            "Qdrant collection created: {} | "
            "dimension={} | distance=cosine",
            self.collection_name,
            self.VECTOR_DIMENSION,
        )

    # ----------------------------------------------------------
    # Point ID
    # ----------------------------------------------------------

    @staticmethod
    def _get_qdrant_point_id(
        chunk_id: str,
    ) -> str:
        """
        Convert the application chunk ID into a deterministic
        UUID suitable for Qdrant.

        The original chunk_id is preserved in the payload.
        """

        return str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                chunk_id,
            )
        )

    # ----------------------------------------------------------
    # Payload
    # ----------------------------------------------------------

    @staticmethod
    def _build_payload(
        chunk: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Build the payload stored alongside each vector.
        """

        return {
            "chunk_id": chunk["chunk_id"],
            "chunk_index": chunk["chunk_index"],
            "text": chunk["text"],
            "metadata": chunk["metadata"],
        }

    # ----------------------------------------------------------
    # Tracker
    # ----------------------------------------------------------

    def _read_tracker(self) -> dict[str, Any]:
        """Read ingestion tracker."""

        if not self.tracker_path.exists():
            return {
                "documents": {},
                "summary": {
                    "total_documents": 0,
                    "loaded_documents": 0,
                    "failed_documents": 0,
                },
            }

        try:
            with self.tracker_path.open(
                "r",
                encoding="utf-8",
            ) as file:
                return json.load(file)

        except json.JSONDecodeError:
            logger.warning(
                "Invalid ingestion tracker. "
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
        """Write ingestion tracker."""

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
        chunks: list[dict[str, Any]],
    ) -> None:
        """
        Update ingestion_tracker.json with Qdrant information.
        """

        tracker = self._read_tracker()

        document_counts: dict[str, int] = {}

        for chunk in chunks:
            source = chunk["metadata"]["source"]

            document_counts[source] = (
                document_counts.get(source, 0) + 1
            )

        for source, count in document_counts.items():

            if source not in tracker["documents"]:
                logger.warning(
                    "Source not found in ingestion tracker: {}",
                    source,
                )
                continue

            document = tracker["documents"][source]

            document["status"] = "vector_stored"
            document["embedding_count"] = count
            document["qdrant_points"] = count
            document["embedding_model"] = (
                "BAAI/bge-small-en-v1.5"
            )
            document["embedding_dimension"] = (
                self.VECTOR_DIMENSION
            )
            document["qdrant_collection"] = (
                self.collection_name
            )

            logger.info(
                "Updated vector tracker: {} | "
                "points={} | collection={}",
                source,
                count,
                self.collection_name,
            )

        self._write_tracker(tracker)

    # ----------------------------------------------------------
    # Public initialization
    # ----------------------------------------------------------

    def initialize(self) -> None:
        """
        Prepare Docker, Qdrant container, client,
        and collection.
        """

        logger.info(
            "Initializing KB vector store..."
        )

        self._verify_docker()
        self._ensure_qdrant_image()
        self._ensure_qdrant_container()
        self._connect()
        self._wait_for_qdrant()
        self._ensure_collection()

        logger.success(
            "KB vector store initialization complete."
        )

    # ----------------------------------------------------------
    # Public upsert
    # ----------------------------------------------------------

    def upsert(
        self,
        embedded_chunks: list[dict[str, Any]],
    ) -> int:
        """
        Upsert embedded chunks into Qdrant.

        Returns:
            Number of points upserted.
        """

        if not embedded_chunks:
            logger.warning(
                "No embedded chunks provided for Qdrant."
            )
            return 0

        if self.client is None:
            self.initialize()

        if self.client is None:
            raise RuntimeError(
                "Qdrant client initialization failed."
            )

        logger.info(
            "Starting Qdrant upsert for {} chunks",
            len(embedded_chunks),
        )

        points: list[PointStruct] = []

        for chunk in embedded_chunks:

            embedding = chunk.get("embedding")

            if not embedding:
                raise ValueError(
                    f"Missing embedding for chunk "
                    f"{chunk['chunk_id']}"
                )

            if len(embedding) != self.VECTOR_DIMENSION:
                raise ValueError(
                    f"Invalid embedding dimension for "
                    f"chunk {chunk['chunk_id']}: "
                    f"expected {self.VECTOR_DIMENSION}, "
                    f"got {len(embedding)}"
                )

            point_id = self._get_qdrant_point_id(
                chunk["chunk_id"]
            )

            payload = self._build_payload(
                chunk
            )

            points.append(
                PointStruct(
                    id=point_id,
                    vector=embedding,
                    payload=payload,
                )
            )

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )

        self._update_tracker(
            embedded_chunks
        )

        logger.success(
            "Qdrant upsert complete: {} points stored",
            len(points),
        )

        return len(points)

    # ----------------------------------------------------------
    # Public count
    # ----------------------------------------------------------

    def count(self) -> int:
        """Return the number of points in the collection."""

        if self.client is None:
            self.initialize()

        if self.client is None:
            raise RuntimeError(
                "Qdrant client initialization failed."
            )

        result = self.client.count(
            collection_name=self.collection_name,
            exact=True,
        )

        return result.count