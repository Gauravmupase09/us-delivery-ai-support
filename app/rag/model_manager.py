from __future__ import annotations

from typing import ClassVar

from loguru import logger
from sentence_transformers import SentenceTransformer


class EmbeddingModelManager:
    """
    Manages and caches SentenceTransformer embedding models.

    Models are cached in memory by model name so that the same
    model instance is reused within the application process.
    """

    _models: ClassVar[dict[str, SentenceTransformer]] = {}

    @classmethod
    def get_model(
        cls,
        model_name: str,
    ) -> SentenceTransformer:
        """
        Return a cached embedding model.

        The model is loaded only once per model name during
        the lifetime of the Python process.
        """

        if not model_name:
            raise ValueError(
                "Embedding model name cannot be empty."
            )

        if model_name in cls._models:
            logger.info(
                "Reusing cached embedding model: {}",
                model_name,
            )

            return cls._models[model_name]

        logger.info(
            "Loading embedding model: {}",
            model_name,
        )

        model = SentenceTransformer(model_name)

        cls._models[model_name] = model

        logger.success(
            "Embedding model cached successfully: {}",
            model_name,
        )

        return model

    @classmethod
    def is_cached(
        cls,
        model_name: str,
    ) -> bool:
        """Return True if the model is already cached."""

        return model_name in cls._models

    @classmethod
    def clear_cache(cls) -> None:
        """
        Clear all cached models.

        Useful primarily for testing.
        """

        cls._models.clear()

        logger.info(
            "Embedding model cache cleared."
        )