from langchain_core.language_models.chat_models import BaseChatModel

from app.llm.provider import create_gemini_llm
from app.utils.config import settings


def get_llm() -> BaseChatModel:
    """Return the configured LLM provider."""

    if settings.llm_provider == "gemini":
        return create_gemini_llm()

    raise ValueError(
        f"Unsupported LLM provider: {settings.llm_provider}"
    )