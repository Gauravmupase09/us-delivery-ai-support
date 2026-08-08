from langchain_google_genai import ChatGoogleGenerativeAI

from app.utils.config import settings
from app.utils.logger import logger


def create_gemini_llm() -> ChatGoogleGenerativeAI:
    """Create and return the configured Gemini chat model."""

    logger.info(
        "Initializing Gemini LLM with model: gemini-3.6-flash"
    )

    return ChatGoogleGenerativeAI(
        model="gemini-3.6-flash",
        temperature=0,
        google_api_key=settings.google_api_key,
    )