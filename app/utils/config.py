from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    # Application
    app_name: str = "US Delivery AI Support"
    environment: str = "development"

    # LLM
    llm_provider: str = "gemini"
    google_api_key: str

    # Embeddings
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # Qdrant
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection_name: str = "support_knowledge_base"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )


settings = Settings()