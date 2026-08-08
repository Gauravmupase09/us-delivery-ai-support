from app.utils.config import settings


print("Application:", settings.app_name)
print("Environment:", settings.environment)
print("LLM provider:", settings.llm_provider)
print("Embedding model:", settings.embedding_model)
print("Qdrant host:", settings.qdrant_host)
print("Qdrant port:", settings.qdrant_port)
print("Qdrant collection:", settings.qdrant_collection_name)

assert settings.llm_provider == "gemini"
assert settings.embedding_model == "BAAI/bge-small-en-v1.5"
assert settings.qdrant_host == "localhost"
assert settings.qdrant_port == 6333