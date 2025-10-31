from pydantic_settings import BaseSettings
from typing import Optional

class Settings(BaseSettings):
    # Model Configurations
    EMBEDDING_MODEL: str = "BAAI/bge-large-en-v1.5"
    FAISS_ALLOW_DESERIALIZATION: bool = True  # Set to False in production if loading external indices
    LLM_MODEL: str = "gpt-4"
    OPENAI_API_KEY: Optional[str] = None

    # Vector Stores
    FAISS_INDEX_PATH: str = "./data/faiss_index"
    PINECONE_API_KEY: Optional[str] = None
    
    # Cache
    REDIS_URL: Optional[str] = None     #"redis://localhost:6379"
    
    class Config:
        env_file = ".env"

settings = Settings()