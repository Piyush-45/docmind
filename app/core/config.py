from pydantic_settings import BaseSettings
from functools import lru_cache

class Settings(BaseSettings):
    # OpenAI
    openai_api_key: str

    # Pinecone
    pinecone_api_key: str
    pinecone_index_name: str = "docmindd"

    # Cohere
    cohere_api_key: str
    # Supabase
    supabase_url: str = ""
    supabase_key: str = ""
    database_url: str = ""


    # LangSmith
    langsmith_api_key: str = ""
    langsmith_tracing: str = "true"
    langsmith_endpoint: str = "https://api.smith.langchain.com"
    langsmith_project: str = "docmind"

    # App
    chunk_size: int = 256
    chunk_overlap: int = 64
    embedding_model: str = "text-embedding-3-large"
    llm_model: str = "gpt-4o"
    top_k_retrieval: int = 20
    top_k_rerank: int = 5

    class Config:
        env_file = ".env"
        extra = "ignore"

@lru_cache()
def get_settings() -> Settings:
    return Settings()
