
"""Application configuration using Pydantic Settings."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


_BACKEND_DIR = Path(__file__).resolve().parents[2]
_DEFAULT_DB_PATH = _BACKEND_DIR / "data" / "veridoc.db"
_DEFAULT_QDRANT_PATH = _BACKEND_DIR / "data" / "qdrant"


class Settings(BaseSettings):
    """Configuration for the VeriDoc backend."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="VERIDOC_",
        extra="ignore",
    )

    app_title: str = "VeriDoc Backend"
    app_description: str = "API for PDF ingestion and document management"
    app_version: str = "0.1.0"

    upload_dir: Path = _BACKEND_DIR / "uploads"
    max_upload_size: int = 10 * 1024 * 1024
    allowed_content_types: list[str] = ["application/pdf"]

    database_url: str = f"sqlite:///{_DEFAULT_DB_PATH.as_posix()}"

    ollama_base_url: str = "http://localhost:11434"
    ollama_embedding_model: str = "nomic-embed-text"
    ollama_timeout_seconds: float = 30.0
    embedding_dimensions: int = 768
    embedding_batch_size: int = 32

    qdrant_path: Path = _DEFAULT_QDRANT_PATH
    qdrant_collection_name: str = "veridoc_chunks"

    chunk_size: int = 800
    chunk_overlap: int = 120
    retrieval_top_k: int = 5

    web_fetch_connect_timeout_seconds: float = 10.0
    web_fetch_read_timeout_seconds: float = 15.0
    web_fetch_max_response_bytes: int = 5 * 1024 * 1024
    web_fetch_max_redirects: int = 5


settings = Settings()
