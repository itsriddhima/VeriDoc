
"""Application configuration using Pydantic Settings."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


_BACKEND_DIR = Path(__file__).resolve().parents[2]
_DEFAULT_DB_PATH = _BACKEND_DIR / "data" / "veridoc.db"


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


settings = Settings()
