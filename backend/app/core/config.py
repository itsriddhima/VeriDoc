
"""Application configuration using Pydantic Settings."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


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

    upload_dir: Path = Path(__file__).resolve().parents[2] / "uploads"
    max_upload_size: int = 10 * 1024 * 1024
    allowed_content_types: list[str] = ["application/pdf"]


settings = Settings()
