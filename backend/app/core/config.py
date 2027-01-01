
"""Application configuration using Pydantic Settings."""

from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


_BACKEND_DIR = Path(__file__).resolve().parents[2]
_DEFAULT_DB_PATH = _BACKEND_DIR / "data" / "veridoc.db"
_DEFAULT_QDRANT_PATH = _BACKEND_DIR / "data" / "qdrant"
_HEX_CHARS = frozenset("0123456789abcdef")
_ALLOWED_NLI_COMPANION_FILES = frozenset(
    {"config.json", "tokenizer.json", "tokenizer_config.json"}
)


def _validate_nli_companion_filename(name: object) -> str:
    if not isinstance(name, str) or not name.strip() or name != name.strip():
        raise ValueError(
            "nli_expected_file_sha256 keys must be non-empty relative filenames."
        )
    if "\\" in name or ":" in name:
        raise ValueError(
            f"nli_expected_file_sha256 key {name!r} contains disallowed path characters."
        )
    posix_path = PurePosixPath(name)
    if posix_path.is_absolute() or ".." in posix_path.parts:
        raise ValueError(
            f"nli_expected_file_sha256 key {name!r} must be a safe relative filename."
        )
    if name not in _ALLOWED_NLI_COMPANION_FILES:
        raise ValueError(
            f"Unexpected nli_expected_file_sha256 key {name!r}; "
            f"allowed keys are {sorted(_ALLOWED_NLI_COMPANION_FILES)}."
        )
    return name


def _validate_public_http_url(value: object, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be an HTTP(S) URL string.")
    cleaned = value.strip()
    if not cleaned or any(ch.isspace() for ch in cleaned):
        raise ValueError(f"{field_name} must be a non-empty HTTP(S) URL without whitespace.")
    parsed = urlsplit(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"{field_name} must use http:// or https:// with a valid host.")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f"{field_name} must not contain embedded credentials.")
    return cleaned


def _validate_sha256_setting(value: str) -> str:
    if not isinstance(value, str) or value != value.strip():
        raise ValueError("SHA-256 value must be a 64-character hex string.")
    normalized = value.lower()
    if len(normalized) != 64 or any(ch not in _HEX_CHARS for ch in normalized):
        raise ValueError("SHA-256 value must be a 64-character hex string.")
    return normalized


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

    license_spdx: str = "AGPL-3.0-only"
    license_url: str = "https://github.com/itsriddhima/VeriDoc/blob/main/LICENSE"
    source_code_url: str = "https://github.com/itsriddhima/VeriDoc"
    deployed_revision: str | None = None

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
    hybrid_search_enabled: bool = True
    hybrid_rrf_k: int = 60
    hybrid_candidate_limit: int = 10

    web_fetch_connect_timeout_seconds: float = 10.0
    web_fetch_read_timeout_seconds: float = 15.0
    web_fetch_max_response_bytes: int = 5 * 1024 * 1024
    web_fetch_max_redirects: int = 5

    nli_model_id: str = "cross-encoder/nli-MiniLM2-L6-H768"
    nli_model_revision: str = "b95119ce93d3e065de6214e38cd4a97b0f2f2c6d"
    nli_onnx_filename: str = "onnx/model.onnx"
    nli_onnx_sha256: str = (
        "807d33fffefd95ad60e2a91f54eed50a92aa53c077945a6842bb587a49a3fdf3"
    )
    nli_expected_file_sha256: dict[str, str] = Field(
        default_factory=lambda: {
            "config.json": (
                "8b0e41caff7567c0f53e6983f35591c3dec59507c9173ab125c5823394fb57f3"
            ),
            "tokenizer.json": (
                "82139106e603ee4e1d5bc99d056ccbed5a92bc24848b1b5a7137c26e00d0dbf6"
            ),
            "tokenizer_config.json": (
                "e06f5c3c435fc0255b08b5574cd574eec685390f60c85b27f83d785eb8ecaaa1"
            ),
        }
    )
    nli_expected_labels: dict[int, str] = Field(
        default_factory=lambda: {
            0: "contradiction",
            1: "entailment",
            2: "neutral",
        }
    )
    nli_max_length: int = Field(default=512, gt=0)
    nli_batch_size: int = Field(default=8, gt=0)
    nli_num_threads: int = Field(default=4, gt=0)
    nli_max_pairs: int = Field(default=50, gt=0)
    enable_overlap_conflict_resolution: bool = False

    @field_validator("license_url", "source_code_url", mode="before")
    @classmethod
    def _validate_legal_urls(cls, value: object, info) -> str:
        return _validate_public_http_url(value, info.field_name or "url")

    @field_validator("deployed_revision", mode="before")
    @classmethod
    def _normalize_deployed_revision(cls, value: object) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("deployed_revision must be a string or null.")
        cleaned = value.strip()
        if not cleaned:
            return None
        normalized = cleaned.lower()
        if len(normalized) != 40 or any(ch not in _HEX_CHARS for ch in normalized):
            raise ValueError(
                "deployed_revision must be a full 40-character hexadecimal Git commit SHA."
            )
        return normalized

    @model_validator(mode="after")
    def _validate_source_url_matches_revision(self) -> "Settings":
        if self.deployed_revision is None:
            return self
        path_segments = {
            segment.lower()
            for segment in urlsplit(self.source_code_url).path.split("/")
            if segment
        }
        if self.deployed_revision not in path_segments:
            raise ValueError(
                "source_code_url must include the exact deployed_revision "
                "40-character commit SHA as a URL path segment."
            )
        return self

    @field_validator(
        "nli_max_length",
        "nli_batch_size",
        "nli_num_threads",
        "nli_max_pairs",
        mode="before",
    )
    @classmethod
    def _reject_boolean_nli_ints(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("NLI integer settings cannot be booleans.")
        return value

    @field_validator("nli_onnx_sha256", mode="before")
    @classmethod
    def _validate_nli_onnx_sha256(cls, value: object) -> str:
        return _validate_sha256_setting(value)  # type: ignore[arg-type]

    @field_validator("nli_expected_file_sha256", mode="after")
    @classmethod
    def _validate_nli_expected_file_sha256(
        cls, value: dict[str, str]
    ) -> dict[str, str]:
        return {
            _validate_nli_companion_filename(name): _validate_sha256_setting(digest)
            for name, digest in value.items()
        }


settings = Settings()
