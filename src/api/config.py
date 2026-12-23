"""Typed API settings loaded from environment variables (12-factor style).

Every setting can be overridden with an ``RAG_``-prefixed environment variable
(for example ``RAG_PORT=9000``) or a ``.env`` file at the repository root.
``QDRANT_URL`` is also honoured without a prefix to stay compatible with the CLI.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from index_chunks import INDEX
from paths import REPO_ROOT


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=REPO_ROOT / ".env",
                                      env_file_encoding="utf-8", extra="ignore")

    # Network binding: loopback only by default, since the API has no authentication yet.
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    cors_origins: list[str] = [
        "http://localhost:5173", "http://127.0.0.1:5173"]

    # Vector store: local on-disk Qdrant unless a server URL is configured.
    index_dir: Path = INDEX
    qdrant_url: str | None = Field(
        default=None, validation_alias=AliasChoices("RAG_QDRANT_URL", "QDRANT_URL"))

    # Live data ingestion & source preview settings.
    materials_dir: Path = REPO_ROOT / "materials"
    uploads_dir: Path = REPO_ROOT / "materials" / "uploads"
    assets_dir: Path = REPO_ROOT / "processed" / "assets"
    max_upload_mb: int = Field(default=50, ge=1, le=200)

    # Observability, audit log, and verified-answer cache paths (overridable in tests).
    experiments_dir: Path = REPO_ROOT / "experiments"
    traces_dir: Path = REPO_ROOT / "experiments" / "traces"
    guardrails_log_file: Path = REPO_ROOT / \
        "experiments" / "logs" / "guardrails.jsonl"
    answer_cache_file: Path = REPO_ROOT / \
        "experiments" / "cache" / "verified_answers.json"

    # Local LLM runtime used for generation and verification.
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_timeout_seconds: float = Field(default=2.0, gt=0)
    default_model: str = "qwen2.5:7b"
    verifier_model: str = "qwen2.5:7b"

    # Optional MCP Web Search server (Streamable HTTP URL; defaults to local stdio `npx open-websearch`).
    web_search_mcp_url: str | None = None
    web_search_timeout_seconds: float = Field(default=25.0, gt=0)

    # Local neural cross-encoder reranker (Stage 2 retrieval over top candidates).
    enable_reranker: bool = True
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    # Load the embedding model and Qdrant at startup (disable only for tests/tooling).
    warmup_on_startup: bool = True


@lru_cache
def get_settings() -> Settings:
    """Cached settings instance shared by the application."""
    return Settings()
