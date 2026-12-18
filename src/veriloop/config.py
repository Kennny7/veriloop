"""Centralized configuration for VeriLoop using Pydantic Settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed environment configuration for all VeriLoop subsystems."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Core runtime
    veriloop_env: str = "development"
    veriloop_backend_mode: str = "production"  # "production" | "local"
    veriloop_host: str = "0.0.0.0"
    veriloop_port: int = 18000
    veriloop_cors_origins: str = (
        "http://localhost:14200,http://127.0.0.1:14200,http://localhost:4200"
    )

    # LLM gateway (OpenAI-compatible: vLLM, llama.cpp, Ollama /v1, OpenAI)
    llm_provider: str = "openai"
    llm_base_url: str = "http://127.0.0.1:11434/v1"
    llm_model: str = "qwen2.5:7b"
    llm_api_key: str = ""
    llm_timeout: float = 120.0
    # Token mode: "auto" (adapts to probed context window), "unlimited" (no output cap), "fixed" (uses llm_max_tokens)
    llm_token_mode: str = "auto"
    llm_max_tokens: int = 0  # 0 means auto/unlimited unless llm_token_mode == "fixed"
    llm_context_window: int = 0  # 0 means auto-probe endpoint /v1/models or Ollama /api/show
    llm_temperature: float = 0.1
    llm_reasoning_effort: str = "none"
    llm_fallback_base_url: str = ""
    llm_fallback_model: str = ""
    # Optional ordered failover chain: comma-separated "base_url|model" entries
    llm_fallback_endpoints: str = ""
    # Adaptive document chunking (0 means auto-tuned from active model context window)
    chunk_size: int = 0
    chunk_overlap: int = 0

    # Embeddings
    embedding_provider: str = "ollama"  # ollama | openai | sentence-transformers | hash
    embedding_base_url: str = "http://127.0.0.1:11434"
    embedding_model: str = "nomic-embed-text:latest"
    embedding_dim: int = 768
    embedding_api_key: str = ""

    # Reranker & NLI auditor
    ml_models_enabled: bool = False
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    nli_model: str = "cross-encoder/nli-deberta-v3-small"
    entailment_threshold: float = 0.65
    contradiction_threshold: float = 0.50
    max_thinking_retries: int = 2

    # Adaptive retrieval parameters
    short_query_token_limit: int = 4
    base_vector_threshold: float = 0.45
    short_query_vector_threshold: float = 0.25
    base_top_k: int = 6
    short_query_top_k: int = 14
    rerank_top_k: int = 5
    rrf_dense_weight: float = 0.6
    rrf_bm25_weight: float = 0.4

    # YugabyteDB / PostgreSQL / SQLite
    database_url: str = "postgresql+psycopg://yugabyte:yugabyte@127.0.0.1:15435/veriloop"
    sqlite_fallback_path: str = "./data/veriloop_local.db"

    # Milvus vector store
    milvus_mode: str = "auto_in_prod"  # "off" | "auto" | "auto_in_prod"
    milvus_host: str = "127.0.0.1"
    milvus_port: int = 19530
    milvus_collection: str = "veriloop_knowledge"

    # Companion Microservices (Optional; VeriLoop works 100% standalone when disabled or offline)
    schemapulse_base_url: str = "http://127.0.0.1:28000"
    schemapulse_enabled: bool = False
    evalgrid_base_url: str = "http://127.0.0.1:38000"
    evalgrid_emit_telemetry: bool = False

    # MinIO object store
    minio_endpoint: str = "127.0.0.1:19000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadmin123"
    minio_bucket: str = "veriloop-raw-data"
    minio_secure: bool = False
    local_object_dir: str = "./data/local_objects"

    # Redis cache
    redis_url: str = "redis://127.0.0.1:16379/0"

    # Auth & security
    jwt_secret_key: str = Field(
        default="change-this-secret-key-before-production-deployment-32chars"
    )
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 480
    admin_email: str = "admin@veriloop.local"
    admin_password: str = "VeriLoopAdmin!2026"
    viewer_email: str = "demo@veriloop.local"
    viewer_password: str = "VeriLoopDemo!2026"

    # Logging & ELK
    log_level: str = "INFO"
    log_format: str = "json"
    log_file_path: str = "./logs/veriloop.jsonl"
    logstash_http_url: str = ""

    # Langfuse observability
    langfuse_enabled: bool = False
    langfuse_host: str = "http://127.0.0.1:13000"
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""

    # Seed dataset
    seed_data_dir: str = "./data/seed"
    nobel_start_year: int = 2000
    nobel_end_year: int = 2025

    @property
    def cors_origin_list(self) -> list[str]:
        return [item.strip() for item in self.veriloop_cors_origins.split(",") if item.strip()]

    @property
    def is_local_mode(self) -> bool:
        return self.veriloop_backend_mode.lower() == "local"

    @property
    def llm_fallback_chain(self) -> list[tuple[str, str]]:
        """Ordered, deduplicated fallback (base_url, model) pairs after the primary endpoint."""
        seen: set[tuple[str, str]] = {(self.llm_base_url.rstrip("/"), self.llm_model.strip())}
        chain: list[tuple[str, str]] = []
        for raw in self.llm_fallback_endpoints.split(","):
            entry = raw.strip()
            if not entry:
                continue
            if "|" in entry:
                url_part, model_part = entry.split("|", 1)
            else:
                url_part, model_part = entry, ""
            url = url_part.strip().rstrip("/")
            model = model_part.strip()
            if not url or (url, model) in seen:
                continue
            seen.add((url, model))
            chain.append((url, model))
        fb_url = self.llm_fallback_base_url.strip().rstrip("/")
        fb_model = self.llm_fallback_model.strip()
        if fb_url and (fb_url, fb_model) not in seen:
            chain.append((fb_url, fb_model))
        return chain

    @property
    def should_init_milvus(self) -> bool:
        mode = self.milvus_mode.strip().lower()
        if mode == "off":
            return False
        if mode in ("auto", "on", "true", "required"):
            return True
        return not self.is_local_mode

    def ensure_local_dirs(self) -> None:
        Path(self.log_file_path).parent.mkdir(parents=True, exist_ok=True)
        Path(self.local_object_dir).mkdir(parents=True, exist_ok=True)
        Path(self.sqlite_fallback_path).parent.mkdir(parents=True, exist_ok=True)
        Path(self.seed_data_dir).mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    return Settings()


def reset_settings_cache() -> None:
    """Clear settings cache (useful in tests)."""
    get_settings.cache_clear()
