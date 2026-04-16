from pathlib import Path
from typing import Literal
from functools import lru_cache
from datetime import UTC, datetime
from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.constants import (
    DEFAULT_DATA_DIR,
    DEFAULT_EMBEDDING_BATCH_SIZE,
    DEFAULT_EVALS_DIR,
    DEFAULT_INPUT_COST_PER_1K_TOKENS,
    DEFAULT_LOG_LEVEL,
    DEFAULT_MAX_CONTEXT_CHUNKS,
    DEFAULT_OUTPUT_COST_PER_1K_TOKENS,
    DEFAULT_STORAGE_DIR,
    DEFAULT_TOP_K,
    DEFAULT_TRACE_STORE_FORMAT,
    SUPPORTED_EMBEDDING_PROVIDERS,
    SUPPORTED_LLM_PROVIDERS,
    SUPPORTED_TRACE_STORE_FORMATS
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # App
    APP_NAME: str = "RAG Observability Sandbox"
    APP_ENV: str = "local"
    APP_DEBUG: bool = True

    # Paths
    DATA_DIR: Path = DEFAULT_DATA_DIR
    EVALS_DIR: Path = DEFAULT_EVALS_DIR
    STORAGE_DIR: Path = DEFAULT_STORAGE_DIR
    FAISS_INDEX_DIR: Path = Path("./storage/faiss")
    TRACE_DIR: Path = Path("./storage/traces")
    LOG_DIR: Path = Path("./storage/logs")
    METRICS_DIR: Path = Path("./storage/metrics")
    CACHE_DIR: Path = Path("./storage/cache")

    # Corpus / ingestion defaults
    DEFAULT_TOP_K: int = DEFAULT_TOP_K
    DEFAULT_MAX_CONTEXT_CHUNKS: int = DEFAULT_MAX_CONTEXT_CHUNKS
    EMBEDDING_BATCH_SIZE: int = DEFAULT_EMBEDDING_BATCH_SIZE

    # Providers
    LLM_PROVIDER: Literal["azure_openai", "gemini", "openai"] = "azure_openai"
    EMBEDDING_PROVIDER: Literal["openai"] = "openai"
    OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"

    # Azure OpenAI
    AZURE_OPENAI_API_KEY: str = ""
    AZURE_OPENAI_ENDPOINT: str = ""
    AZURE_OPENAI_API_VERSION: str = "2024-10-21"
    AZURE_OPENAI_CHAT_DEPLOYMENT: str = ""
    AZURE_OPENAI_EMBEDDING_DEPLOYMENT: str = ""

    # OpenAI direct
    OPENAI_API_KEY: str = ""
    OPENAI_CHAT_MODEL: str = "gpt-4.1-mini"

    # Gemini
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-2.0-flash-lite"

    # Generation
    LLM_TEMPERATURE: float = 0.2
    LLM_MAX_TOKENS: int = 400
    LLM_TIMEOUT_SECONDS: int = 30

    # Retrieval
    RETRIEVAL_SCORE_THRESHOLD: float = 0.0
    ENABLE_RERANKING: bool = False

    # Observability
    LOG_LEVEL: str = DEFAULT_LOG_LEVEL
    TRACE_STORE_FORMAT: str = DEFAULT_TRACE_STORE_FORMAT
    ENABLE_TRACING: bool = True
    ENABLE_STRUCTURED_LOGGING: bool = True
    ENABLE_TOKEN_TRACKING: bool = True
    ENABLE_COST_ESTIMATION: bool = True

    # Costing
    INPUT_COST_PER_1K_TOKENS: float = DEFAULT_INPUT_COST_PER_1K_TOKENS
    OUTPUT_COST_PER_1K_TOKENS: float = DEFAULT_OUTPUT_COST_PER_1K_TOKENS

    # Evaluation
    EVAL_ANSWER_JUDGE_ENABLED: bool = False
    EVAL_DEFAULT_OUTPUT_DIR: Path = Path("./evals/eval_runs")

    @field_validator(
        "DATA_DIR",
        "EVALS_DIR",
        "STORAGE_DIR",
        "FAISS_INDEX_DIR",
        "TRACE_DIR",
        "LOG_DIR",
        "METRICS_DIR",
        "CACHE_DIR",
        "EVAL_DEFAULT_OUTPUT_DIR",
        mode="before",
    )
    @classmethod
    def _coerce_path(cls, value: str | Path) -> Path:
        return Path(value)

    @field_validator("LOG_LEVEL")
    @classmethod
    def _validate_log_level(cls, value: str) -> str:
        allowed = {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"}
        normalized = value.upper()
        if normalized not in allowed:
            raise ValueError(f"LOG_LEVEL must be one of: {sorted(allowed)}")
        return normalized

    @field_validator("TRACE_STORE_FORMAT")
    @classmethod
    def _validate_trace_store_format(cls, value: str) -> str:
        if value not in SUPPORTED_TRACE_STORE_FORMATS:
            raise ValueError(
                f"TRACE_STORE_FORMAT must be one of: {sorted(SUPPORTED_TRACE_STORE_FORMATS)}"
            )
        return value

    @field_validator("LLM_PROVIDER")
    @classmethod
    def _validate_llm_provider(cls, value: str) -> str:
        if value not in SUPPORTED_LLM_PROVIDERS:
            raise ValueError(
                f"LLM_PROVIDER must be one of: {sorted(SUPPORTED_LLM_PROVIDERS)}"
            )
        return value

    @field_validator("EMBEDDING_PROVIDER")
    @classmethod
    def _validate_embedding_provider(cls, value: str) -> str:
        if value not in SUPPORTED_EMBEDDING_PROVIDERS:
            raise ValueError(
                f"EMBEDDING_PROVIDER must be one of: {sorted(SUPPORTED_EMBEDDING_PROVIDERS)}"
            )
        return value

    @model_validator(mode="after")
    def _validate_provider_credentials(self) -> "Settings":
        if self.LLM_PROVIDER == "azure_openai":
            required = {
                "AZURE_OPENAI_API_KEY": self.AZURE_OPENAI_API_KEY,
                "AZURE_OPENAI_ENDPOINT": self.AZURE_OPENAI_ENDPOINT,
                "AZURE_OPENAI_CHAT_DEPLOYMENT": self.AZURE_OPENAI_CHAT_DEPLOYMENT,
            }
            missing = [key for key, value in required.items() if not value]
            if missing and self.APP_ENV != "local":
                raise ValueError(
                    f"Missing Azure OpenAI configuration for provider azure_openai: {missing}"
                )

        if self.LLM_PROVIDER == "gemini":
            if not self.GEMINI_API_KEY and self.APP_ENV != "local":
                raise ValueError(
                    "Missing GEMINI_API_KEY for provider gemini"
                )

        if self.EMBEDDING_PROVIDER == "openai":
            has_openai_key = bool(self.OPENAI_API_KEY)
            has_azure_embedding = bool(
                self.AZURE_OPENAI_API_KEY
                and self.AZURE_OPENAI_ENDPOINT
                and self.AZURE_OPENAI_EMBEDDING_DEPLOYMENT
            )
            if not has_openai_key and not has_azure_embedding and self.APP_ENV != "local":
                raise ValueError(
                    "Embedding configuration missing. Provide OPENAI_API_KEY or Azure embedding deployment settings."
                )

        return self

    def ensure_directories(self) -> None:
        paths = [
            self.DATA_DIR,
            self.EVALS_DIR,
            self.STORAGE_DIR,
            self.FAISS_INDEX_DIR,
            self.TRACE_DIR,
            self.LOG_DIR,
            self.METRICS_DIR,
            self.CACHE_DIR,
            self.EVAL_DEFAULT_OUTPUT_DIR,
        ]
        for path in paths:
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings


def utc_now() -> datetime:
    return datetime.now(UTC)