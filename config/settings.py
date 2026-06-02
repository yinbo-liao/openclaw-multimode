"""Production-grade configuration using Pydantic Settings.

All secrets loaded from environment variables. Supports:
- API key rotation (multiple keys per provider)
- Retry/backoff configuration
- Circuit breaker tuning
- Structured logging with correlation IDs
"""

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field, SecretStr, field_validator, model_validator
from typing import Optional, Literal, List
from functools import lru_cache
from pathlib import Path
import threading


class Settings(BaseSettings):
    """Application settings with comprehensive hardening fields."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # === Application ===
    app_name: str = "OpenClawAI Multimodal Skill"
    debug: bool = Field(default=False, description="Enable debug mode")
    log_level: str = Field(default="INFO")

    # === LLM Provider ===
    llm_provider: Literal["openai", "anthropic", "ollama"] = Field(default="openai")
    openai_api_key: Optional[SecretStr] = None
    openai_api_key_2: Optional[SecretStr] = None
    openai_api_key_3: Optional[SecretStr] = None
    anthropic_api_key: Optional[SecretStr] = None
    anthropic_api_key_2: Optional[SecretStr] = None
    anthropic_api_key_3: Optional[SecretStr] = None
    ollama_base_url: str = Field(default="http://localhost:11434")

    # === Whisper Configuration ===
    whisper_mode: Literal["api", "local"] = Field(default="api")
    whisper_model_size: Literal["tiny", "base", "small", "medium", "large-v3"] = Field(default="base")
    whisper_api_model: str = Field(default="whisper-1")
    whisper_device: Literal["cpu", "cuda"] = Field(default="cpu")

    # === OCR Configuration ===
    ocr_primary_provider: Literal["paddleocr", "gpt4o", "tesseract"] = Field(default="paddleocr")
    ocr_fallback_enabled: bool = Field(default=True)
    paddleocr_lang: str = Field(default="ch")
    paddleocr_use_gpu: bool = Field(default=False)
    paddleocr_enable_mkldnn: bool = Field(default=True)

    # === Storage ===
    database_url: str = Field(default="sqlite+aiosqlite:///./openclaw_memory.db")
    vector_store_path: str = Field(default="./vector_store")
    enable_vector_search: bool = Field(default=False)

    # === Rate Limiting ===
    rate_limit_requests_per_minute: int = Field(default=60)
    rate_limit_burst_size: int = Field(default=10)
    max_file_size_mb: int = Field(default=25)
    allowed_audio_formats: List[str] = Field(
        default=["mp3", "mp4", "mpeg", "mpga", "m4a", "wav", "webm"]
    )
    allowed_image_formats: List[str] = Field(
        default=["png", "jpg", "jpeg", "gif", "webp"]
    )

    # === Retry Configuration ===
    retry_max_attempts: int = Field(default=3, description="Max retry attempts for API calls")
    retry_backoff_base: float = Field(default=2.0, description="Exponential backoff multiplier")

    # === Circuit Breaker ===
    circuit_breaker_threshold: int = Field(default=5, description="Consecutive failures to open circuit")
    circuit_breaker_recovery_seconds: int = Field(default=60, description="Seconds before half-open attempt")

    # === Timeout ===
    request_timeout_seconds: int = Field(default=300, description="Default request timeout in seconds")
    pipeline_timeout_seconds: int = Field(default=600, description="Overall pipeline timeout in seconds")

    # === Health Check ===
    health_check_enabled: bool = Field(default=True)

    # === Observability ===
    correlation_id_header: str = Field(default="X-Correlation-ID")
    enable_tracing: bool = Field(default=False)
    langsmith_api_key: Optional[SecretStr] = None
    langsmith_project: str = Field(default="openclaw-multimodal")

    # === File Upload ===
    upload_base_dir: str = Field(default="./uploads", description="Base directory for uploaded files")

    # === Metadata Limits ===
    max_metadata_size_bytes: int = Field(default=10240, description="Max size for metadata JSON (10KB)")
    max_input_length: int = Field(default=10000, description="Max length for sanitized text input")

    @field_validator("max_file_size_mb")
    @classmethod
    def validate_file_size(cls, v: int) -> int:
        if v > 100:
            raise ValueError("Max file size cannot exceed 100MB")
        if v < 1:
            raise ValueError("Max file size must be at least 1MB")
        return v

    @field_validator("retry_max_attempts")
    @classmethod
    def validate_retry_attempts(cls, v: int) -> int:
        if v < 1:
            raise ValueError("Retry attempts must be at least 1")
        if v > 10:
            raise ValueError("Retry attempts cannot exceed 10")
        return v

    @field_validator("circuit_breaker_threshold")
    @classmethod
    def validate_circuit_threshold(cls, v: int) -> int:
        if v < 2:
            raise ValueError("Circuit breaker threshold must be at least 2")
        return v

    @field_validator("database_url")
    @classmethod
    def validate_database_url(cls, v: str) -> str:
        if not v:
            raise ValueError("Database URL cannot be empty")
        return v

    @field_validator("upload_base_dir")
    @classmethod
    def validate_upload_dir(cls, v: str) -> str:
        path = Path(v)
        if path.is_absolute() and not str(path).startswith(("H:", "C:", "D:", "/")):
            pass  # Relative paths OK, absolute paths also OK but will be validated at runtime
        return v

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    @property
    def all_openai_keys(self) -> List[SecretStr]:
        """All configured OpenAI API keys for rotation."""
        keys = []
        for attr in ("openai_api_key", "openai_api_key_2", "openai_api_key_3"):
            val = getattr(self, attr)
            if val is not None:
                keys.append(val)
        return keys

    @property
    def all_anthropic_keys(self) -> List[SecretStr]:
        """All configured Anthropic API keys for rotation."""
        keys = []
        for attr in ("anthropic_api_key", "anthropic_api_key_2", "anthropic_api_key_3"):
            val = getattr(self, attr)
            if val is not None:
                keys.append(val)
        return keys

    @property
    def allowed_file_extensions(self) -> List[str]:
        """Merged list of all allowed file extensions."""
        return list(set(self.allowed_audio_formats + self.allowed_image_formats))


# Thread-safe counter for key rotation
_key_counter: int = 0
_key_lock = threading.Lock()


def _next_key_index(keys: List[SecretStr]) -> int:
    global _key_counter
    with _key_lock:
        idx = _key_counter % len(keys)
        _key_counter += 1
        return idx


@lru_cache()
def get_settings() -> Settings:
    """Singleton settings instance (cached)."""
    return Settings()
