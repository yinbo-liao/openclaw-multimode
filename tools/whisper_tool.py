"""
Production-grade Whisper integration with local and API modes.
Uses faster-whisper for local inference (4x faster than openai-whisper).

Hardening features:
- Path traversal prevention before file access
- Retry with exponential backoff on API failures
- Circuit breaker for API (auto-fallback to local)
- Timeout configuration
- Structured JSON logging with correlation IDs
- Health check and graceful shutdown
"""

import asyncio
import hashlib
import logging
from typing import Optional, Literal
from pathlib import Path

from openai import AsyncOpenAI

from config.settings import get_settings
from core.exceptions import (
    TranscriptionError,
    UnsupportedFormatError,
    FileTooLargeError,
    PathTraversalError,
    CircuitBreakerOpenError,
    TimeoutError as AppTimeoutError,
)
from core.security import sanitize_file_path, sanitize_input
from core.middleware import (
    CircuitBreaker,
    CircuitState,
    build_retry_decorator,
    with_timeout,
    CorrelationContext,
    get_rate_limiter,
)

logger = logging.getLogger(__name__)
settings = get_settings()

# Valid ISO 639-1 language codes
VALID_LANGUAGES = {
    "en", "zh", "ja", "ko", "fr", "de", "es", "it", "pt", "ru",
    "ar", "hi", "nl", "pl", "tr", "vi", "th", "sv", "da", "fi",
    "no", "he", "id", "ms", "ca", "cs", "el", "hu", "ro", "sk",
    "uk", "bg", "hr", "sr", "auto",
}


class WhisperTranscriber:
    """Handles audio transcription with multiple backends."""

    def __init__(self):
        self.mode = settings.whisper_mode
        self._local_model = None

        # Initialize OpenAI client if key is available
        self.client = None
        if settings.openai_api_key:
            try:
                self.client = AsyncOpenAI(
                    api_key=settings.openai_api_key.get_secret_value(),
                    timeout=float(settings.request_timeout_seconds),
                )
            except Exception:
                self.client = None

        # Circuit breakers
        self._api_circuit = CircuitBreaker("whisper_api")
        self._local_circuit = CircuitBreaker("whisper_local")

        # Retry decorator for API calls
        self._retry_api = build_retry_decorator(
            retryable_exceptions=(TranscriptionError, AppTimeoutError),
        )

    def _get_local_model(self):
        """Lazy-load local faster-whisper model."""
        if self._local_model is None:
            try:
                from faster_whisper import WhisperModel
                self._local_model = WhisperModel(
                    settings.whisper_model_size,
                    device=settings.whisper_device,
                    compute_type=(
                        "int8" if settings.whisper_device == "cpu" else "float16"
                    ),
                )
                logger.info(
                    f"Loaded faster-whisper model: {settings.whisper_model_size}",
                    extra={"correlation_id": CorrelationContext.get()},
                )
            except ImportError:
                raise TranscriptionError(
                    "faster-whisper not installed. Run: pip install faster-whisper"
                )
        return self._local_model

    def _validate_audio(self, file_path: str) -> None:
        """Validate audio file — path safety, format, size."""
        # Path traversal prevention
        try:
            safe_path = sanitize_file_path(file_path)
        except PathTraversalError as e:
            raise TranscriptionError(
                f"File path rejected: {e}", correlation_id=CorrelationContext.get()
            )

        if not safe_path.exists():
            raise TranscriptionError(f"File not found: {file_path}")

        ext = safe_path.suffix.lower().lstrip(".")

        if ext not in settings.allowed_audio_formats:
            raise UnsupportedFormatError(
                f"Format '{ext}' not supported. Allowed: {settings.allowed_audio_formats}"
            )

        size = safe_path.stat().st_size
        if size > settings.max_file_size_bytes:
            raise FileTooLargeError(
                f"File size {size / 1024 / 1024:.1f}MB exceeds limit {settings.max_file_size_mb}MB"
            )

    def _validate_language(self, language: Optional[str]) -> Optional[str]:
        """Validate and sanitize language code."""
        if language is None:
            return None
        lang = sanitize_input(language, max_length=5).lower().strip()
        if lang not in VALID_LANGUAGES and lang != "auto":
            logger.warning(
                f"Unsupported language code '{lang}', defaulting to auto",
                extra={"correlation_id": CorrelationContext.get()},
            )
            return None
        return lang

    async def transcribe_api(self, file_path: str, language: Optional[str] = None) -> str:
        """Transcribe using OpenAI Whisper API with retry."""
        if not self.client:
            raise TranscriptionError("OpenAI API key not configured")

        # Rate limit check
        await get_rate_limiter().check()

        async def _call_api():
            with open(file_path, "rb") as audio_file:
                return await self.client.audio.transcriptions.create(
                    model=settings.whisper_api_model,
                    file=audio_file,
                    language=language,
                    response_format="text",
                )

        # Apply retry
        retry_fn = self._retry_api(_call_api)
        transcript = await retry_fn()

        cid = CorrelationContext.get()
        logger.info(
            f"API transcription completed for {file_path}",
            extra={"correlation_id": cid},
        )
        return transcript

    async def transcribe_local(
        self, file_path: str, language: Optional[str] = None
    ) -> str:
        """Transcribe using local faster-whisper model."""
        model = self._get_local_model()

        try:
            segments, info = model.transcribe(
                file_path,
                language=language,
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=500),
            )

            text_parts = []
            for segment in segments:
                text_parts.append(segment.text.strip())

            result = " ".join(text_parts)

            cid = CorrelationContext.get()
            logger.info(
                f"Local transcription completed. "
                f"Detected language: {info.language}, "
                f"Duration: {info.duration:.1f}s",
                extra={"correlation_id": cid},
            )
            return result

        except Exception as e:
            cid = CorrelationContext.get()
            logger.error(f"Local transcription failed: {e}", extra={"correlation_id": cid})
            raise TranscriptionError(
                f"Local transcription failed: {str(e)}", correlation_id=cid
            )

    async def transcribe(
        self,
        file_path: str,
        language: Optional[str] = None,
        mode: Optional[Literal["api", "local"]] = None,
    ) -> dict:
        """
        Main transcription entry point with structured output.

        Returns dict with text, detected_language, and confidence.

        Auto-fallback behavior:
        - Primary mode fails → tries alternate mode
        - Both modes have circuit breakers to prevent cascading failures
        """
        self._validate_audio(file_path)
        CorrelationContext.ensure()

        language = self._validate_language(language)
        use_mode = mode or self.mode

        start_time = asyncio.get_event_loop().time()
        error = None

        # Try primary mode
        try:
            if use_mode == "api":
                if self._api_circuit.state == CircuitState.OPEN:
                    logger.warning("Whisper API circuit OPEN, trying local")
                    text = await self._local_circuit.call(
                        self.transcribe_local, file_path, language
                    )
                else:
                    text = await self._api_circuit.call(
                        self.transcribe_api, file_path, language
                    )
            else:
                text = await self._local_circuit.call(
                    self.transcribe_local, file_path, language
                )
        except (CircuitBreakerOpenError, TranscriptionError, AppTimeoutError) as e:
            # Fallback to alternate mode
            error = e
            cid = CorrelationContext.get()
            logger.warning(
                f"Primary mode '{use_mode}' failed: {e}. Trying fallback.",
                extra={"correlation_id": cid},
            )

            try:
                fallback_mode = "local" if use_mode == "api" else "api"
                if fallback_mode == "api":
                    if self._api_circuit.state != CircuitState.OPEN and self.client:
                        text = await self._api_circuit.call(
                            self.transcribe_api, file_path, language
                        )
                        use_mode = "api"
                    else:
                        raise TranscriptionError("API fallback unavailable")
                else:
                    text = await self._local_circuit.call(
                        self.transcribe_local, file_path, language
                    )
                    use_mode = "local"
            except Exception as fb_error:
                raise TranscriptionError(
                    f"Both transcription modes failed. Primary: {error}, Fallback: {fb_error}",
                    correlation_id=CorrelationContext.get(),
                )

        duration = asyncio.get_event_loop().time() - start_time

        return {
            "text": sanitize_input(text, max_length=500000),
            "detected_language": language or "auto",
            "processing_time_seconds": round(duration, 2),
            "mode": use_mode,
            "word_count": len(text.split()),
        }

    async def health_check(self) -> dict:
        """Health check — verify transcriber is available."""
        checks = {}

        # Check API mode
        if self.client and self._api_circuit.state != CircuitState.OPEN:
            checks["whisper_api"] = {"status": "healthy", "circuit": self._api_circuit.state.value}
        elif self.client:
            checks["whisper_api"] = {"status": "degraded", "circuit": "open"}
        else:
            checks["whisper_api"] = {"status": "degraded", "note": "API key not configured"}

        # Check local mode
        try:
            self._get_local_model()
            checks["whisper_local"] = {"status": "healthy", "circuit": self._local_circuit.state.value}
        except Exception:
            checks["whisper_local"] = {"status": "degraded", "note": "Local model not loaded"}

        overall = "healthy"
        if (
            checks.get("whisper_api", {}).get("status") == "degraded"
            and checks.get("whisper_local", {}).get("status") == "degraded"
        ):
            overall = "degraded"

        return {"status": overall, "checks": checks}

    async def shutdown(self) -> None:
        """Graceful shutdown — release local model memory."""
        self._local_model = None
        logger.info("WhisperTranscriber shut down")


# Global singleton
_transcriber = WhisperTranscriber()


# === Public API ===


async def transcribe_audio(
    file_path: str, language: Optional[str] = None
) -> str:
    """
    Transcribe an audio file to text using Whisper.

    Args:
        file_path: Path to the audio file
        language: Optional language code (e.g., 'en', 'zh', 'ja')

    Returns:
        Transcribed text content
    """
    result = await _transcriber.transcribe(file_path, language)
    return result["text"]
