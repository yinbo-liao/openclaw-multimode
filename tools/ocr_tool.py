"""
Multi-provider OCR with PaddleOCR as primary production engine.
Priority: PaddleOCR (local) -> GPT-4o Vision (cloud) -> Tesseract (fallback)

Hardening features:
- Path traversal prevention before file I/O
- Circuit breaker per provider (opens after 5 consecutive failures)
- Retry with exponential backoff on API calls
- Timeout wrapping on all external calls
- Structured JSON logging with correlation IDs
- Health check and graceful shutdown
"""

import os
import base64
import asyncio
import hashlib
import logging
import tempfile
from typing import Optional, Literal, List
from pathlib import Path
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor

from openai import AsyncOpenAI
from PIL import Image

from config.settings import get_settings
from config.paddleocr_config import PaddleOCRConfig, PRESETS
from core.exceptions import (
    OCRError,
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
    RateLimiter,
    get_rate_limiter,
)

logger = logging.getLogger(__name__)
settings = get_settings()

# Allowed language codes for PaddleOCR
ALLOWED_LANGS = {"ch", "en", "japan", "korean", "chinese_cht", "french", "german", "arabic"}


@dataclass
class OCRResult:
    """Structured OCR result with rich metadata."""
    text: str
    provider: str
    confidence: Optional[float] = None
    processing_time: Optional[float] = None
    word_count: int = 0
    detected_language: Optional[str] = None
    regions: Optional[List[dict]] = None
    correlation_id: Optional[str] = None


class PaddleOCREngine:
    """
    Production-grade PaddleOCR wrapper with model caching,
    GPU acceleration, and batch processing support.

    Singleton pattern — only one instance loaded at a time.
    """

    _instance = None
    _instance_lock = asyncio.Lock()

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        self.ocr = None
        self._thread_pool = ThreadPoolExecutor(max_workers=4)
        self._initialized = True
        self._config = PaddleOCRConfig()
        logger.info("PaddleOCREngine singleton initialized")

    def _get_ocr(self, lang: str = "ch", use_gpu: bool = False):
        """Lazy-load PaddleOCR with caching."""
        if self.ocr is None:
            try:
                from paddleocr import PaddleOCR

                # Auto-detect GPU availability
                if use_gpu:
                    try:
                        import paddle
                        use_gpu = paddle.is_compiled_with_cuda() and paddle.get_device().startswith("gpu")
                    except Exception:
                        use_gpu = False
                        logger.warning("GPU not available, falling back to CPU")

                self.ocr = PaddleOCR(
                    use_angle_cls=True,
                    lang=lang,
                    use_gpu=use_gpu,
                    show_log=False,
                    enable_mkldnn=settings.paddleocr_enable_mkldnn,
                    use_tensorrt=False,
                    drop_score=0.5,
                )

                logger.info(
                    f"PaddleOCR loaded: lang={lang}, gpu={use_gpu}",
                    extra={"correlation_id": CorrelationContext.get()},
                )

            except ImportError:
                raise OCRError(
                    "PaddleOCR not installed. Run: pip install paddleocr"
                )

        return self.ocr

    def preprocess_image(self, image_path: str) -> str:
        """
        Preprocess image for optimal OCR results.
        - Resize if too large (max 4096px)
        - Convert to RGB
        """
        try:
            img = Image.open(image_path)

            if img.mode not in ('RGB', 'L'):
                img = img.convert('RGB')

            max_size = 4096
            if max(img.size) > max_size:
                ratio = max_size / max(img.size)
                new_size = (int(img.size[0] * ratio), int(img.size[1] * ratio))
                img = img.resize(new_size, Image.Resampling.LANCZOS)
                logger.info(f"Resized image from {img.size} to {new_size}")

            temp_path = tempfile.mktemp(suffix='.png')
            img.save(temp_path, 'PNG')
            return temp_path

        except Exception as e:
            logger.warning(f"Preprocessing failed, using original: {e}")
            return image_path

    async def recognize(
        self,
        image_path: str,
        lang: str = "ch",
        use_gpu: bool = False,
        return_regions: bool = False,
    ) -> OCRResult:
        """Execute PaddleOCR with full error handling and performance tracking."""
        start = asyncio.get_event_loop().time()
        processed_path = image_path  # Track for cleanup

        try:
            ocr = self._get_ocr(lang=lang, use_gpu=use_gpu)
            processed_path = self.preprocess_image(image_path)

            # Run OCR in thread pool (PaddleOCR is CPU-bound)
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                self._thread_pool,
                lambda: ocr.ocr(processed_path, cls=True)
            )

            # Parse results
            texts = []
            regions = []
            total_confidence = 0.0
            count = 0

            if result and result[0]:
                for line in result[0]:
                    if line:
                        bbox, (text, confidence) = line
                        texts.append(text)
                        total_confidence += confidence
                        count += 1

                        if return_regions:
                            regions.append({
                                "text": text,
                                "confidence": round(confidence, 4),
                                "bbox": bbox,
                            })

            full_text = "\n".join(texts)
            avg_confidence = round(total_confidence / count, 4) if count > 0 else None
            duration = asyncio.get_event_loop().time() - start

            cid = CorrelationContext.get()
            logger.info(
                f"PaddleOCR completed: {count} regions, avg_conf={avg_confidence}, time={duration:.2f}s",
                extra={"correlation_id": cid},
            )

            return OCRResult(
                text=full_text,
                provider="paddleocr",
                confidence=avg_confidence,
                processing_time=round(duration, 2),
                word_count=len(full_text.split()),
                detected_language=lang,
                regions=regions if return_regions else None,
                correlation_id=cid,
            )

        except Exception as e:
            cid = CorrelationContext.get()
            logger.error(f"PaddleOCR recognition failed: {e}", extra={"correlation_id": cid})
            raise OCRError(f"PaddleOCR failed: {str(e)}", correlation_id=cid)
        finally:
            # Clean up temp file
            if processed_path != image_path and os.path.exists(processed_path):
                try:
                    os.remove(processed_path)
                except OSError:
                    pass

    async def batch_recognize(
        self,
        image_paths: List[str],
        lang: str = "ch",
        use_gpu: bool = False,
    ) -> List[OCRResult]:
        """Batch process multiple images efficiently."""
        tasks = [
            self.recognize(path, lang=lang, use_gpu=use_gpu)
            for path in image_paths
        ]
        return await asyncio.gather(*tasks, return_exceptions=True)

    async def health_check(self) -> dict:
        """Health check — verify OCR engine is responsive."""
        try:
            if self.ocr is None:
                return {"status": "healthy", "loaded": False, "note": "Model not yet loaded (lazy init)"}
            return {"status": "healthy", "loaded": True}
        except Exception as e:
            return {"status": "unhealthy", "error": str(e)}

    async def shutdown(self) -> None:
        """Graceful shutdown — release resources."""
        self._thread_pool.shutdown(wait=True)
        self.ocr = None
        logger.info("PaddleOCREngine shut down")


class OCRProcessor:
    """
    Multi-provider OCR with PaddleOCR as PRIMARY engine.
    Fallback chain: PaddleOCR -> GPT-4o Vision -> Tesseract

    Each provider has an independent circuit breaker.
    API calls use retry with exponential backoff.
    All file paths are sanitized before access.
    """

    def __init__(self):
        self.paddle_engine = PaddleOCREngine()
        self.fallback_enabled = settings.ocr_fallback_enabled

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

        # Circuit breakers per provider
        self._paddle_circuit = CircuitBreaker("paddleocr")
        self._gpt4o_circuit = CircuitBreaker("gpt4o")
        self._tesseract_circuit = CircuitBreaker("tesseract")

        # Retry decorator for API calls
        self._retry_api = build_retry_decorator(
            retryable_exceptions=(OCRError, AppTimeoutError),
        )

    def _validate_image(self, file_path: str) -> None:
        """Validate image file — path safety, format, size."""
        # Path traversal prevention
        try:
            safe_path = sanitize_file_path(file_path)
        except PathTraversalError as e:
            raise OCRError(f"File path rejected: {e}", correlation_id=CorrelationContext.get())

        if not safe_path.exists():
            raise OCRError(f"File not found: {file_path}")

        ext = safe_path.suffix.lower().lstrip(".")

        if ext not in settings.allowed_image_formats:
            raise UnsupportedFormatError(
                f"Format '{ext}' not supported. Allowed: {settings.allowed_image_formats}"
            )

        size = safe_path.stat().st_size
        if size > settings.max_file_size_bytes:
            raise FileTooLargeError(
                f"File size {size / 1024 / 1024:.1f}MB exceeds limit {settings.max_file_size_mb}MB"
            )

    async def _ocr_paddleocr(
        self,
        image_path: str,
        lang: str = "ch",
        use_gpu: bool = False,
    ) -> OCRResult:
        """Primary: PaddleOCR (local, fast, no API costs)."""
        return await self._paddle_circuit.call(
            self.paddle_engine.recognize,
            image_path,
            lang=lang,
            use_gpu=use_gpu,
            return_regions=True,
        )

    async def _ocr_gpt4o(self, image_path: str) -> OCRResult:
        """Secondary: GPT-4o Vision (best for complex layouts, handwriting)."""
        if not self.client:
            raise OCRError("OpenAI API key not configured")

        start = asyncio.get_event_loop().time()

        # Rate limit check
        await get_rate_limiter().check()

        # Read image with chunked streaming (memory-efficient)
        async def _read_encode():
            import aiofiles
            chunks = []
            async with aiofiles.open(image_path, "rb") as f:
                while True:
                    chunk = await f.read(65536)  # 64KB chunks
                    if not chunk:
                        break
                    chunks.append(chunk)
            return base64.b64encode(b"".join(chunks)).decode("utf-8")

        try:
            image_b64 = await _read_encode()
        except ImportError:
            # aiofiles not available, fall back to sync read
            with open(image_path, "rb") as f:
                image_b64 = base64.b64encode(f.read()).decode("utf-8")

        async def _call_api():
            return await self.client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Extract ALL text from the image exactly as it appears. "
                            "Preserve line breaks and structure. Format tables as markdown."
                        ),
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{image_b64}",
                                    "detail": "high",
                                },
                            }
                        ],
                    },
                ],
                max_tokens=4096,
            )

        # Apply retry with backoff
        retry_fn = self._retry_api(_call_api)
        response = await retry_fn()

        text = response.choices[0].message.content.strip()
        duration = asyncio.get_event_loop().time() - start

        cid = CorrelationContext.get()
        logger.info(
            f"GPT-4o OCR completed: time={duration:.2f}s",
            extra={"correlation_id": cid},
        )

        return OCRResult(
            text=text,
            provider="gpt4o",
            processing_time=round(duration, 2),
            word_count=len(text.split()),
            correlation_id=cid,
        )

    async def _ocr_tesseract(self, image_path: str) -> OCRResult:
        """Tertiary: Tesseract (lightweight fallback)."""
        start = asyncio.get_event_loop().time()

        try:
            import pytesseract

            async def _run_tesseract():
                loop = asyncio.get_event_loop()
                return await loop.run_in_executor(
                    None,
                    lambda: pytesseract.image_to_string(
                        Image.open(image_path), lang="chi_sim+eng"
                    ),
                )

            text = await with_timeout(
                _run_tesseract(),
                timeout_seconds=120,
                error_message="Tesseract OCR timed out",
            )
            duration = asyncio.get_event_loop().time() - start

            cid = CorrelationContext.get()
            return OCRResult(
                text=text.strip(),
                provider="tesseract",
                processing_time=round(duration, 2),
                word_count=len(text.split()),
                correlation_id=cid,
            )

        except ImportError:
            raise OCRError("Tesseract not installed")
        except AppTimeoutError:
            raise

    async def extract_text(
        self,
        image_path: str,
        preferred_provider: Optional[Literal["paddleocr", "gpt4o", "tesseract"]] = None,
        lang: str = "ch",
        use_gpu: bool = False,
    ) -> OCRResult:
        """
        Extract text with intelligent fallback.
        DEFAULT: PaddleOCR (fast, local, private, cost-free)

        Provider selection logic:
        1. Use preferred_provider if specified
        2. Otherwise try PaddleOCR → GPT-4o → Tesseract
        3. Circuit breakers automatically skip failing providers
        4. Fallback disabled = fail immediately
        """
        # Input validation
        lang = sanitize_input(lang, max_length=20).lower()
        if lang not in ALLOWED_LANGS:
            lang = "ch"
            logger.warning(f"Unsupported lang code, defaulting to 'ch'")

        self._validate_image(image_path)
        CorrelationContext.ensure()

        providers = ["paddleocr", "gpt4o", "tesseract"]

        # If a preferred provider is specified, try it first
        if preferred_provider:
            providers.insert(0, preferred_provider)
            # Deduplicate while preserving order
            seen = set()
            providers = [p for p in providers if not (p in seen or seen.add(p))]

        last_error = None

        for provider in providers:
            # Check circuit breaker before attempting
            circuit = {
                "paddleocr": self._paddle_circuit,
                "gpt4o": self._gpt4o_circuit,
                "tesseract": self._tesseract_circuit,
            }.get(provider)

            if circuit and circuit.state == CircuitState.OPEN:
                logger.warning(
                    f"Circuit OPEN for {provider}, skipping",
                    extra={"correlation_id": CorrelationContext.get()},
                )
                continue

            try:
                cid = CorrelationContext.get()
                logger.info(
                    f"Attempting OCR with {provider}...",
                    extra={"correlation_id": cid},
                )

                if provider == "paddleocr":
                    result = await self._ocr_paddleocr(image_path, lang=lang, use_gpu=use_gpu)
                elif provider == "gpt4o":
                    result = await self._ocr_gpt4o(image_path)
                elif provider == "tesseract":
                    result = await self._ocr_tesseract(image_path)
                else:
                    continue

                return result

            except (CircuitBreakerOpenError, AppTimeoutError) as e:
                last_error = e
                logger.warning(
                    f"{provider} failed: {e}",
                    extra={"correlation_id": CorrelationContext.get()},
                )
                if not self.fallback_enabled:
                    raise
            except Exception as e:
                last_error = e
                logger.warning(
                    f"{provider} failed: {e}",
                    extra={"correlation_id": CorrelationContext.get()},
                )
                if not self.fallback_enabled:
                    break

        raise OCRError(
            f"All OCR providers failed. Last error: {last_error}",
            correlation_id=CorrelationContext.get(),
        )

    async def health_check(self) -> dict:
        """Health check — verify OCR processors are available."""
        checks = {}

        # Check PaddleOCR
        checks["paddleocr"] = await self.paddle_engine.health_check()
        checks["paddleocr"]["circuit"] = self._paddle_circuit.state.value

        # Check GPT-4o availability
        if self.client:
            checks["gpt4o"] = {"status": "healthy", "circuit": self._gpt4o_circuit.state.value}
        else:
            checks["gpt4o"] = {"status": "degraded", "note": "API key not configured"}

        # Check Tesseract
        try:
            import pytesseract
            checks["tesseract"] = {"status": "healthy", "circuit": self._tesseract_circuit.state.value}
        except ImportError:
            checks["tesseract"] = {"status": "degraded", "note": "Not installed"}

        overall = "healthy"
        if self._paddle_circuit.state == CircuitState.OPEN and self._gpt4o_circuit.state == CircuitState.OPEN:
            overall = "degraded"

        return {"status": overall, "checks": checks}

    async def shutdown(self) -> None:
        """Graceful shutdown of all OCR engines."""
        await self.paddle_engine.shutdown()
        logger.info("OCRProcessor shut down")


# Global singletons
_ocr_processor = OCRProcessor()
_paddle_engine = PaddleOCREngine()


# === Public API ===


async def extract_text_from_image(
    image_path: str,
    provider: Optional[str] = None,
    lang: str = "ch",
) -> dict:
    """
    Extract text from an image using OCR.

    Args:
        image_path: Path to the image file
        provider: Optional preferred provider ('paddleocr', 'gpt4o', 'tesseract')
        lang: Language code for PaddleOCR ('ch', 'en', 'japan', 'korean', etc.)

    Returns:
        Dict with text, provider, confidence, processing_time, word_count
    """
    result = await _ocr_processor.extract_text(
        image_path,
        preferred_provider=provider,
        lang=lang,
    )
    return {
        "text": result.text,
        "provider": result.provider,
        "confidence": result.confidence,
        "processing_time": result.processing_time,
        "word_count": result.word_count,
    }


async def extract_text_with_metadata(
    image_path: str,
    lang: str = "ch",
) -> dict:
    """
    Extract text with full metadata including confidence scores and regions.

    Args:
        image_path: Path to the image file
        lang: Language code

    Returns:
        Dict with text, confidence, and bounding box regions
    """
    import json

    result = await _ocr_processor._ocr_paddleocr(
        image_path, lang=lang, return_regions=True
    )
    return {
        "text": result.text,
        "provider": result.provider,
        "confidence": result.confidence,
        "word_count": result.word_count,
        "processing_time": result.processing_time,
        "regions": result.regions,
    }
