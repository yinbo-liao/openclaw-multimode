"""Shared pytest fixtures for all test modules.

Provides:
- Mock settings with in-memory SQLite and no real API keys
- Mock OpenAI client (AsyncMock)
- Mock PaddleOCR engine
- Test database with async session
- Sample image and audio data
- Singleton reset between tests
"""

import asyncio
import os
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from pathlib import Path


# === Reset Singletons Before Each Test ===

def _safe_reset_module(module_name: str, *attrs):
    """Safely import and reset module attributes, skipping if not installed."""
    try:
        mod = __import__(module_name, fromlist=["dummy"])
        for attr_name, value in attrs:
            if hasattr(mod, attr_name):
                setattr(mod, attr_name, value)
    except ImportError:
        pass  # Optional dependency not installed, skip


@pytest.fixture(autouse=True)
def reset_singletons():
    """Reset all singleton instances between tests.

    This prevents state leakage between test cases.
    Gracefully skips modules with missing optional dependencies.
    """
    _safe_reset_module("tools.ocr_tool", ("PaddleOCREngine._instance", None), ("_ocr_processor", None), ("_paddle_engine", None))
    _safe_reset_module("tools.whisper_tool", ("_transcriber", None))
    _safe_reset_module("storage.database", ("db_manager.engine", None), ("db_manager.async_session_factory", None))

    # Manually reset PaddleOCREngine instance if module was importable
    try:
        import tools.ocr_tool
        tools.ocr_tool.PaddleOCREngine._instance = None
        tools.ocr_tool._ocr_processor = None
        tools.ocr_tool._paddle_engine = None
    except (ImportError, ModuleNotFoundError):
        pass

    # Reset correlation context (always available)
    from core.middleware import _correlation_id_ctx
    _correlation_id_ctx.set(None)

    yield

    # Cleanup after test
    try:
        import tools.ocr_tool
        tools.ocr_tool.PaddleOCREngine._instance = None
        tools.ocr_tool._ocr_processor = None
        tools.ocr_tool._paddle_engine = None
    except (ImportError, ModuleNotFoundError):
        pass

    try:
        import tools.whisper_tool
        tools.whisper_tool._transcriber = None
    except (ImportError, ModuleNotFoundError):
        pass

    try:
        import storage.database
        storage.database.db_manager.engine = None
        storage.database.db_manager.async_session_factory = None
    except (ImportError, ModuleNotFoundError):
        pass


# === Mock Settings ===

@pytest.fixture
def mock_settings():
    """Mock application settings with test-safe values."""
    with patch("config.settings.Settings") as mock:
        instance = MagicMock()
        instance.debug = False
        instance.log_level = "INFO"
        instance.database_url = "sqlite+aiosqlite:///./test_openclaw_memory.db"
        instance.upload_base_dir = "./tests/fixtures"
        instance.max_file_size_mb = 25
        instance.max_file_size_bytes = 25 * 1024 * 1024
        instance.allowed_audio_formats = ["mp3", "wav", "m4a", "webm", "mp4", "mpeg", "mpga"]
        instance.allowed_image_formats = ["png", "jpg", "jpeg", "gif", "webp"]
        instance.allowed_file_extensions = ["mp3", "wav", "m4a", "webm", "mp4", "mpeg", "mpga", "png", "jpg", "jpeg", "gif", "webp"]
        instance.openai_api_key = None
        instance.openai_api_key_2 = None
        instance.openai_api_key_3 = None
        instance.anthropic_api_key = None
        instance.ocr_fallback_enabled = True
        instance.whisper_mode = "api"
        instance.whisper_model_size = "base"
        instance.whisper_device = "cpu"
        instance.paddleocr_lang = "ch"
        instance.paddleocr_use_gpu = False
        instance.paddleocr_enable_mkldnn = True
        instance.retry_max_attempts = 2
        instance.retry_backoff_base = 1.0
        instance.circuit_breaker_threshold = 3
        instance.circuit_breaker_recovery_seconds = 10
        instance.request_timeout_seconds = 30
        instance.pipeline_timeout_seconds = 60
        instance.health_check_enabled = True
        instance.rate_limit_requests_per_minute = 1000
        instance.rate_limit_burst_size = 100
        instance.max_input_length = 10000
        instance.max_metadata_size_bytes = 10240
        instance.correlation_id_header = "X-Correlation-ID"
        instance.all_openai_keys = []
        instance.all_anthropic_keys = []
        instance.enable_vector_search = False
        instance.vector_store_path = "./test_vector_store"
        mock.return_value = instance
        yield instance


# === Mock OpenAI Client ===

@pytest.fixture
def mock_openai_client():
    """Mock AsyncOpenAI client for testing."""
    with patch("openai.AsyncOpenAI") as mock_client:
        client_instance = AsyncMock()
        mock_client.return_value = client_instance

        # Mock chat completions (for GPT-4o OCR fallback and summary)
        chat_completion = MagicMock()
        chat_completion.choices = [
            MagicMock(message=MagicMock(content="Mock extracted text from image."))
        ]
        client_instance.chat.completions.create = AsyncMock(
            return_value=chat_completion
        )

        # Mock audio transcriptions (for Whisper API)
        client_instance.audio.transcriptions.create = AsyncMock(
            return_value="This is a mock transcription of the audio file."
        )

        yield client_instance


# === Mock PaddleOCR ===

@pytest.fixture
def mock_paddleocr():
    """Mock PaddleOCR engine for testing without real GPU requirements."""
    with patch("tools.ocr_tool.PaddleOCREngine._get_ocr") as mock_get_ocr:
        mock_ocr = MagicMock()
        # Return mock OCR result: list of [bbox, (text, confidence)]
        mock_ocr.ocr.return_value = [
            [
                [[[0, 0], [100, 0], [100, 50], [0, 50]], ("Hello World", 0.95)],
                [[[0, 60], [200, 60], [200, 110], [0, 110]], ("Test OCR", 0.88)],
            ]
        ]
        mock_get_ocr.return_value = mock_ocr
        yield mock_ocr


# === Test Database ===

@pytest.fixture
def test_db(event_loop):
    """Provide an initialized test database (sync fixture wrapping async init)."""
    import storage.database

    loop = event_loop

    # Use in-memory SQLite for tests
    storage.database.db_manager.database_url = "sqlite+aiosqlite:///./test_openclaw_memory.db"
    storage.database.db_manager.engine = None
    storage.database.db_manager.async_session_factory = None

    loop.run_until_complete(storage.database.db_manager.initialize())

    yield storage.database.db_manager

    # Cleanup
    async def _cleanup():
        if storage.database.db_manager.engine:
            async with storage.database.db_manager.engine.begin() as conn:
                await conn.run_sync(storage.database.Base.metadata.drop_all)
            await storage.database.db_manager.close()
    loop.run_until_complete(_cleanup())


# === Sample Data ===

@pytest.fixture
def sample_image_path(tmp_path):
    """Create a sample PNG image file for testing."""
    from PIL import Image
    img = Image.new("RGB", (200, 100), color=(255, 255, 255))
    path = tmp_path / "test_image.png"
    img.save(str(path))
    return str(path)


@pytest.fixture
def sample_audio_path(tmp_path):
    """Create a minimal WAV file for testing."""
    import wave
    import struct
    path = tmp_path / "test_audio.wav"
    with wave.open(str(path), "w") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(44100)
        # Write 1 second of silence
        for _ in range(44100):
            wav.writeframes(struct.pack("<h", 0))
    return str(path)


# === Async Test Helpers ===

@pytest.fixture(scope="session")
def event_loop():
    """Create an event loop for the test session."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


# === Mock Correlation Context ===

@pytest.fixture
def mock_correlation_id():
    """Set a test correlation ID for the test."""
    from core.middleware import CorrelationContext
    cid = "test-cid-12345"
    CorrelationContext.set(cid)
    yield cid
