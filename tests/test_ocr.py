"""Tests for tools/ocr_tool.py — PaddleOCR, fallback chain, validation."""

import pytest
from unittest.mock import patch, AsyncMock, MagicMock

from tools.ocr_tool import (
    OCRProcessor,
    PaddleOCREngine,
    OCRResult,
    extract_text_from_image,
)
from core.exceptions import (
    OCRError,
    UnsupportedFormatError,
    FileTooLargeError,
    PathTraversalError,
    CircuitBreakerOpenError,
)


class TestPaddleOCREngine:
    """PaddleOCR engine tests."""

    def test_singleton_pattern(self):
        engine1 = PaddleOCREngine()
        engine2 = PaddleOCREngine()
        assert engine1 is engine2

    def test_lazy_loading_not_loaded_initially(self):
        engine = PaddleOCREngine()
        assert engine.ocr is None

    def test_recognize_with_mock(self, mock_paddleocr, sample_image_path):
        """Test recognize returns valid OCRResult with mock PaddleOCR."""
        engine = PaddleOCREngine()
        engine.ocr = None  # Reset to force lazy load via mock

        # We need to mock the _get_ocr to return the mock
        with patch.object(engine, "_get_ocr", return_value=mock_paddleocr):
            import asyncio
            result = asyncio.get_event_loop().run_until_complete(
                engine.recognize(sample_image_path, lang="ch")
            )

        assert isinstance(result, OCRResult)
        assert result.provider == "paddleocr"
        assert "Hello World" in result.text
        assert result.confidence is not None
        assert result.word_count > 0

    @pytest.mark.asyncio
    async def test_recognize_import_error(self, sample_image_path):
        """Test OCRError when PaddleOCR not installed."""
        engine = PaddleOCREngine()
        engine.ocr = None

        with patch.object(engine, "_get_ocr", side_effect=OCRError("Not installed")):
            with pytest.raises(OCRError, match="Not installed"):
                await engine.recognize(sample_image_path)

    @pytest.mark.asyncio
    async def test_health_check_not_loaded(self):
        engine = PaddleOCREngine()
        engine.ocr = None
        result = await engine.health_check()
        assert result["status"] == "healthy"
        assert result["loaded"] is False

    @pytest.mark.asyncio
    async def test_shutdown(self):
        engine = PaddleOCREngine()
        await engine.shutdown()
        assert engine.ocr is None


class TestOCRProcessor:
    """OCRProcessor with fallback chain tests."""

    @pytest.mark.asyncio
    async def test_paddleocr_primary(self, mock_paddleocr, sample_image_path):
        """Test that PaddleOCR is used as primary provider."""
        processor = OCRProcessor()
        with patch.object(processor.paddle_engine, "_get_ocr", return_value=mock_paddleocr):
            result = await processor.extract_text(sample_image_path)
            assert result.provider == "paddleocr"
            assert "Hello World" in result.text

    @pytest.mark.asyncio
    async def test_format_validation(self):
        """Test unsupported format raises error."""
        processor = OCRProcessor()
        # Create a .txt file
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
            f.write(b"test")
            txt_path = f.name

        try:
            with pytest.raises(UnsupportedFormatError):
                await processor.extract_text(txt_path)
        finally:
            import os
            os.unlink(txt_path)

    @pytest.mark.asyncio
    async def test_file_too_large(self, mock_settings):
        """Test file size validation."""
        processor = OCRProcessor()
        # Create a file that exceeds the mock limit
        import tempfile
        large_file = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        large_file.write(b"x" * (26 * 1024 * 1024))  # 26MB
        large_file_path = large_file.name
        large_file.close()

        try:
            with pytest.raises(FileTooLargeError):
                await processor.extract_text(large_file_path)
        finally:
            import os
            os.unlink(large_file_path)

    @pytest.mark.asyncio
    async def test_path_traversal_rejection(self):
        """Test that path traversal is blocked."""
        processor = OCRProcessor()
        with pytest.raises((OCRError, PathTraversalError)):
            await processor.extract_text("../../../etc/passwd.png")

    @pytest.mark.asyncio
    async def test_fallback_to_gpt4o(
        self, mock_paddleocr, mock_openai_client, sample_image_path
    ):
        """Test fallback to GPT-4o when PaddleOCR fails."""
        processor = OCRProcessor()
        processor.client = mock_openai_client

        # Make PaddleOCR fail
        with patch.object(
            processor.paddle_engine, "_get_ocr",
            side_effect=OCRError("PaddleOCR unavailable"),
        ):
            result = await processor.extract_text(sample_image_path)
            assert result.provider == "gpt4o"

    @pytest.mark.asyncio
    async def test_preferred_provider_override(
        self, mock_openai_client, sample_image_path
    ):
        """Test preferred_provider takes priority."""
        processor = OCRProcessor()
        processor.client = mock_openai_client

        result = await processor.extract_text(
            sample_image_path, preferred_provider="gpt4o"
        )
        assert result.provider == "gpt4o"

    @pytest.mark.asyncio
    async def test_circuit_breaker_opens_after_failures(
        self, sample_image_path
    ):
        """Test circuit breaker opens after threshold failures."""
        processor = OCRProcessor()
        # Set a low threshold for testing
        processor._paddle_circuit.threshold = 2

        # Make PaddleOCR fail twice
        with patch.object(
            processor.paddle_engine, "_get_ocr",
            side_effect=OCRError("Boom"),
        ):
            for _ in range(2):
                try:
                    await processor.extract_text(sample_image_path)
                except OCRError:
                    pass

        # Circuit should now be OPEN for paddleocr
        assert processor._paddle_circuit.state.value == "open"

    @pytest.mark.asyncio
    async def test_invalid_lang_code_defaults_to_ch(
        self, mock_paddleocr, sample_image_path
    ):
        """Test that invalid lang code falls back to 'ch'."""
        processor = OCRProcessor()
        with patch.object(processor.paddle_engine, "_get_ocr", return_value=mock_paddleocr):
            # Should not raise — just log warning and use 'ch'
            result = await processor.extract_text(sample_image_path, lang="invalid_lang_xyz")
            assert result.provider == "paddleocr"
