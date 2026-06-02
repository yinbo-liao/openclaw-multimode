"""Tests for tools/whisper_tool.py — transcription, validation, fallback."""

import pytest
from unittest.mock import patch, AsyncMock

from tools.whisper_tool import WhisperTranscriber
from core.exceptions import (
    TranscriptionError,
    UnsupportedFormatError,
    FileTooLargeError,
    PathTraversalError,
)


class TestWhisperTranscriber:
    """Whisper transcriber tests."""

    @pytest.mark.asyncio
    async def test_api_transcription(self, mock_openai_client, sample_audio_path):
        """Test transcription via OpenAI API."""
        transcriber = WhisperTranscriber()
        transcriber.client = mock_openai_client

        result = await transcriber.transcribe(sample_audio_path, mode="api")

        assert "text" in result
        assert "mock transcription" in result["text"].lower()
        assert result["mode"] == "api"
        assert result["word_count"] > 0
        assert "processing_time_seconds" in result

    @pytest.mark.asyncio
    async def test_format_validation_unsupported(self):
        """Test that unsupported audio formats are rejected."""
        transcriber = WhisperTranscriber()
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
            f.write(b"not audio data")
            txt_path = f.name

        try:
            with pytest.raises(UnsupportedFormatError):
                await transcriber.transcribe(txt_path)
        finally:
            import os
            os.unlink(txt_path)

    @pytest.mark.asyncio
    async def test_file_size_validation_exceeded(self):
        """Test that oversized files are rejected."""
        transcriber = WhisperTranscriber()
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(b"x" * (26 * 1024 * 1024))  # 26MB
            large_path = f.name

        try:
            with pytest.raises(FileTooLargeError):
                await transcriber.transcribe(large_path)
        finally:
            import os
            os.unlink(large_path)

    @pytest.mark.asyncio
    async def test_path_traversal_rejection(self):
        """Test path traversal is blocked at transcription level."""
        transcriber = WhisperTranscriber()
        with pytest.raises((TranscriptionError, PathTraversalError)):
            await transcriber.transcribe("../../../etc/shadow.wav")

    @pytest.mark.asyncio
    async def test_invalid_language_code(self, mock_openai_client, sample_audio_path):
        """Test that invalid language codes are sanitized."""
        transcriber = WhisperTranscriber()
        transcriber.client = mock_openai_client

        # Should not raise — just warn and use auto
        result = await transcriber.transcribe(
            sample_audio_path, language="invalid_language_code_xyz"
        )
        assert "text" in result
        assert result["detected_language"] == "auto" or result["detected_language"] != "invalid_language_code_xyz"

    @pytest.mark.asyncio
    async def test_api_key_not_configured(self, sample_audio_path):
        """Test proper error when API key is missing."""
        transcriber = WhisperTranscriber()
        transcriber.client = None

        with pytest.raises(TranscriptionError, match="API key"):
            await transcriber.transcribe(sample_audio_path, mode="api")

    @pytest.mark.asyncio
    async def test_auto_fallback_to_local(
        self, mock_openai_client, sample_audio_path
    ):
        """Test automatic fallback from API to local on failure."""
        transcriber = WhisperTranscriber()
        transcriber.client = mock_openai_client

        # Make API fail with a retryable exception type
        from core.exceptions import TranscriptionError
        mock_openai_client.audio.transcriptions.create.side_effect = TranscriptionError("API down")

        # Make local succeed by mocking
        with patch.object(
            transcriber,
            "transcribe_local",
            new_callable=AsyncMock,
            return_value="Local transcription result.",
        ):
            result = await transcriber.transcribe(sample_audio_path, mode="api")
            assert result["mode"] == "local"
            assert "Local transcription" in result["text"]

    @pytest.mark.asyncio
    async def test_structured_output_keys(self, mock_openai_client, sample_audio_path):
        """Test that transcribe returns all required keys."""
        transcriber = WhisperTranscriber()
        transcriber.client = mock_openai_client

        result = await transcriber.transcribe(sample_audio_path, mode="api")

        required_keys = {"text", "detected_language", "processing_time_seconds", "mode", "word_count"}
        assert required_keys <= set(result.keys())

    @pytest.mark.asyncio
    async def test_health_check(self, mock_openai_client):
        """Test health check returns valid structure."""
        transcriber = WhisperTranscriber()
        transcriber.client = mock_openai_client

        result = await transcriber.health_check()

        assert "status" in result
        assert "checks" in result
        assert "whisper_api" in result["checks"]
