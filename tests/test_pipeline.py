"""Tests for pipelines/langgraph_pipeline.py — intent classification, routing, end-to-end."""

import pytest
from unittest.mock import patch, AsyncMock, MagicMock
from datetime import datetime

from pipelines.langgraph_pipeline import MultimodalPipeline, PipelineState
from tools.ocr_tool import OCRResult


class TestPipelineIntentClassification:
    """Intent classification tests."""

    @pytest.fixture
    def pipeline(self):
        return MultimodalPipeline()

    def test_classify_transcribe_by_keyword(self, pipeline):
        state = {"user_input": "/transcribe meeting.mp3", "file_path": None}
        result = pipeline._classify_intent(state)
        assert result["task_type"] == "transcribe"

    def test_classify_ocr_by_keyword(self, pipeline):
        state = {"user_input": "/ocr scan.png", "file_path": None}
        result = pipeline._classify_intent(state)
        assert result["task_type"] == "ocr"

    def test_classify_summary_by_keyword(self, pipeline):
        state = {"user_input": "/summary 2024-06-01", "file_path": None}
        result = pipeline._classify_intent(state)
        assert result["task_type"] == "summarize"

    def test_classify_audio_file_extension(self, pipeline):
        state = {"user_input": "process this file", "file_path": "recording.mp3"}
        result = pipeline._classify_intent(state)
        assert result["task_type"] == "transcribe"

    def test_classify_image_file_extension(self, pipeline):
        state = {"user_input": "extract text", "file_path": "photo.png"}
        result = pipeline._classify_intent(state)
        assert result["task_type"] == "ocr"

    def test_classify_unknown(self, pipeline):
        state = {"user_input": "hello", "file_path": None}
        result = pipeline._classify_intent(state)
        assert result["task_type"] == "unknown"

    def test_classify_unknown_file_extension(self, pipeline):
        state = {"user_input": "process", "file_path": "data.pdf"}
        result = pipeline._classify_intent(state)
        assert result["task_type"] == "unknown"


class TestPipelineRouting:
    """Routing logic tests."""

    @pytest.fixture
    def pipeline(self):
        return MultimodalPipeline()

    def test_route_transcribe(self, pipeline):
        state = {"task_type": "transcribe"}
        assert pipeline._route_task(state) == "transcribe"

    def test_route_ocr(self, pipeline):
        state = {"task_type": "ocr"}
        assert pipeline._route_task(state) == "ocr"

    def test_route_summarize(self, pipeline):
        state = {"task_type": "summarize"}
        assert pipeline._route_task(state) == "summarize"

    def test_route_unknown(self, pipeline):
        state = {"task_type": "unknown"}
        assert pipeline._route_task(state) == "unknown"


class TestPipelineNodes:
    """Individual node tests."""

    @pytest.fixture
    def pipeline(self):
        return MultimodalPipeline()

    def test_error_handler(self, pipeline):
        state = {"error": "Something went wrong"}
        result = pipeline._error_handler(state)
        assert result["error"] is not None

    def test_format_output_with_metadata(self, pipeline):
        state = {
            "extracted_text": "Hello World",
            "metadata": {"provider": "test"},
            "error": None,
        }
        result = pipeline._format_output(state)
        assert "Hello World" in result["final_output"]
        assert "Meta:" in result["final_output"]

    def test_format_output_with_error(self, pipeline):
        state = {
            "extracted_text": None,
            "metadata": {},
            "error": "Processing failed",
        }
        result = pipeline._format_output(state)
        assert "Error:" in result["final_output"]

    def test_validate_input_sanitizes_user_input(self, pipeline):
        state = {"user_input": "hello\x00world", "file_path": None}
        result = pipeline._validate_input(state)
        assert "\x00" not in result["user_input"]

    def test_validate_input_path_traversal_rejected(self, pipeline):
        state = {"user_input": "ocr", "file_path": "../../../etc/passwd"}
        result = pipeline._validate_input(state)
        assert result.get("error") is not None
        assert result["task_type"] == "unknown"

    @pytest.mark.asyncio
    async def test_ocr_node(self, pipeline):
        """Test OCR node execution with mock."""
        mock_result = OCRResult(
            text="Extracted text from image.",
            provider="paddleocr",
            confidence=0.95,
            processing_time=0.5,
            word_count=4,
        )

        with patch("pipelines.langgraph_pipeline._ocr_processor") as mock_processor:
            mock_processor.extract_text = AsyncMock(return_value=mock_result)
            state = {
                "file_path": "/test/image.png",
                "task_type": "ocr",
                "user_input": "/ocr image.png",
                "language": None,
                "date": None,
                "format_requirements": "default",
                "extracted_text": None,
                "final_output": None,
                "error": None,
                "metadata": {},
                "correlation_id": "test-cid",
                "session_id": "test",
            }
            result = await pipeline._ocr_node(state)
            assert result["extracted_text"] == "Extracted text from image."
            assert result["metadata"]["provider"] == "paddleocr"
            assert result["error"] is None

    @pytest.mark.asyncio
    async def test_ocr_node_no_file(self, pipeline):
        """Test OCR node with no file path."""
        state = {
            "file_path": None,
            "task_type": "ocr",
            "user_input": "/ocr",
            "language": None,
            "date": None,
            "format_requirements": "default",
            "extracted_text": None,
            "final_output": None,
            "error": None,
            "metadata": {},
            "correlation_id": "test-cid",
            "session_id": "test",
        }
        result = await pipeline._ocr_node(state)
        assert result["error"] is not None

    @pytest.mark.asyncio
    async def test_transcribe_node_no_file(self, pipeline):
        """Test transcribe node with no file."""
        state = {
            "file_path": None,
            "task_type": "transcribe",
            "user_input": "/transcribe",
            "language": None,
            "date": None,
            "format_requirements": "default",
            "extracted_text": None,
            "final_output": None,
            "error": None,
            "metadata": {},
            "correlation_id": "test-cid",
            "session_id": "test",
        }
        result = await pipeline._transcribe_node(state)
        assert result["error"] is not None
