"""
LangGraph v0.2+ workflow implementation.
Uses TypedDict for state and StateGraph for workflow definition.

Hardening features:
- Path validation on all file inputs
- Input sanitization before intent classification
- Correlation ID generation and propagation
- Per-node and pipeline-level timeouts
- Health check and graceful shutdown
- Structured logging with timing information
"""

import asyncio
import logging
from typing import TypedDict, Annotated, Literal, Optional
from operator import add
from datetime import datetime

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from tools.whisper_tool import _transcriber
from tools.ocr_tool import _ocr_processor
from tools.memory_tool import _memory
from core.exceptions import OpenClawSkillError, PathTraversalError
from core.security import sanitize_file_path, sanitize_input
from core.middleware import (
    CorrelationContext,
    with_timeout,
    CircuitBreaker,
    get_rate_limiter,
)
from config.settings import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


class PipelineState(TypedDict):
    """State schema for the multimodal pipeline."""
    task_type: Literal["transcribe", "ocr", "summarize", "unknown"]
    file_path: Optional[str]
    user_input: str
    language: Optional[str]
    date: Optional[str]
    format_requirements: str
    extracted_text: Optional[str]
    final_output: Optional[str]
    error: Optional[str]
    metadata: Annotated[dict, add]
    correlation_id: Optional[str]
    session_id: Optional[str]


class MultimodalPipeline:
    """LangGraph-based multimodal processing pipeline.

    Features:
    - Intent classification from user input
    - Conditional routing to transcription, OCR, or summary nodes
    - Error handling with full context propagation
    - Health check and graceful shutdown
    """

    def __init__(self):
        self.workflow = self._build_graph()
        self.app = self.workflow.compile(checkpointer=MemorySaver())
        self._pipeline_circuit = CircuitBreaker("pipeline")
        self._startup_time = datetime.now()

    def _build_graph(self):
        """Build the state graph."""
        workflow = StateGraph(PipelineState)

        # Define nodes
        workflow.add_node("classify_intent", self._classify_intent)
        workflow.add_node("validate_input", self._validate_input)
        workflow.add_node("transcribe_audio", self._transcribe_node)
        workflow.add_node("extract_ocr", self._ocr_node)
        workflow.add_node("summarize_day", self._summary_node)
        workflow.add_node("format_output", self._format_output)
        workflow.add_node("handle_error", self._error_handler)

        # Define edges with conditional routing
        workflow.set_entry_point("validate_input")

        workflow.add_edge("validate_input", "classify_intent")

        workflow.add_conditional_edges(
            "classify_intent",
            self._route_task,
            {
                "transcribe": "transcribe_audio",
                "ocr": "extract_ocr",
                "summarize": "summarize_day",
                "unknown": "handle_error",
            },
        )

        workflow.add_edge("transcribe_audio", "format_output")
        workflow.add_edge("extract_ocr", "format_output")
        workflow.add_edge("summarize_day", "format_output")
        workflow.add_edge("format_output", END)
        workflow.add_edge("handle_error", END)

        return workflow

    def _validate_input(self, state: PipelineState) -> PipelineState:
        """Validate and sanitize pipeline inputs."""
        cid = CorrelationContext.ensure()
        state["correlation_id"] = cid

        # Sanitize user input
        user_input = sanitize_input(state.get("user_input", ""))
        state["user_input"] = user_input

        # Validate file path if present
        file_path = state.get("file_path")
        if file_path:
            try:
                safe_path = sanitize_file_path(file_path)
                state["file_path"] = str(safe_path)
            except PathTraversalError as e:
                return {**state, "error": f"File path rejected: {e}", "task_type": "unknown"}

        logger.info(
            f"Pipeline input validated: task={state.get('task_type')}",
            extra={"correlation_id": cid},
        )

        return state

    def _classify_intent(self, state: PipelineState) -> PipelineState:
        """Classify user intent from input."""
        cid = state.get("correlation_id", CorrelationContext.ensure())
        user_input = state.get("user_input", "").lower()
        files = state.get("file_path")

        task = "unknown"

        # Check explicit keywords first
        transcribe_kw = ["transcribe", "audio", "voice", "record", "sound"]
        ocr_kw = ["ocr", "image", "picture", "photo", "scan", "read text", "extract text"]
        summary_kw = ["summary", "summarize", "summarise", "recap"]

        if any(kw in user_input for kw in transcribe_kw):
            task = "transcribe"
        elif any(kw in user_input for kw in ocr_kw):
            task = "ocr"
        elif any(kw in user_input for kw in summary_kw):
            task = "summarize"
        elif files:
            # Infer from file extension
            ext = files.split(".")[-1].lower()
            if ext in settings.allowed_audio_formats:
                task = "transcribe"
            elif ext in settings.allowed_image_formats:
                task = "ocr"
            else:
                task = "unknown"

        logger.info(
            f"Intent classified: {task}",
            extra={"correlation_id": cid, "user_input": user_input[:100]},
        )

        return {**state, "task_type": task}

    def _route_task(self, state: PipelineState) -> str:
        """Route to appropriate node based on task type."""
        return state.get("task_type", "unknown")

    async def _transcribe_node(self, state: PipelineState) -> PipelineState:
        """Execute speech-to-text with timeout."""
        cid = state.get("correlation_id", CorrelationContext.ensure())
        file_path = state.get("file_path")

        if not file_path:
            return {**state, "error": "No audio file provided for transcription"}

        try:
            result = await with_timeout(
                _transcriber.transcribe(
                    file_path,
                    language=state.get("language"),
                ),
                timeout_seconds=settings.request_timeout_seconds,
                error_message="Transcription timed out",
            )

            logger.info(
                f"Transcription complete: {result['word_count']} words, {result['processing_time_seconds']}s",
                extra={"correlation_id": cid},
            )

            return {
                **state,
                "extracted_text": result["text"],
                "metadata": {
                    "processing_time": result["processing_time_seconds"],
                    "mode": result["mode"],
                    "word_count": result["word_count"],
                },
            }

        except Exception as e:
            return {**state, "error": f"Transcription failed: {str(e)}"}

    async def _ocr_node(self, state: PipelineState) -> PipelineState:
        """Execute OCR with timeout."""
        cid = state.get("correlation_id", CorrelationContext.ensure())
        file_path = state.get("file_path")

        if not file_path:
            return {**state, "error": "No image file provided for OCR"}

        try:
            result = await with_timeout(
                _ocr_processor.extract_text(file_path),
                timeout_seconds=settings.request_timeout_seconds,
                error_message="OCR timed out",
            )

            logger.info(
                f"OCR complete: provider={result.provider}, {result.word_count} words, {result.processing_time}s",
                extra={"correlation_id": cid},
            )

            return {
                **state,
                "extracted_text": result.text,
                "metadata": {
                    "provider": result.provider,
                    "processing_time": result.processing_time,
                    "confidence": result.confidence,
                    "word_count": result.word_count,
                },
            }

        except Exception as e:
            return {**state, "error": f"OCR failed: {str(e)}"}

    async def _summary_node(self, state: PipelineState) -> PipelineState:
        """Execute daily summary with timeout."""
        cid = state.get("correlation_id", CorrelationContext.ensure())

        try:
            date = state.get("date") or datetime.now().strftime("%Y-%m-%d")
            result = await with_timeout(
                _memory.summarize_daily_conversations(
                    date=date,
                    format_requirements=state.get("format_requirements", "default"),
                ),
                timeout_seconds=settings.request_timeout_seconds,
                error_message="Summary generation timed out",
            )

            logger.info(
                f"Summary generated for {date}: {len(result.summary)} chars",
                extra={"correlation_id": cid},
            )

            return {
                **state,
                "extracted_text": result.summary,
                "metadata": {
                    "key_topics": result.key_topics,
                    "action_items": result.action_items,
                    "sentiment": result.sentiment,
                    "participant_count": result.participant_count,
                },
            }

        except Exception as e:
            return {**state, "error": f"Summary failed: {str(e)}"}

    def _format_output(self, state: PipelineState) -> PipelineState:
        """Format the final output with metadata."""
        cid = state.get("correlation_id")

        if state.get("error"):
            output = f"Error: {state['error']}"
        else:
            output = state.get("extracted_text", "No output generated")

        meta = state.get("metadata", {})
        if meta:
            output += f"\n\n---\nMeta: {meta}"

        logger.info(
            f"Pipeline output formatted",
            extra={"correlation_id": cid, "output_length": len(output)},
        )

        return {**state, "final_output": output}

    def _error_handler(self, state: PipelineState) -> PipelineState:
        """Handle unknown or invalid tasks."""
        cid = state.get("correlation_id", CorrelationContext.ensure())

        error_msg = state.get("error") or "Unknown task. Supported: transcribe, ocr, summary"

        logger.warning(
            f"Pipeline error handler: {error_msg}",
            extra={"correlation_id": cid},
        )

        return {
            **state,
            "error": error_msg,
            "final_output": f"Error: {error_msg}",
        }

    async def run(self, **kwargs) -> PipelineState:
        """Execute the pipeline with timeout and error handling."""
        cid = CorrelationContext.ensure()
        kwargs["correlation_id"] = cid

        config = {
            "configurable": {
                "thread_id": kwargs.get("session_id", "default"),
            }
        }

        try:
            result = await with_timeout(
                self.app.ainvoke(kwargs, config=config),
                timeout_seconds=settings.pipeline_timeout_seconds,
                error_message="Pipeline execution timed out",
            )

            logger.info(
                f"Pipeline execution complete",
                extra={"correlation_id": cid, "task": result.get("task_type")},
            )

            return result

        except Exception as e:
            logger.error(
                f"Pipeline execution failed: {e}",
                extra={"correlation_id": cid},
            )
            return {
                "task_type": "unknown",
                "file_path": kwargs.get("file_path"),
                "user_input": kwargs.get("user_input", ""),
                "language": kwargs.get("language"),
                "date": kwargs.get("date"),
                "format_requirements": kwargs.get("format_requirements", "default"),
                "extracted_text": None,
                "final_output": f"Pipeline error: {str(e)}",
                "error": str(e),
                "metadata": {},
                "correlation_id": cid,
                "session_id": kwargs.get("session_id", "default"),
            }

    async def health_check(self) -> dict:
        """Health check — verify all pipeline nodes and dependencies."""
        checks = {}

        # Check tools
        try:
            checks["ocr"] = await _ocr_processor.health_check()
        except Exception as e:
            checks["ocr"] = {"status": "unhealthy", "error": str(e)}

        try:
            checks["whisper"] = await _transcriber.health_check()
        except Exception as e:
            checks["whisper"] = {"status": "unhealthy", "error": str(e)}

        try:
            checks["memory"] = await _memory.health_check()
        except Exception as e:
            checks["memory"] = {"status": "unhealthy", "error": str(e)}

        # Check pipeline itself
        checks["pipeline"] = {
            "status": "healthy" if self.app is not None else "unhealthy",
            "circuit": self._pipeline_circuit.state.value,
            "uptime_seconds": round(
                (datetime.now() - self._startup_time).total_seconds(), 1
            ),
        }

        overall = "healthy"
        for name, check in checks.items():
            if check.get("status") == "unhealthy":
                overall = "unhealthy"
                break
            elif check.get("status") == "degraded" and overall == "healthy":
                overall = "degraded"

        return {
            "status": overall,
            "checks": checks,
            "correlation_id": CorrelationContext.ensure(),
        }

    async def shutdown(self) -> None:
        """Graceful shutdown — release all resources."""
        logger.info("Shutting down pipeline...")

        # Shutdown tools
        for tool in [_ocr_processor, _transcriber]:
            try:
                await tool.shutdown()
            except Exception as e:
                logger.warning(f"Error shutting down tool: {e}")

        logger.info("Pipeline shut down")


# Global singleton
pipeline = MultimodalPipeline()
