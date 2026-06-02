"""
Daily conversation summary with persistent SQLite storage.
Uses LangChain's modern API and structured output via Pydantic.

Hardening features:
- Input sanitization on all stored text
- Date format validation
- Metadata size limits (DoS prevention)
- Session ID validation
- Retry on LLM failures
- Circuit breaker for the summary LLM
- Structured JSON logging with correlation IDs
"""

import json
import logging
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any

from pydantic import BaseModel, Field

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_openai import ChatOpenAI

from config.settings import get_settings
from storage.database import db_manager, ConversationRecord
from core.exceptions import SummaryError, StorageError, ValidationError
from core.security import sanitize_input, validate_session_id
from core.middleware import (
    CircuitBreaker,
    CircuitState,
    build_retry_decorator,
    CorrelationContext,
    get_rate_limiter,
)

logger = logging.getLogger(__name__)
settings = get_settings()

# Valid date format: YYYY-MM-DD
import re
_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class DailySummaryOutput(BaseModel):
    """Structured output for daily summaries."""
    summary: str = Field(description="Concise summary of the day's conversations")
    key_topics: List[str] = Field(description="Main topics discussed")
    action_items: List[str] = Field(
        default=[], description="Action items or decisions made"
    )
    sentiment: str = Field(
        default="neutral", description="Overall sentiment: positive/negative/neutral"
    )
    participant_count: int = Field(
        default=1, description="Estimated number of participants"
    )


class DailyConversationMemory:
    """Production-grade daily conversation memory with persistent storage."""

    def __init__(self):
        self.llm = None
        self._try_init_llm()
        self.parser = PydanticOutputParser(pydantic_object=DailySummaryOutput)
        self._summary_circuit = CircuitBreaker("daily_summary_llm")
        self._retry = build_retry_decorator(
            retryable_exceptions=(SummaryError,),
        )

    def _try_init_llm(self):
        """Initialize the ChatOpenAI client. Gracefully handles missing credentials."""
        try:
            self.llm = ChatOpenAI(
                model="gpt-4o-mini",
                temperature=0.3,
                api_key=settings.openai_api_key.get_secret_value()
                if settings.openai_api_key
                else "dummy-key",
                timeout=settings.request_timeout_seconds,
            )
        except Exception as e:
            logger.warning(f"ChatOpenAI initialization deferred: {e}")
            self.llm = None

    def _validate_date(self, date: str) -> str:
        """Validate date format (YYYY-MM-DD)."""
        date = sanitize_input(date, max_length=10)
        if not _DATE_PATTERN.match(date):
            raise ValidationError(
                f"Invalid date format: '{date}'. Expected YYYY-MM-DD."
            )

        # Validate it's a real date
        try:
            datetime.strptime(date, "%Y-%m-%d")
        except ValueError:
            raise ValidationError(f"Invalid date: '{date}'")

        return date

    def _validate_metadata(self, metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Validate metadata size to prevent DoS via oversized JSON."""
        if metadata is None:
            return {}

        try:
            serialized = json.dumps(metadata)
        except (TypeError, ValueError):
            raise ValidationError("Metadata must be JSON-serializable")

        if len(serialized) > settings.max_metadata_size_bytes:
            raise ValidationError(
                f"Metadata size {len(serialized)} bytes exceeds limit "
                f"{settings.max_metadata_size_bytes} bytes"
            )

        return metadata

    async def add_conversation(
        self,
        text: str,
        role: str = "user",
        session_id: str = "default",
        date: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Add a conversation record to persistent storage with sanitization."""
        # Sanitize inputs
        text = sanitize_input(text, max_length=50000)
        role = sanitize_input(role, max_length=20)
        session_id = validate_session_id(session_id)
        date = date or datetime.now().strftime("%Y-%m-%d")
        date = self._validate_date(date)
        metadata = self._validate_metadata(metadata)

        cid = CorrelationContext.ensure()

        try:
            await db_manager.add_conversation(
                date=date,
                role=role,
                content=text,
                session_id=session_id,
                metadata=metadata,
            )
            logger.info(
                f"Added conversation for {date}, session {session_id}",
                extra={"correlation_id": cid},
            )
        except (StorageError, Exception) as e:
            logger.error(f"Failed to add conversation: {e}", extra={"correlation_id": cid})
            raise StorageError(f"Failed to store conversation: {e}")

    async def get_conversation_texts(
        self, date: str, session_id: Optional[str] = None
    ) -> str:
        """Retrieve formatted conversation texts for a date."""
        date = self._validate_date(date)
        if session_id:
            session_id = validate_session_id(session_id)

        cid = CorrelationContext.ensure()

        try:
            records = await db_manager.get_conversations_by_date(date, session_id)
        except Exception as e:
            logger.error(f"Failed to fetch conversations: {e}", extra={"correlation_id": cid})
            raise StorageError(f"Failed to fetch conversations: {e}")

        if not records:
            return ""

        lines = []
        for record in records:
            time_str = record.timestamp.strftime("%H:%M") if record.timestamp else ""
            prefix = f"[{time_str}] {record.role}:"
            lines.append(f"{prefix} {record.content}")

        return "\n".join(lines)

    async def summarize_daily_conversations(
        self,
        date: str,
        format_requirements: str = "default",
        session_id: Optional[str] = None,
    ) -> DailySummaryOutput:
        """Generate structured summary for a specific date."""
        date = self._validate_date(date)
        format_requirements = sanitize_input(format_requirements, max_length=200)
        if session_id:
            session_id = validate_session_id(session_id)

        cid = CorrelationContext.ensure()

        # Check for cached summary
        try:
            cached = await db_manager.get_summary(date)
        except Exception as e:
            logger.error(f"Failed to check cached summary: {e}", extra={"correlation_id": cid})
            cached = None

        if cached and format_requirements == cached.format_type:
            logger.info(
                f"Returning cached summary for {date}",
                extra={"correlation_id": cid},
            )
            return DailySummaryOutput(
                summary=cached.summary_text,
                key_topics=cached.metadata_json.get("key_topics", []),
                action_items=cached.metadata_json.get("action_items", []),
                sentiment=cached.metadata_json.get("sentiment", "neutral"),
                participant_count=cached.metadata_json.get("participant_count", 1),
            )

        # Get conversation text
        conversation_text = await self.get_conversation_texts(date, session_id)

        if not conversation_text.strip():
            raise SummaryError(f"No conversations found for date: {date}")

        # Rate limit check before LLM call
        await get_rate_limiter().check()

        format_instructions = self.parser.get_format_instructions()

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """You are a professional conversation analyst. Summarize the following daily conversations.
                    Requirements: {format_requirements}

                    {format_instructions}

                    Guidelines:
                    - Be concise but comprehensive
                    - Preserve important decisions and action items
                    - Identify key participants and their contributions
                    - Note any unresolved questions or follow-ups needed""",
                ),
                ("human", "Date: {date}\n\nConversations:\n{conversations}"),
            ]
        )

        if self.llm is None:
            self._try_init_llm()
        if self.llm is None:
            raise SummaryError(
                "LLM not available — OpenAI API key not configured",
                correlation_id=cid,
            )

        chain = prompt | self.llm | self.parser

        async def _call_llm():
            return await chain.ainvoke(
                {
                    "date": date,
                    "conversations": conversation_text,
                    "format_requirements": format_requirements,
                    "format_instructions": format_instructions,
                }
            )

        # Apply retry
        retry_fn = self._retry(_call_llm)

        try:
            result = await self._summary_circuit.call(retry_fn)

            # Cache the summary
            try:
                await db_manager.save_summary(
                    date=date,
                    summary=result.summary,
                    format_type=format_requirements,
                    count=len(conversation_text.split("\n")),
                    metadata={
                        "key_topics": result.key_topics,
                        "action_items": result.action_items,
                        "sentiment": result.sentiment,
                        "participant_count": result.participant_count,
                    },
                )
            except Exception as e:
                logger.warning(
                    f"Failed to cache summary: {e}",
                    extra={"correlation_id": cid},
                )

            logger.info(
                f"Generated summary for {date}: {len(result.summary)} chars",
                extra={"correlation_id": cid},
            )
            return result

        except CircuitBreakerOpenError:
            raise SummaryError(
                "Summary service temporarily unavailable (circuit breaker open)",
                correlation_id=cid,
            )
        except Exception as e:
            logger.error(
                f"Summary generation failed: {e}",
                extra={"correlation_id": cid},
            )
            raise SummaryError(
                f"Failed to generate summary: {str(e)}", correlation_id=cid
            )

    async def get_available_dates(self) -> List[str]:
        """Get list of dates with conversation records."""
        try:
            min_date, max_date = await db_manager.get_date_range()
        except Exception as e:
            logger.error(f"Failed to get date range: {e}")
            return []

        if not min_date or not max_date:
            return []

        dates = []
        current = datetime.strptime(min_date, "%Y-%m-%d")
        end = datetime.strptime(max_date, "%Y-%m-%d")

        while current <= end:
            dates.append(current.strftime("%Y-%m-%d"))
            current += timedelta(days=1)

        return dates

    async def health_check(self) -> dict:
        """Health check — verify memory system is responsive."""
        checks = {}
        try:
            db_health = await db_manager.health_check()
            checks["database"] = db_health
        except Exception as e:
            checks["database"] = {"status": "unhealthy", "error": str(e)}

        checks["summary_llm"] = {
            "status": (
                "healthy" if self._summary_circuit.state != CircuitState.OPEN
                else "degraded"
            ),
            "circuit": self._summary_circuit.state.value,
        }

        overall = "healthy"
        if checks["database"].get("status") == "unhealthy":
            overall = "unhealthy"
        elif checks["summary_llm"]["status"] == "degraded":
            overall = "degraded"

        return {"status": overall, "checks": checks}


# Global instance
_memory = DailyConversationMemory()


# === Public API ===


async def summarize_daily(
    date: str, format_requirements: str = "default"
) -> str:
    """
    Summarize all conversations for a specific date.

    Args:
        date: Date in YYYY-MM-DD format
        format_requirements: Custom formatting instructions

    Returns:
        JSON string of structured summary
    """
    result = await _memory.summarize_daily_conversations(date, format_requirements)
    return result.model_dump_json(indent=2)


async def add_to_memory(
    text: str, role: str = "user", session_id: str = "default"
) -> str:
    """
    Add a conversation to the daily memory store.

    Args:
        text: Conversation content
        role: Speaker role (user/assistant/system)
        session_id: Conversation session identifier

    Returns:
        Confirmation message
    """
    await _memory.add_conversation(text=text, role=role, session_id=session_id)
    return f"Added conversation to memory for session {session_id}"
