"""Tests for tools/memory_tool.py — daily summaries, caching, validation."""

import pytest
from unittest.mock import patch, AsyncMock, MagicMock
from datetime import datetime, timedelta

from tools.memory_tool import (
    DailyConversationMemory,
    DailySummaryOutput,
    add_to_memory,
    summarize_daily,
)
from core.exceptions import SummaryError, ValidationError, StorageError


class TestDailyConversationMemory:
    """Daily conversation memory tests."""

    @pytest.mark.asyncio
    async def test_add_conversation(self, test_db):
        """Test adding a conversation to storage."""
        memory = DailyConversationMemory()
        today = datetime.now().strftime("%Y-%m-%d")

        await memory.add_conversation(
            text="Hello, this is a test conversation.",
            role="user",
            session_id="test_session",
            date=today,
        )

        texts = await memory.get_conversation_texts(today, session_id="test_session")
        assert "Hello, this is a test conversation" in texts

    @pytest.mark.asyncio
    async def test_empty_conversations_raises_error(self, test_db):
        """Test that summarizing with no conversations raises error."""
        memory = DailyConversationMemory()
        future_date = (datetime.now() + timedelta(days=365)).strftime("%Y-%m-%d")

        with pytest.raises(SummaryError, match="No conversations"):
            await memory.summarize_daily_conversations(future_date)

    @pytest.mark.asyncio
    async def test_date_format_validation(self):
        """Test invalid date format raises error."""
        memory = DailyConversationMemory()
        with pytest.raises(ValidationError, match="Invalid date"):
            await memory.summarize_daily_conversations("2024/06/01")

    @pytest.mark.asyncio
    async def test_nonexistent_date(self):
        """Test that an impossible date raises error."""
        memory = DailyConversationMemory()
        with pytest.raises(ValidationError, match="Invalid date"):
            await memory.summarize_daily_conversations("2024-13-45")

    @pytest.mark.asyncio
    async def test_summary_generation_with_mock(
        self, test_db, mock_openai_client
    ):
        """Test summary generation with mock LLM."""
        memory = DailyConversationMemory()
        today = datetime.now().strftime("%Y-%m-%d")

        # Add test conversation
        await memory.add_conversation(
            text="Let's discuss the Q3 roadmap.",
            role="user",
            session_id="test_session",
            date=today,
        )
        await memory.add_conversation(
            text="I think we should focus on AI integration.",
            role="assistant",
            session_id="test_session",
            date=today,
        )

        # Mock the LLM chain to return structured output
        mock_result = DailySummaryOutput(
            summary="Discussed Q3 roadmap focusing on AI integration.",
            key_topics=["Q3 roadmap", "AI integration"],
            action_items=["Prepare AI integration proposal"],
            sentiment="positive",
            participant_count=2,
        )

        with patch.object(
            memory, "_summary_circuit",
        ) as mock_circuit:
            mock_circuit.state.value = "closed"
            mock_circuit.call = AsyncMock(return_value=mock_result)

            result = await memory.summarize_daily_conversations(today)

            assert isinstance(result, DailySummaryOutput)
            assert "Q3 roadmap" in result.summary
            assert "AI integration" in result.key_topics
            assert result.sentiment == "positive"

    @pytest.mark.asyncio
    async def test_cached_summary_returned(
        self, test_db
    ):
        """Test that a cached summary is returned on second call."""
        import asyncio

        memory = DailyConversationMemory()
        today = datetime.now().strftime("%Y-%m-%d")

        # Add conversation
        await memory.add_conversation(
            text="Test content for caching.",
            role="user",
            session_id="test_cache",
            date=today,
        )

        mock_result = DailySummaryOutput(
            summary="Cached summary test.",
            key_topics=["Testing"],
            action_items=[],
            sentiment="neutral",
            participant_count=1,
        )

        with patch.object(memory, "_summary_circuit") as mock_circuit:
            mock_circuit.state.value = "closed"
            mock_circuit.call = AsyncMock(return_value=mock_result)

            # First call — generates and caches
            first = await memory.summarize_daily_conversations(today)
            assert first.summary == "Cached summary test."

        # Second call — should hit cache (no circuit call needed)
        second = await memory.summarize_daily_conversations(today)
        assert second.summary == "Cached summary test."

    @pytest.mark.asyncio
    async def test_session_id_validation(self):
        """Test session ID is validated."""
        memory = DailyConversationMemory()
        with pytest.raises(ValidationError):
            await memory.add_conversation(
                text="Test",
                role="user",
                session_id="invalid; DROP TABLE users;",
            )

    @pytest.mark.asyncio
    async def test_metadata_size_limit(self):
        """Test metadata size limits prevent DoS."""
        memory = DailyConversationMemory()
        with pytest.raises(ValidationError, match="Metadata size"):
            await memory.add_conversation(
                text="Test",
                role="user",
                session_id="test",
                metadata={"large_key": "x" * 20000},
            )

    @pytest.mark.asyncio
    async def test_multiple_sessions_isolation(self, test_db):
        """Test that conversations are isolated by session_id."""
        memory = DailyConversationMemory()
        today = datetime.now().strftime("%Y-%m-%d")

        await memory.add_conversation(
            text="Session A content.",
            role="user",
            session_id="session_a",
            date=today,
        )
        await memory.add_conversation(
            text="Session B content.",
            role="user",
            session_id="session_b",
            date=today,
        )

        texts_a = await memory.get_conversation_texts(today, session_id="session_a")
        texts_b = await memory.get_conversation_texts(today, session_id="session_b")
        texts_all = await memory.get_conversation_texts(today)

        assert "Session A content" in texts_a
        assert "Session B content" not in texts_a
        assert "Session B content" in texts_b
        assert "Session A content" not in texts_b
        # All sessions
        assert "Session A" in texts_all
        assert "Session B" in texts_all

    @pytest.mark.asyncio
    async def test_get_available_dates(self, test_db):
        """Test available dates query."""
        memory = DailyConversationMemory()
        today = datetime.now().strftime("%Y-%m-%d")

        await memory.add_conversation(
            text="Test", role="user", session_id="test", date=today
        )

        dates = await memory.get_available_dates()
        assert today in dates
