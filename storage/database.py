"""Async SQLAlchemy-based persistent storage for conversation memory.

Features:
- Fully async engine with connection pooling
- OCR and transcription request history tracking
- Health check and statistics
- Graceful shutdown support
"""

import logging
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Optional, List, Dict, Any

from sqlalchemy import (
    Column, Integer, String, Text, DateTime, Float, JSON, Index, Boolean, select, func,
)
from sqlalchemy.ext.asyncio import (
    create_async_engine,
    AsyncSession,
    async_sessionmaker,
    AsyncEngine,
)
from sqlalchemy.orm import declarative_base
from sqlalchemy.sql import text

from config.settings import get_settings
from core.exceptions import StorageError, ConfigurationError

logger = logging.getLogger(__name__)
settings = get_settings()
Base = declarative_base()


# === Models ===


class ConversationRecord(Base):
    """Stores individual conversation messages."""
    __tablename__ = "conversation_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    date = Column(String(10), nullable=False, index=True)
    timestamp = Column(DateTime, server_default=func.now(), nullable=False)
    role = Column(String(20), nullable=False)
    content = Column(Text, nullable=False)
    metadata_json = Column(JSON, default=dict)
    session_id = Column(String(64), nullable=False, index=True)

    __table_args__ = (
        Index("idx_date_session", "date", "session_id"),
        Index("idx_timestamp", "timestamp"),
    )


class DailySummary(Base):
    """Stores generated daily summaries."""
    __tablename__ = "daily_summaries"

    id = Column(Integer, primary_key=True, autoincrement=True)
    date = Column(String(10), nullable=False, unique=True, index=True)
    summary_text = Column(Text, nullable=False)
    format_type = Column(String(50), default="default")
    conversation_count = Column(Integer, default=0)
    generated_at = Column(DateTime, server_default=func.now())
    metadata_json = Column(JSON, default=dict)


class OCRRequestRecord(Base):
    """Tracks OCR requests for performance monitoring and debugging."""
    __tablename__ = "ocr_request_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    file_path_hash = Column(String(64), nullable=False, index=True)
    provider_used = Column(String(50), nullable=False)
    success = Column(Boolean, nullable=False, default=True)
    processing_time_ms = Column(Float, nullable=True)
    confidence_score = Column(Float, nullable=True)
    word_count = Column(Integer, default=0)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime, server_default=func.now(), index=True)

    __table_args__ = (
        Index("idx_provider_success", "provider_used", "success"),
    )


class TranscriptionRecord(Base):
    """Tracks transcription requests for performance monitoring."""
    __tablename__ = "transcription_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    file_path_hash = Column(String(64), nullable=False, index=True)
    mode_used = Column(String(20), nullable=False)
    success = Column(Boolean, nullable=False, default=True)
    processing_time_ms = Column(Float, nullable=True)
    word_count = Column(Integer, default=0)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime, server_default=func.now(), index=True)

    __table_args__ = (
        Index("idx_mode_success", "mode_used", "success"),
    )


# === Database Manager ===


class DatabaseManager:
    """Thread-safe async database manager with connection pooling.

    Usage:
        db_manager = DatabaseManager()
        async with db_manager.get_session() as session:
            ...
    """

    def __init__(self, database_url: Optional[str] = None):
        self.database_url = database_url or settings.database_url
        self.engine: Optional[AsyncEngine] = None
        self.async_session_factory = None

    async def initialize(self) -> None:
        """Create engine, session factory, and all tables."""
        if self.engine is not None:
            return

        try:
            self.engine = create_async_engine(
                self.database_url,
                pool_size=10,
                max_overflow=20,
                pool_pre_ping=True,
                pool_recycle=3600,
                echo=False,
            )

            self.async_session_factory = async_sessionmaker(
                self.engine,
                class_=AsyncSession,
                expire_on_commit=False,
            )

            # Create all tables
            async with self.engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)

            logger.info(
                f"Database initialized: {self.database_url.split('@')[-1] if '@' in self.database_url else self.database_url}"
            )

        except Exception as e:
            logger.error(f"Failed to initialize database: {e}")
            raise StorageError(f"Database initialization failed: {e}")

    @asynccontextmanager
    async def get_session(self):
        """Async context manager for database sessions.

        Usage:
            async with db_manager.get_session() as session:
                ...
        """
        if self.async_session_factory is None:
            await self.initialize()

        async with self.async_session_factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    async def add_conversation(
        self,
        date: str,
        role: str,
        content: str,
        session_id: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Add a conversation record."""
        async with self.get_session() as session:
            record = ConversationRecord(
                date=date,
                role=role,
                content=content,
                session_id=session_id,
                metadata_json=metadata or {},
            )
            session.add(record)
            await session.flush()
            record_id = record.id
        return record_id

    async def get_conversations_by_date(
        self,
        date: str,
        session_id: Optional[str] = None,
    ) -> List[ConversationRecord]:
        """Retrieve all conversations for a specific date."""
        async with self.get_session() as session:
            stmt = select(ConversationRecord).where(ConversationRecord.date == date)
            if session_id:
                stmt = stmt.where(ConversationRecord.session_id == session_id)
            stmt = stmt.order_by(ConversationRecord.timestamp)
            result = await session.execute(stmt)
            return list(result.scalars().all())

    async def save_summary(
        self,
        date: str,
        summary: str,
        format_type: str = "default",
        count: int = 0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Save or update a daily summary."""
        async with self.get_session() as session:
            stmt = select(DailySummary).where(DailySummary.date == date)
            result = await session.execute(stmt)
            existing = result.scalar_one_or_none()

            if existing:
                existing.summary_text = summary
                existing.format_type = format_type
                existing.conversation_count = count
                existing.generated_at = datetime.now()
                existing.metadata_json = metadata or {}
            else:
                summary_record = DailySummary(
                    date=date,
                    summary_text=summary,
                    format_type=format_type,
                    conversation_count=count,
                    metadata_json=metadata or {},
                )
                session.add(summary_record)

    async def get_summary(self, date: str) -> Optional[DailySummary]:
        """Retrieve a saved summary."""
        async with self.get_session() as session:
            stmt = select(DailySummary).where(DailySummary.date == date)
            result = await session.execute(stmt)
            return result.scalar_one_or_none()

    async def get_date_range(self) -> tuple:
        """Get the range of available conversation dates."""
        async with self.get_session() as session:
            min_result = await session.execute(select(func.min(ConversationRecord.date)))
            max_result = await session.execute(select(func.max(ConversationRecord.date)))
            return min_result.scalar(), max_result.scalar()

    async def record_ocr_request(
        self,
        file_path_hash: str,
        provider: str,
        success: bool,
        processing_time_ms: Optional[float] = None,
        confidence: Optional[float] = None,
        word_count: int = 0,
        error_message: Optional[str] = None,
    ) -> None:
        """Record an OCR request for monitoring."""
        async with self.get_session() as session:
            record = OCRRequestRecord(
                file_path_hash=file_path_hash,
                provider_used=provider,
                success=success,
                processing_time_ms=processing_time_ms,
                confidence_score=confidence,
                word_count=word_count,
                error_message=error_message,
            )
            session.add(record)

    async def record_transcription(
        self,
        file_path_hash: str,
        mode: str,
        success: bool,
        processing_time_ms: Optional[float] = None,
        word_count: int = 0,
        error_message: Optional[str] = None,
    ) -> None:
        """Record a transcription request for monitoring."""
        async with self.get_session() as session:
            record = TranscriptionRecord(
                file_path_hash=file_path_hash,
                mode_used=mode,
                success=success,
                processing_time_ms=processing_time_ms,
                word_count=word_count,
                error_message=error_message,
            )
            session.add(record)

    async def health_check(self) -> dict:
        """Check database health with a simple query."""
        try:
            async with self.get_session() as session:
                start = datetime.now()
                await session.execute(text("SELECT 1"))
                latency_ms = (datetime.now() - start).total_seconds() * 1000
                return {
                    "status": "healthy",
                    "latency_ms": round(latency_ms, 2),
                }
        except Exception as e:
            return {
                "status": "unhealthy",
                "error": str(e),
            }

    async def get_stats(self) -> dict:
        """Get database statistics."""
        try:
            async with self.get_session() as session:
                # Row counts
                conv_count = await session.execute(
                    select(func.count()).select_from(ConversationRecord)
                )
                summary_count = await session.execute(
                    select(func.count()).select_from(DailySummary)
                )
                ocr_count = await session.execute(
                    select(func.count()).select_from(OCRRequestRecord)
                )
                trans_count = await session.execute(
                    select(func.count()).select_from(TranscriptionRecord)
                )

                return {
                    "conversation_records": conv_count.scalar() or 0,
                    "daily_summaries": summary_count.scalar() or 0,
                    "ocr_requests": ocr_count.scalar() or 0,
                    "transcription_requests": trans_count.scalar() or 0,
                    "pool_size": self.engine.pool.size() if self.engine else 0,
                    "pool_checked_out": self.engine.pool.checkedout() if self.engine else 0,
                }
        except Exception as e:
            return {"error": str(e)}

    async def close(self) -> None:
        """Gracefully close database connections."""
        if self.engine:
            await self.engine.dispose()
            logger.info("Database connections closed")


# Global singleton instance
db_manager = DatabaseManager()
