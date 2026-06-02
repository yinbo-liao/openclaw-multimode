# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

OpenClawAI Multimodal Skill — three core capabilities:
- **Speech-to-Text**: Whisper API (primary) / faster-whisper (local fallback)
- **Image OCR**: PaddleOCR (primary, local) → GPT-4o Vision → Tesseract (fallback chain)
- **Daily Conversation Summary**: GPT-4o-mini via LangChain with persistent SQLite storage

## Build & Development Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Initialize database
python scripts/init_db.py

# Pre-download PaddleOCR models (required before first OCR use)
python scripts/download_paddle_models.py --lang ch

# Check GPU availability for PaddleOCR
python scripts/check_gpu.py

# Run all tests
pytest tests/ -v

# Run single test file
pytest tests/test_ocr.py -v

# Run tests with coverage
pytest tests/ -v --cov=. --cov-report=term-missing

# TypeScript plugin build
npm install && npm run build
```

## Architecture

```
config/         Pydantic Settings, PaddleOCR config presets, JSON logging config
core/           Exceptions (11 types), security (path sanitization, APIKeyManager), middleware (CircuitBreaker, CorrelationContext, RateLimiter, retry wrapper, with_timeout, collect_health_checks)
tools/          OCR (PaddleOCR primary → GPT-4o → Tesseract fallback), Whisper (API + local), memory (daily summary with SQLite cache)
storage/        Async SQLAlchemy (DatabaseManager with ConversationRecord, DailySummary, OCRRequestRecord, TranscriptionRecord), optional FAISS/Chroma vector store
pipelines/      LangGraph StateGraph: validate_input → classify_intent → route(task) → format_output; supports health_check() and shutdown()
openclaw_plugin/ TypeScript index.ts → spawns Python bridge.py via stdin/stdout JSON; 300s timeout, 4-concurrent-process limit
scripts/        download_paddle_models.py (--lang, retry), check_gpu.py (--json), init_db.py (--drop, --seed)
tests/          5 test files (92 test cases) — conftest with autouse singleton reset, mock OpenAIClient, mock PaddleOCR, async test_db
```

## Key Patterns

- **Singleton engines**: `PaddleOCREngine.__new__`, `WhisperTranscriber` (global `_transcriber`), `OCRProcessor` (global `_ocr_processor`), `DailyConversationMemory` (global `_memory`) — all lazy-load heavy models
- **Async/await everywhere**: All I/O is non-blocking; CPU-bound work (PaddleOCR, Tesseract) runs in `ThreadPoolExecutor` or `loop.run_in_executor`
- **Fallback chain with circuit breakers**: PaddleOCR → GPT-4o → Tesseract, each provider has an independent `CircuitBreaker` that opens after `CIRCUIT_BREAKER_THRESHOLD` (default 5) consecutive failures, half-opens after `CIRCUIT_BREAKER_RECOVERY_SECONDS` (default 60s)
- **Structured JSON logging**: Every log line includes `correlation_id` from `ContextVar` for request tracing; use `CorrelationContext.ensure()` at entry points
- **Settings**: `get_settings()` is an `@lru_cache` singleton from `config.settings`; no env prefix (uses field names directly)
- **Database**: Async SQLAlchemy — call `await db_manager.initialize()` first, then `async with db_manager.get_session() as session:` for operations; uses `sqlite+aiosqlite://` by default

## Public API (Direct Usage)

When calling from Python without the pipeline, use these functions:

```python
# OCR
from tools.ocr_tool import extract_text_from_image, extract_text_with_metadata
result = await extract_text_from_image("scan.png", provider="paddleocr", lang="ch")
# Returns: {"text": "...", "provider": "paddleocr", "confidence": 0.95, ...}

# Transcription
from tools.whisper_tool import transcribe_audio
text = await transcribe_audio("meeting.mp3", language="en")

# Daily summary
from tools.memory_tool import summarize_daily, add_to_memory
await add_to_memory("Hello!", role="user", session_id="chat_1")
summary = await summarize_daily("2024-06-01", format_requirements="default")
# Returns JSON string of DailySummaryOutput

# Pipeline (orchestrates all three)
from pipelines.langgraph_pipeline import pipeline
result = await pipeline.run(task_type="ocr", file_path="scan.png", user_input="/ocr scan.png")
```

## Path Safety (CRITICAL)

All file paths from user input MUST be sanitized through `core.security.sanitize_file_path()` before any file I/O. This rejects:
- `..` traversal segments
- Null bytes
- Absolute paths outside allowed base directory
- Control characters

## Testing

- All tests use `pytest-asyncio` for `async def` tests
- `tests/conftest.py` provides: mock settings (in-memory SQLite, no API keys), mock PaddleOCR, mock OpenAI client, test DB fixtures
- Singleton reset between tests: conftest resets `PaddleOCREngine._instance`, `OCRProcessor._ocr_processor`, etc.
- External API calls must always be mocked in tests — use `AsyncMock` from `unittest.mock`
- Path traversal tests use OS-specific paths (Windows: `C:\Windows\...`, Unix: `/etc/passwd`)

## Security Model

- API keys stored as `pydantic.SecretStr` — never logged, never serialized to JSON
- Key rotation: `APIKeyManager` in `core.security` cycles through multiple keys round-robin
- Rate limiting: `RateLimiter` in `core.middleware` uses sliding window counter (default 60 req/min)
- Input sanitization: `sanitize_input()` strips null bytes and control chars, truncates to max length

## Health Check Protocol

Every module exposes an `async def health_check() -> dict` returning:
```json
{"status": "healthy|degraded|unhealthy", "checks": {...}, "correlation_id": "..."}
```

Top-level aggregator: `core.middleware.collect_health_checks(checks: dict)` takes `{name: async_callable}` and produces an aggregate result.

`bridge.py` handles `command == "health"` by calling `pipeline.health_check()` directly.

## Gotchas

- **PaddleOCR import is heavy** (~2GB model download) — always lazy-load via `_get_ocr()`, never at module top-level
- **`openai` is imported at module level** in `tools/ocr_tool.py` and `tools/whisper_tool.py` — the package must be installed even for PaddleOCR-only usage. If you need PaddleOCR without OpenAI, refactor those imports to be lazy
- `pip install paddleocr` may fail on Windows — run `scripts/download_paddle_models.py` first, ensure Visual C++ Redistributable installed
- **Database needs explicit init in async context**: `await db_manager.initialize()` before first use; the module-level `db_manager = DatabaseManager()` only creates the object, not the engine
- **Singleton reset in tests**: conftest's `autouse` fixture clears `PaddleOCREngine._instance`, `_ocr_processor`, `_transcriber`, and `db_manager` engine between tests — add new singletons to this fixture
- **Threading.RLock for key rotation**: The `APIKeyManager` uses `threading.RLock` because `get_key()` internally calls the `active_keys` property (which also acquires the lock) — do not replace with plain `Lock`
- TypeScript bridge has a 300s default timeout configurable via `config?.timeout`; max 4 concurrent Python processes
- `venv/` contains Python 3.11 — activate before running scripts
- When defining LangGraph nodes, state mutations must return new dict; never mutate in-place
- **loguru is NOT used** — all logging is stdlib `logging` with python-json-logger formatter configured in `config/logging_config.yaml`
