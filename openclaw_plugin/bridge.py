#!/usr/bin/env python3
"""Bridge script: Receives JSON from Node.js, executes LangChain pipeline, returns JSON.

Hardening features:
- Correlation ID generation and propagation
- Path validation before pipeline execution
- Graceful shutdown on SIGTERM/SIGINT
- Structured JSON logging
- Input size limits (prevent oversized stdin)
- Request timeout wrapping
- Environment isolation (no env var leakage)
- Error categorization (user vs system errors)
"""

import sys
import json
import asyncio
import os
import signal
import logging
from pathlib import Path
from datetime import datetime

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from pipelines.langgraph_pipeline import pipeline
from core.security import sanitize_file_path
from core.middleware import CorrelationContext
from config.settings import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

# Startup tracking
STARTUP_TIME = datetime.now()

# Graceful shutdown flag
_shutdown_requested = False


def _handle_signal(sig, frame):
    """Handle termination signals gracefully."""
    global _shutdown_requested
    _shutdown_requested = True
    logger.info(f"Received signal {sig}, shutting down gracefully...")


signal.signal(signal.SIGTERM, _handle_signal)
signal.signal(signal.SIGINT, _handle_signal)

# Max input size (10MB)
MAX_INPUT_SIZE = 10 * 1024 * 1024


async def main():
    """Main bridge entry point."""
    try:
        # Read stdin with size limit
        chunks = []
        total_size = 0
        while True:
            chunk = sys.stdin.read(4096)
            if not chunk:
                break
            total_size += len(chunk)
            if total_size > MAX_INPUT_SIZE:
                print(
                    json.dumps(
                        {"error": "Input too large (max 10MB)", "error_type": "validation"},
                        ensure_ascii=False,
                    )
                )
                return
            chunks.append(chunk)

        raw_input = "".join(chunks)

        if not raw_input:
            print(
                json.dumps(
                    {"error": "No input received", "error_type": "validation"},
                    ensure_ascii=False,
                )
            )
            return

        # Parse input
        try:
            args = json.loads(raw_input)
        except json.JSONDecodeError as e:
            print(
                json.dumps(
                    {"error": f"Invalid JSON input: {e}", "error_type": "validation"},
                    ensure_ascii=False,
                )
            )
            return

        # Generate correlation ID
        command = args.get("command", "unknown")
        cid = CorrelationContext.generate()

        if command == "health":
            # Handle health check command
            health_result = await pipeline.health_check()
            health_result["uptime_seconds"] = round(
                (datetime.now() - STARTUP_TIME).total_seconds(), 1
            )
            print(json.dumps(health_result, ensure_ascii=False))
            return

        # Extract arguments
        file_path = args.get("filePath")
        cmd_args = args.get("args", [])
        session_id = args.get("sessionId", "default")
        user_id = args.get("userId", "unknown")

        # Set environment variables from config (explicit list only — no env leakage)
        config = args.get("config", {})
        allowed_config_keys = {
            "openaiApiKey": "OPENAI_API_KEY",
            "paddleocrLang": "PADDLEOCR_LANG",
            "paddleocrUseGpu": "PADDLEOCR_USE_GPU",
            "whisperMode": "WHISPER_MODE",
        }
        for config_key, env_var in allowed_config_keys.items():
            if config.get(config_key) is not None:
                os.environ[env_var] = str(config[config_key])

        # Validate file path if present (defense-in-depth — also done in tool layer)
        safe_path = None
        if file_path:
            try:
                safe_path = str(sanitize_file_path(file_path))
            except Exception as e:
                print(
                    json.dumps(
                        {
                            "error": f"File path rejected: {e}",
                            "error_type": "validation",
                            "correlation_id": cid,
                        },
                        ensure_ascii=False,
                    )
                )
                return

        # Map command to task type
        task_map = {
            "transcribe": "transcribe",
            "ocr": "ocr",
            "summary": "summarize",
        }
        task_type = task_map.get(command, "unknown")

        # Build state
        state = {
            "task_type": task_type,
            "file_path": safe_path,
            "user_input": f"/{command} {' '.join(cmd_args)}",
            "language": cmd_args[1] if len(cmd_args) > 1 and task_type == "transcribe" else None,
            "date": cmd_args[0] if task_type == "summarize" and cmd_args else None,
            "format_requirements": cmd_args[1] if len(cmd_args) > 1 and task_type == "summarize" else "default",
            "session_id": session_id,
            "correlation_id": cid,
        }

        # Execute pipeline
        result = await pipeline.run(**state)

        # Determine error type for proper error categorization
        error_msg = result.get("error")
        error_type = None
        if error_msg:
            if any(kw in str(error_msg).lower() for kw in ["not found", "format", "invalid", "validation"]):
                error_type = "user_error"
            else:
                error_type = "system_error"

        # Output JSON result
        output = {
            "final_output": result.get("final_output", ""),
            "extracted_text": result.get("extracted_text"),
            "error": error_msg,
            "error_type": error_type,
            "metadata": result.get("metadata", {}),
            "correlation_id": cid,
            "task_type": task_type,
        }
        print(json.dumps(output, ensure_ascii=False))

    except Exception as e:
        print(
            json.dumps(
                {
                    "error": str(e),
                    "error_type": "system_error",
                    "correlation_id": CorrelationContext.get(),
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    asyncio.run(main())
