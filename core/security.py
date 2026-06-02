"""Security hardening: path sanitization, API key rotation, input sanitization.

CRITICAL: All user-provided file paths MUST be sanitized through
sanitize_file_path() before any file I/O operation.
"""

import hashlib
import threading
import time
from pathlib import Path
from typing import Optional, List

from pydantic import SecretStr

from config.settings import get_settings
from core.exceptions import PathTraversalError, AuthenticationError

settings = get_settings()


# === Path Sanitization ===


def sanitize_file_path(user_path: str, base_dir: Optional[Path] = None) -> Path:
    """Sanitize and validate a user-provided file path.

    Always rejects:
    - Empty paths
    - Paths with null bytes (CWE-158)
    - Paths with control characters
    - Paths with '..' segments (path traversal, CWE-22)

    If base_dir is provided, additionally rejects paths that resolve outside it.

    Args:
        user_path: The raw path string from user input
        base_dir: Optional allowed base directory. If None, only traversal/
                  injection checks are performed (no directory restriction).

    Returns:
        Resolved absolute Path

    Raises:
        PathTraversalError: If any security violation is detected
    """
    if not user_path or not user_path.strip():
        raise PathTraversalError("Empty file path")

    # Null byte injection (CWE-158)
    if "\0" in user_path:
        raise PathTraversalError("Null byte detected in file path")

    # Control characters (except common whitespace)
    for ch in user_path:
        code = ord(ch)
        if code < 32 and ch not in ("\t", "\n", "\r"):
            raise PathTraversalError(
                f"Control character U+{code:04X} detected in file path"
            )

    # Normalize path
    path = Path(user_path)

    # Reject if any component is exactly ".."
    for part in path.parts:
        if part == "..":
            raise PathTraversalError(f"Path traversal detected: {user_path}")

    # Resolve symlinks and absolute path
    try:
        resolved = path.resolve()
    except (OSError, RuntimeError) as e:
        raise PathTraversalError(f"Failed to resolve path: {e}")

    # Check against base directory (only if provided)
    if base_dir is not None:
        base = base_dir.resolve()
        try:
            resolved.relative_to(base)
        except ValueError:
            raise PathTraversalError(
                f"Path '{user_path}' resolves outside allowed directory"
            )

    return resolved


# === API Key Rotation ===


class APIKeyManager:
    """Thread-safe API key rotation manager.

    Features:
    - Round-robin key distribution
    - Temporary key removal on failure
    - Automatic recovery after cooldown period
    """

    def __init__(self, keys: List[SecretStr], cooldown_seconds: int = 60):
        if not keys:
            raise AuthenticationError("No API keys configured")
        self._keys = list(keys)
        self._failed_keys: dict[str, float] = {}  # key_hash -> failed_at timestamp
        self._lock = threading.RLock()  # Reentrant lock — get_key() calls active_keys internally
        self._index = 0
        self._cooldown = cooldown_seconds

    @property
    def active_keys(self) -> List[SecretStr]:
        """Keys not currently in the penalty box."""
        with self._lock:
            now = time.time()
            active = []
            for k in self._keys:
                h = _hash_key(k)
                if h not in self._failed_keys:
                    active.append(k)
                elif now - self._failed_keys[h] > self._cooldown:
                    del self._failed_keys[h]
                    active.append(k)
            return active

    def get_key(self) -> SecretStr:
        """Get the next key in rotation (round-robin)."""
        with self._lock:
            active = self.active_keys
            if not active:
                # All keys failed; recover all and retry
                self._failed_keys.clear()
                active = list(self._keys)

            result = active[self._index % len(active)]
            self._index = (self._index + 1) % len(active)
            return result

    def mark_key_failed(self, key: SecretStr) -> None:
        """Temporarily remove a key from rotation after failure."""
        with self._lock:
            h = _hash_key(key)
            self._failed_keys[h] = time.time()

    def recover_all(self) -> None:
        """Re-add all keys to rotation."""
        with self._lock:
            self._failed_keys.clear()


def _hash_key(key: SecretStr) -> str:
    """Hash a SecretStr for safe tracking (never log plain key)."""
    return hashlib.sha256(key.get_secret_value().encode()).hexdigest()[:16]


# Global key managers (lazy init)
_openai_key_manager: Optional[APIKeyManager] = None
_anthropic_key_manager: Optional[APIKeyManager] = None
_key_manager_lock = threading.Lock()


def get_openai_key() -> SecretStr:
    """Get next OpenAI key from rotation pool."""
    global _openai_key_manager
    with _key_manager_lock:
        if _openai_key_manager is None:
            keys = settings.all_openai_keys
            if not keys:
                raise AuthenticationError("No OpenAI API keys configured")
            _openai_key_manager = APIKeyManager(
                keys,
                cooldown_seconds=settings.circuit_breaker_recovery_seconds,
            )
        return _openai_key_manager.get_key()


def get_anthropic_key() -> SecretStr:
    """Get next Anthropic key from rotation pool."""
    global _anthropic_key_manager
    with _key_manager_lock:
        if _anthropic_key_manager is None:
            keys = settings.all_anthropic_keys
            if not keys:
                raise AuthenticationError("No Anthropic API keys configured")
            _anthropic_key_manager = APIKeyManager(
                keys,
                cooldown_seconds=settings.circuit_breaker_recovery_seconds,
            )
        return _anthropic_key_manager.get_key()


def mark_openai_key_failed(key: SecretStr) -> None:
    """Mark an OpenAI key as failed."""
    global _openai_key_manager
    if _openai_key_manager:
        _openai_key_manager.mark_key_failed(key)


# === Input Sanitization ===


def sanitize_input(text: str, max_length: Optional[int] = None) -> str:
    """Sanitize user text input.

    - Strips null bytes
    - Removes control characters (except common whitespace: tab, newline, carriage return)
    - Truncates to max_length

    Args:
        text: Raw user input
        max_length: Maximum allowed length (defaults to settings.max_input_length)

    Returns:
        Sanitized text string
    """
    if not text:
        return ""

    max_len = max_length if max_length is not None else settings.max_input_length

    # Remove null bytes
    text = text.replace("\0", "")

    # Remove control characters except whitespace
    sanitized = []
    for ch in text:
        code = ord(ch)
        if code < 32 and ch not in ("\t", "\n", "\r"):
            continue
        sanitized.append(ch)
    text = "".join(sanitized)

    # Truncate
    if len(text) > max_len:
        text = text[:max_len]

    return text


# === Content Validation ===


def validate_content_type(content_type: str, allowed: List[str]) -> bool:
    """Check if a content type is in the allowed list.

    Args:
        content_type: MIME type or file extension
        allowed: List of allowed types/extensions

    Returns:
        True if allowed
    """
    return content_type.lower().lstrip(".") in [a.lower().lstrip(".") for a in allowed]


def validate_session_id(session_id: str) -> str:
    """Validate and sanitize a session ID.

    Only allows: alphanumeric, dash, underscore. Max 64 chars.

    Args:
        session_id: Raw session identifier

    Returns:
        Sanitized session_id

    Raises:
        ValidationError: If session_id contains invalid characters
    """
    import re
    from core.exceptions import ValidationError

    if not session_id:
        return "default"

    if len(session_id) > 64:
        raise ValidationError("Session ID must be 64 characters or less")

    if not re.match(r'^[a-zA-Z0-9_-]+$', session_id):
        raise ValidationError(
            "Session ID contains invalid characters (allowed: alphanumeric, dash, underscore)"
        )

    return session_id
