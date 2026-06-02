"""Custom exception hierarchy for the multimodal skill.

Includes security-specific exceptions for path traversal, circuit breaker,
timeout, and authentication failures. All exceptions support an optional
correlation_id for request tracing.
"""

from typing import Optional


class OpenClawSkillError(Exception):
    """Base exception for all skill errors."""

    def __init__(self, message: str, correlation_id: Optional[str] = None):
        super().__init__(message)
        self.correlation_id = correlation_id


class ValidationError(OpenClawSkillError):
    """Input validation failed."""
    pass


class FileTooLargeError(ValidationError):
    """Uploaded file exceeds size limit."""
    pass


class UnsupportedFormatError(ValidationError):
    """File format not supported."""
    pass


class PathTraversalError(ValidationError):
    """Detected path traversal attempt in file path."""
    pass


class TranscriptionError(OpenClawSkillError):
    """Speech-to-text processing failed."""
    pass


class OCRError(OpenClawSkillError):
    """OCR processing failed."""
    pass


class SummaryError(OpenClawSkillError):
    """Daily summary generation failed."""
    pass


class StorageError(OpenClawSkillError):
    """Database/storage operation failed."""
    pass


class RateLimitError(OpenClawSkillError):
    """Rate limit exceeded."""
    pass


class CircuitBreakerOpenError(OpenClawSkillError):
    """Circuit breaker is open; request blocked."""
    pass


class TimeoutError(OpenClawSkillError):
    """Request exceeded maximum allowed time."""
    pass


class AuthenticationError(OpenClawSkillError):
    """API authentication failed."""
    pass


class ConfigurationError(OpenClawSkillError):
    """System misconfiguration detected."""
    pass
