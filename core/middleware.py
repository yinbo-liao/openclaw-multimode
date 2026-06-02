"""Resilience middleware: retry, circuit breaker, timeout, correlation IDs, rate limiting.

All components integrate with the structured JSON logging system via correlation IDs.
"""

import asyncio
import contextvars
import logging
import time
import uuid
from functools import wraps
from typing import Optional, Callable, Any, Type, Tuple

from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
    before_sleep_log,
)

from config.settings import get_settings
from core.exceptions import (
    CircuitBreakerOpenError,
    TimeoutError as AppTimeoutError,
    RateLimitError,
)

logger = logging.getLogger(__name__)
settings = get_settings()

# === Correlation ID ===

_correlation_id_ctx: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "correlation_id", default=None
)


class CorrelationContext:
    """Context manager for correlation ID propagation across async tasks."""

    @staticmethod
    def get() -> Optional[str]:
        """Get the current correlation ID."""
        return _correlation_id_ctx.get()

    @staticmethod
    def set(correlation_id: str) -> None:
        """Set the correlation ID for the current async context."""
        _correlation_id_ctx.set(correlation_id)

    @staticmethod
    def generate() -> str:
        """Generate a new correlation ID."""
        cid = str(uuid.uuid4())[:12]
        _correlation_id_ctx.set(cid)
        return cid

    @staticmethod
    def ensure() -> str:
        """Get existing correlation ID or generate a new one."""
        cid = _correlation_id_ctx.get()
        if cid is None:
            cid = CorrelationContext.generate()
        return cid


def with_correlation_id(func):
    """Decorator that ensures a correlation ID exists for the call."""

    @wraps(func)
    async def wrapper(*args, **kwargs):
        CorrelationContext.ensure()
        return await func(*args, **kwargs)

    return wrapper


# === Circuit Breaker ===

from enum import Enum


class CircuitState(Enum):
    CLOSED = "closed"  # Normal operation
    OPEN = "open"  # Blocking requests
    HALF_OPEN = "half_open"  # Testing if service recovered


class CircuitBreaker:
    """Circuit breaker pattern for graceful failure handling.

    States:
        CLOSED → (threshold exceeded) → OPEN
        OPEN → (recovery_time passed) → HALF_OPEN
        HALF_OPEN → (success) → CLOSED
        HALF_OPEN → (failure) → OPEN
    """

    def __init__(
        self,
        name: str,
        threshold: Optional[int] = None,
        recovery_seconds: Optional[int] = None,
    ):
        self.name = name
        self.threshold = threshold or settings.circuit_breaker_threshold
        self.recovery_seconds = (
            recovery_seconds or settings.circuit_breaker_recovery_seconds
        )
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._last_failure_time: float = 0.0
        self._last_success_time: float = 0.0

    @property
    def state(self) -> CircuitState:
        """Current circuit state (auto-transitions from OPEN to HALF_OPEN)."""
        if (
            self._state == CircuitState.OPEN
            and time.time() - self._last_failure_time > self.recovery_seconds
        ):
            self._state = CircuitState.HALF_OPEN
            logger.info(
                f"Circuit '{self.name}' transitioning OPEN → HALF_OPEN",
                extra={"circuit": self.name, "state": "half_open", "correlation_id": CorrelationContext.get()},
            )
        return self._state

    def record_success(self) -> None:
        """Record a successful call."""
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._last_success_time = time.time()

    def record_failure(self) -> None:
        """Record a failed call."""
        self._failure_count += 1
        self._last_failure_time = time.time()

        if self._failure_count >= self.threshold and self._state != CircuitState.OPEN:
            self._state = CircuitState.OPEN
            logger.warning(
                f"Circuit '{self.name}' OPEN after {self._failure_count} failures",
                extra={"circuit": self.name, "state": "open", "failures": self._failure_count, "correlation_id": CorrelationContext.get()},
            )

    async def call(self, fn: Callable[..., Any], *args, **kwargs) -> Any:
        """Execute a call through the circuit breaker.

        Args:
            fn: Async callable to execute
            *args, **kwargs: Arguments to pass to fn

        Returns:
            Result from fn

        Raises:
            CircuitBreakerOpenError: If circuit is OPEN
            Original exception: If fn fails and circuit is CLOSED or HALF_OPEN
        """
        if self.state == CircuitState.OPEN:
            raise CircuitBreakerOpenError(
                f"Circuit '{self.name}' is OPEN — blocking request"
            )

        try:
            result = await fn(*args, **kwargs)
            self.record_success()
            return result
        except Exception:
            self.record_failure()
            raise


# === Retry Handler ===


def build_retry_decorator(
    max_attempts: Optional[int] = None,
    backoff_base: Optional[float] = None,
    retryable_exceptions: Tuple[Type[Exception], ...] = (Exception,),
):
    """Build a tenacity retry decorator with exponential backoff.

    Args:
        max_attempts: Max retry attempts (defaults to settings.retry_max_attempts)
        backoff_base: Exponential backoff multiplier (defaults to settings.retry_backoff_base)
        retryable_exceptions: Exception types to retry on

    Returns:
        Configured tenacity retry decorator
    """
    attempts = max_attempts or settings.retry_max_attempts
    base = backoff_base or settings.retry_backoff_base

    return retry(
        stop=stop_after_attempt(attempts),
        wait=wait_exponential(multiplier=base, min=1, max=60),
        retry=retry_if_exception_type(retryable_exceptions),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )


# === Timeout Wrapper ===


async def with_timeout(
    coro,
    timeout_seconds: Optional[int] = None,
    error_message: str = "Request timed out",
):
    """Execute a coroutine with a timeout.

    Args:
        coro: The coroutine to execute
        timeout_seconds: Timeout in seconds (defaults to settings.request_timeout_seconds)
        error_message: Error message for TimeoutError

    Returns:
        Result from the coroutine

    Raises:
        TimeoutError: If the coroutine exceeds the timeout
    """
    t = timeout_seconds or settings.request_timeout_seconds
    try:
        return await asyncio.wait_for(coro, timeout=t)
    except asyncio.TimeoutError:
        cid = CorrelationContext.get()
        logger.error(f"{error_message} after {t}s", extra={"correlation_id": cid})
        raise AppTimeoutError(error_message)


# === Rate Limiter ===


class RateLimiter:
    """Sliding-window rate limiter using token bucket algorithm.

    Thread-safe via asyncio.Lock.
    """

    def __init__(
        self,
        max_requests_per_minute: Optional[int] = None,
        burst_size: Optional[int] = None,
    ):
        self.rate = max_requests_per_minute or settings.rate_limit_requests_per_minute
        self.burst = burst_size or settings.rate_limit_burst_size
        self._tokens = float(self.burst)
        self._max_tokens = float(self.burst)
        self._last_refill = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self) -> bool:
        """Try to acquire a token. Returns True if allowed, False if rate limited."""
        async with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_refill

            # Refill tokens
            refill = elapsed * (self.rate / 60.0)
            self._tokens = min(self._max_tokens, self._tokens + refill)
            self._last_refill = now

            if self._tokens >= 1.0:
                self._tokens -= 1.0
                return True
            return False

    async def check(self) -> None:
        """Check rate limit; raises RateLimitError if exceeded."""
        if not await self.acquire():
            raise RateLimitError(f"Rate limit exceeded ({self.rate} req/min)")


# Global rate limiter instance
_rate_limiter = RateLimiter()


def get_rate_limiter() -> RateLimiter:
    """Get the global rate limiter instance."""
    return _rate_limiter


# === Health Check ===


async def collect_health_checks(checks: dict) -> dict:
    """Collect health check results from multiple modules.

    Args:
        checks: Dict mapping module name to async health check callable

    Returns:
        Dict with status, checks details, and uptime
    """
    results = {}
    overall = "healthy"

    for name, check_fn in checks.items():
        try:
            result = await check_fn()
            results[name] = result
            if result.get("status") == "unhealthy":
                overall = "unhealthy"
            elif result.get("status") == "degraded" and overall == "healthy":
                overall = "degraded"
        except Exception as e:
            results[name] = {"status": "unhealthy", "error": str(e)}
            overall = "unhealthy"

    return {
        "status": overall,
        "checks": results,
        "correlation_id": CorrelationContext.ensure(),
    }
