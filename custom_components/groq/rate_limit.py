"""Rate-limit helpers shared across Groq features."""

from __future__ import annotations

import math
import re
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

from .errors import GroqRateLimitExceeded, safe_error_payload


@dataclass(frozen=True, slots=True)
class GroqRateLimitInfo:
    """Rate-limit metadata returned by Groq headers."""

    retry_after: str | None = None
    limit_requests: str | None = None
    limit_tokens: str | None = None
    remaining_requests: str | None = None
    remaining_tokens: str | None = None
    reset_requests: str | None = None
    reset_tokens: str | None = None
    limit_input_tokens: str | None = None
    remaining_input_tokens: str | None = None
    reset_input_tokens: str | None = None
    limit_output_tokens: str | None = None
    remaining_output_tokens: str | None = None
    reset_output_tokens: str | None = None

    @classmethod
    def from_headers(cls, headers: Mapping[str, str]) -> GroqRateLimitInfo:
        """Build rate-limit info from response headers."""
        lowered = {key.lower(): value for key, value in headers.items()}
        return cls(
            retry_after=lowered.get("retry-after"),
            limit_requests=lowered.get("x-ratelimit-limit-requests"),
            limit_tokens=lowered.get("x-ratelimit-limit-tokens"),
            remaining_requests=lowered.get("x-ratelimit-remaining-requests"),
            remaining_tokens=lowered.get("x-ratelimit-remaining-tokens"),
            reset_requests=lowered.get("x-ratelimit-reset-requests"),
            reset_tokens=lowered.get("x-ratelimit-reset-tokens"),
            limit_input_tokens=lowered.get("x-ratelimit-limit-input-tokens"),
            remaining_input_tokens=lowered.get("x-ratelimit-remaining-input-tokens"),
            reset_input_tokens=lowered.get("x-ratelimit-reset-input-tokens"),
            limit_output_tokens=lowered.get("x-ratelimit-limit-output-tokens"),
            remaining_output_tokens=lowered.get("x-ratelimit-remaining-output-tokens"),
            reset_output_tokens=lowered.get("x-ratelimit-reset-output-tokens"),
        )

    def as_dict(self) -> dict[str, str | None]:
        """Return a JSON-serializable representation."""
        return asdict(self)

    def error_message(self) -> str:
        """Return a user-facing rate-limit message."""
        details = []
        if self.retry_after:
            details.append(f"retry after {self.retry_after} seconds")
        if self.reset_requests:
            details.append(f"request window resets in {self.reset_requests}")
        if self.reset_tokens:
            details.append(f"token window resets in {self.reset_tokens}")
        suffix = f" ({'; '.join(details)})" if details else ""
        return f"Groq API rate limit exceeded{suffix}."


class GroqRateLimiter:
    """Shared rate-limit utility with optional per-service local guards."""

    def __init__(self) -> None:
        """Initialize tracked local guard state."""
        self._blocked_until: dict[str, float] = {}
        self._latest: GroqRateLimitInfo | None = None
        self._rejections: dict[str, int] = {}

    def record_rejection(self, payload: object) -> None:
        """Count only known dimensions. Never retain provider error text."""
        error = payload.get("error") if isinstance(payload, dict) else None
        details = ""
        if isinstance(error, dict):
            details = " ".join(
                value[:1024].lower().replace("_", " ")
                for key in ("code", "message")
                if isinstance(value := error.get(key), str)
            )
        dimension = "other"
        if re.search(r"\b(itpm|input tokens per minute)\b", details):
            dimension = "input_tokens_per_minute"
        elif re.search(r"\b(otpm|output tokens per minute)\b", details):
            dimension = "output_tokens_per_minute"
        self._rejections[dimension] = self._rejections.get(dimension, 0) + 1

    def diagnostics(self) -> dict[str, Any]:
        """Expose bounded counters and numeric quota metadata only."""
        latest = self._latest.as_dict() if self._latest else {}
        return {
            "rejections_since_setup": dict(self._rejections),
            "last_response_limits": {
                key: value
                for key, value in latest.items()
                if value
                and len(value) <= 32
                and (
                    _duration_seconds(value) is not None
                    if key.startswith("reset_") or key == "retry_after"
                    else re.fullmatch(r"[0-9]+", value)
                )
            },
        }

    @staticmethod
    def from_headers(headers: Mapping[str, str]) -> GroqRateLimitInfo:
        """Return rate-limit metadata from headers."""
        return GroqRateLimitInfo.from_headers(headers)

    @staticmethod
    def raise_for_headers(
        headers: Mapping[str, str], payload: dict[str, Any] | None = None
    ) -> None:
        """Raise a Groq rate-limit exception using response headers."""
        info = GroqRateLimitInfo.from_headers(headers)
        raise GroqRateLimitExceeded(
            info.error_message(),
            retry_after=info.retry_after,
            reset_requests=info.reset_requests,
            reset_tokens=info.reset_tokens,
            payload=safe_error_payload(payload),
        )

    def raise_if_blocked(self, guard_key: str | None) -> None:
        """Raise if the local guard has paused a service after rate-limit headers."""
        if not guard_key:
            return
        blocked_until = self._blocked_until.get(guard_key)
        if blocked_until is None:
            return
        now = time.monotonic()
        if blocked_until <= now:
            self._blocked_until.pop(guard_key, None)
            return
        retry_after = max(1, math.ceil(blocked_until - now))
        raise GroqRateLimitExceeded(
            "Groq free-tier guard blocked this service request before sending it: "
            f"retry after {retry_after} seconds.",
            retry_after=str(retry_after),
        )

    def update_from_headers(
        self,
        guard_key: str | None,
        headers: Mapping[str, str],
    ) -> None:
        """Update local guard state from Groq rate-limit headers for one service."""
        info = GroqRateLimitInfo.from_headers(headers)
        if any(key.lower().startswith("x-ratelimit-") for key in headers):
            self._latest = info
        if not guard_key:
            return
        delay = _guard_delay_seconds(info)
        if delay is None:
            return
        self._blocked_until[guard_key] = max(
            self._blocked_until.get(guard_key, 0), time.monotonic() + delay
        )


def _guard_delay_seconds(info: GroqRateLimitInfo) -> int | None:
    """Return a conservative pause duration from rate-limit metadata."""
    if (retry := _duration_seconds(info.retry_after)) is not None:
        return retry
    resets = [
        _duration_seconds(reset) or 60
        for remaining, reset in (
            (info.remaining_requests, info.reset_requests),
            (info.remaining_tokens, info.reset_tokens),
            (info.remaining_input_tokens, info.reset_input_tokens),
            (info.remaining_output_tokens, info.reset_output_tokens),
        )
        if remaining == "0"
    ]
    return max(resets) if resets else None


def _duration_seconds(value: str | None) -> int | None:
    """Parse finite seconds or complete Groq compound duration headers."""
    if not value:
        return None
    duration = value.strip().lower()
    try:
        seconds = float(duration)
    except ValueError:
        parts = re.findall(r"(\d+(?:\.\d+)?)(ms|s|m|h)", duration)
        if not parts or "".join(amount + unit for amount, unit in parts) != duration:
            return None
        multipliers = {"ms": 0.001, "s": 1, "m": 60, "h": 3600}
        seconds = sum(float(amount) * multipliers[unit] for amount, unit in parts)
    if not math.isfinite(seconds) or seconds < 0:
        return None
    return max(1, math.ceil(seconds))
