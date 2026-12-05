"""Estimate JSON encoding work before choosing an execution context."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from copy import deepcopy
from typing import Any, cast

JSON_EXECUTOR_THRESHOLD = 64 * 1024
_STRING_CHUNK_CHARS = 16 * 1024
_ESCAPED_ASCII = re.compile(r'["\\\x00-\x1f]')


def copy_json_object(value: dict[str, Any]) -> dict[str, Any]:
    """Copy a JSON object, including nesting deeper than deepcopy supports."""
    try:
        return deepcopy(value)
    except RecursionError:
        return cast(dict[str, Any], json.loads(json.dumps(value)))


def compact_json_utf8_size(value: Any, *, limit: int | None) -> int:
    """Count compact JSON bytes, stopping once a lower bound exceeds the limit."""
    if isinstance(value, str):
        minimum = len(value) + 2
        if limit is not None and minimum > limit:
            return minimum
        if len(value) <= _STRING_CHUNK_CHARS:
            if value.isascii() and not _ESCAPED_ASCII.search(value):
                return minimum
            return _scalar_json_utf8_size(value)

        size = 2  # String delimiters count only once.
        for start in range(0, len(value), _STRING_CHUNK_CHARS):
            size += (
                _scalar_json_utf8_size(value[start : start + _STRING_CHUNK_CHARS]) - 2
            )
            if limit is not None and size > limit:
                break
        return size

    parts: Iterable[Any]
    if isinstance(value, dict):
        size = 2 + max(0, len(value) - 1) + len(value)  # Braces, commas, colons.
        parts = _json_object_parts(value)
    elif isinstance(value, (list, tuple)):
        size = 2 + max(0, len(value) - 1)
        parts = value
    else:
        return _scalar_json_utf8_size(value)

    if limit is not None and size > limit:
        return size
    for part in parts:
        size += compact_json_utf8_size(
            part, limit=None if limit is None else limit - size
        )
        if limit is not None and size > limit:
            break
    return size


def _scalar_json_utf8_size(value: Any) -> int:
    if value is None or value is True:
        return 4
    if value is False:
        return 5
    return len(json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode())


def _json_object_parts(value: dict[Any, Any]) -> Iterator[Any]:
    """Yield object keys as strings and values in serialization order."""
    for key, item in value.items():
        if isinstance(key, str):
            yield key
        elif key is None or isinstance(key, (int, float)):
            yield json.dumps(key)
        else:
            raise TypeError("JSON object key must be a string, number, or null")
        yield item


def estimated_json_size_exceeds(
    payload: dict[str, Any], limit: int, *, use_encoded_upper_bound: bool = False
) -> bool:
    """Check the size threshold without encoding strings or copying containers.

    The conservative estimate accounts for escaping, numeric rendering and
    string conversion of values that JSON cannot encode directly.
    """
    return _json_size_reaches(
        payload,
        limit,
        non_string_cost=8,
        use_encoded_upper_bound=use_encoded_upper_bound,
    )


def minimum_json_size_exceeds(payload: dict[str, Any], limit: int) -> bool:
    """Reject only JSON whose unescaped character count already exceeds a limit."""
    return _json_size_reaches(payload, limit + 1, non_string_cost=1)


def large_json_structure(payload: dict[str, Any]) -> bool:
    """Detect dense payloads without sizing strings or walking the entire tree."""
    return _json_size_reaches(
        payload, 16 * 1024, non_string_cost=8, measure_string_contents=False
    )


def _json_size_reaches(
    payload: dict[str, Any],
    limit: int,
    *,
    non_string_cost: int,
    use_encoded_upper_bound: bool = False,
    measure_string_contents: bool = True,
) -> bool:
    remaining = limit
    # A string can be followed by a comma in addition to its two quotes.
    string_overhead = 3 if use_encoded_upper_bound else 2
    pending: list[Iterator[Any]] = [iter((payload,))]
    while pending:
        for value in pending[-1]:
            if isinstance(value, str):
                escapes = (
                    (6 if value.isascii() else 12) if use_encoded_upper_bound else 1
                )
                remaining -= string_overhead
                if measure_string_contents:
                    remaining -= len(value) * escapes
            else:
                remaining -= non_string_cost
                if use_encoded_upper_bound:
                    if isinstance(value, int):
                        remaining -= (value.bit_length() + 2) // 3
                    elif isinstance(value, float):
                        remaining -= 24
                    elif value is not None and not isinstance(
                        value, (dict, list, tuple)
                    ):
                        return True
            if remaining <= 0:
                return True
            if isinstance(value, (dict, list, tuple)):
                pending.append(
                    iter(value.items() if isinstance(value, dict) else value)
                )
                break
        else:
            pending.pop()
    return False
