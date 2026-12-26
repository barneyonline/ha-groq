"""Normalize provider source annotations without exposing arbitrary metadata."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import chain
from typing import Any
from urllib.parse import urlsplit

from .json_utils import JSON_EXECUTOR_THRESHOLD, estimated_json_size_exceeds

_INLINE_SOURCE_LIMIT = 256
_DIRECT_SOURCES = ("annotations", "citations")


def citation_metadata(
    payload: dict[str, Any], message: dict[str, Any]
) -> dict[str, Any]:
    """Select only citation fields, preserving assistant overrides."""
    return {
        key: value
        for key in (*_DIRECT_SOURCES, "executed_tools")
        if isinstance(value := message.get(key, payload.get(key)), list)
    }


def large_citation_metadata(metadata: dict[str, Any]) -> bool:
    """Bound inline work even when no candidate produces a unique URL."""
    count = len(metadata.get("executed_tools", ()))
    if count >= _INLINE_SOURCE_LIMIT:
        return True
    for group in _candidate_groups(metadata):
        count += len(group)
        if count >= _INLINE_SOURCE_LIMIT:
            return True
    return bool(metadata) and estimated_json_size_exceeds(
        metadata, JSON_EXECUTOR_THRESHOLD, use_encoded_upper_bound=True
    )


def _candidate_groups(message: dict[str, Any]) -> Iterator[list[Any]]:
    """Visit source lists in provider order without iterating their entries."""
    for key in _DIRECT_SOURCES:
        if isinstance(message.get(key), list):
            yield message[key]
    tools = message.get("executed_tools")
    if not isinstance(tools, list):
        return
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        results = tool.get("search_results")
        if isinstance(results, dict):
            results = results.get("results", [])
        if isinstance(results, list):
            yield results
        if isinstance(tool.get("browser_results"), list):
            yield tool["browser_results"]


def extract_citations(message: dict[str, Any]) -> list[dict[str, str]]:
    """Return unique HTTP source URLs from annotations, searches and browsing."""
    sources: list[dict[str, str]] = []
    seen: set[str] = set()
    for candidate in chain.from_iterable(_candidate_groups(message)):
        if isinstance(candidate, str):
            candidate = {"url": candidate}
        if not isinstance(candidate, dict):
            continue
        candidate = candidate.get("url_citation", candidate)
        if not isinstance(candidate, dict):
            continue
        url = candidate.get("url")
        if not isinstance(url, str) or len(url) > 4096 or url in seen:
            continue
        if any(c.isspace() for c in url):
            continue
        try:
            parsed = urlsplit(url)
            if (
                parsed.scheme not in {"https", "http"}
                or not parsed.hostname
                or parsed.username
                or parsed.password
            ):
                continue
        except ValueError:
            continue
        seen.add(url)
        title = candidate.get("title")
        sources.append(
            {"url": url, "title": title[:512] if isinstance(title, str) else ""}
        )
        if len(sources) == 50:
            break
    return sources
