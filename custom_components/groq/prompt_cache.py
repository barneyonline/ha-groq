"""Small in-memory response cache used by response services."""

from __future__ import annotations

import asyncio
import json
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from heapq import heappop, heappush
from time import monotonic
from typing import Any, cast

from homeassistant.core import HomeAssistant

from .async_utils import RequestFlight
from .json_utils import (
    JSON_EXECUTOR_THRESHOLD,
    copy_json_object,
    estimated_json_size_exceeds,
    minimum_json_size_exceeds,
)

MAX_PROMPT_CACHE_BYTES = 16 * 1024 * 1024
MAX_PROMPT_CACHE_ENTRY_BYTES = 1024 * 1024
MAX_PROMPT_CACHE_JOBS = 8


@dataclass(slots=True)
class PromptCacheEntry:
    """A cached service response."""

    value: bytes
    size_bytes: int
    expires_at: float | None


@dataclass(slots=True)
class _PromptFlight(RequestFlight[dict[str, Any]]):
    """Track whether a generated response needs independent copies."""

    shared: bool = False


class GroqPromptCache:
    """LRU cache for reusable service responses.

    This intentionally local cache avoids adding undocumented payload fields while
    providing reusable response caching for Home Assistant response services.
    """

    def __init__(
        self,
        max_size: int = 128,
        default_ttl: int | None = 300,
        *,
        max_bytes: int = MAX_PROMPT_CACHE_BYTES,
    ) -> None:
        self._max_size = max(0, max_size)
        self._default_ttl = default_ttl
        self._entries: OrderedDict[str, PromptCacheEntry] = OrderedDict()
        self._expiry_heap: list[tuple[float, str]] = []
        self._max_bytes = max(0, max_bytes)
        self._size_bytes = 0
        self._pending_writes: dict[str, object] = {}
        self._flights: dict[str, _PromptFlight] = {}
        self._job_slots = asyncio.Semaphore(MAX_PROMPT_CACHE_JOBS)
        self._closed = False

    @property
    def size_bytes(self) -> int:
        """Return retained serialized content bytes, including keys."""
        self._purge_expired()
        return self._size_bytes

    @property
    def size(self) -> int:
        """Return number of cached entries."""
        self._purge_expired()
        return len(self._entries)

    def get(self, key: str) -> dict[str, Any] | None:
        """Return a cached response by key."""
        entry = self._get_entry(key)
        if entry is None:
            return None
        self._entries.move_to_end(key)
        return cast(dict[str, Any], json.loads(entry.value))

    async def async_get(
        self, hass: HomeAssistant, key: str, *, wait_for_slot: bool = False
    ) -> dict[str, Any] | None:
        """Return an independent response, decoding large entries in the executor."""
        while (entry := self._get_entry(key)) is not None:
            if len(entry.value) < JSON_EXECUTOR_THRESHOLD:
                self._entries.move_to_end(key)
                return cast(dict[str, Any], json.loads(entry.value))
            if not await self._async_reserve_job_slot(wait_for_slot=wait_for_slot):
                return None
            # Clear, expiry, or another write may have retired this snapshot
            # while the caller waited for a worker.
            if self._get_entry(key) is not entry:
                self._job_slots.release()
                continue
            self._entries.move_to_end(key)
            job = self._submit_job(hass, json.loads, entry.value)
            return cast(dict[str, Any], await asyncio.shield(job))
        return None

    async def async_get_or_create(
        self,
        hass: HomeAssistant,
        key: str,
        generate: Callable[[], Awaitable[dict[str, Any]]],
        *,
        can_store: Callable[[], bool] | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Reuse a cached result or share one generation among overlapping callers."""
        while True:
            if self._closed or not self._max_size or not self._max_bytes:
                return await generate(), False
            if (
                cached := await self.async_get(hass, key, wait_for_slot=True)
            ) is not None:
                return cached, True
            if self._closed:
                return await generate(), False
            flight = self._flights.get(key)
            if flight is None or flight.task.done():
                task = asyncio.create_task(
                    self._async_generate_and_store(hass, key, generate, can_store),
                    eager_start=False,
                )
                flight = self._flights[key] = _PromptFlight(task)
                task.add_done_callback(lambda task: self._flight_finished(key, task))
                break
            if not flight.task.cancelling():
                flight.shared = True
                break
            await flight.async_wait_for_cleanup()

        response = await flight.async_wait()
        if flight.shared:
            if estimated_json_size_exceeds(
                response, JSON_EXECUTOR_THRESHOLD, use_encoded_upper_bound=True
            ):
                response = await self.async_run_job(hass, copy_json_object, response)
            else:
                response = copy_json_object(response)
        return response, False

    async def _async_generate_and_store(
        self,
        hass: HomeAssistant,
        key: str,
        generate: Callable[[], Awaitable[dict[str, Any]]],
        can_store: Callable[[], bool] | None,
    ) -> dict[str, Any]:
        response = await generate()
        flight = self._flights.get(key)
        if flight is not None and flight.task is asyncio.current_task():
            await self.async_set(
                hass, key, response, wait_for_slot=True, can_store=can_store
            )
        return response

    def _flight_finished(self, key: str, task: asyncio.Task[dict[str, Any]]) -> None:
        if not task.cancelled():
            task.exception()
        if (flight := self._flights.get(key)) is not None and flight.task is task:
            del self._flights[key]

    def _get_entry(self, key: str) -> PromptCacheEntry | None:
        """Look up the cached snapshot on the event loop."""
        self._purge_expired()
        return self._entries.get(key)

    def set(
        self,
        key: str,
        value: dict[str, Any],
        *,
        ttl: int | None = None,
    ) -> None:
        """Store a response in the cache."""
        if self._closed or self._max_size == 0 or self._max_bytes == 0:
            return
        encoded = self._encode_bounded(value)
        self._pending_writes.pop(key, None)
        self._store(key, encoded, ttl)

    async def async_set(
        self,
        hass: HomeAssistant,
        key: str,
        value: dict[str, Any],
        *,
        ttl: int | None = None,
        wait_for_slot: bool = False,
        can_store: Callable[[], bool] | None = None,
    ) -> None:
        """Encode large responses off-loop and commit to the current cache."""
        if (
            self._closed
            or self._max_size == 0
            or self._max_bytes == 0
            or (can_store is not None and not can_store())
        ):
            return
        self._pending_writes.pop(key, None)
        if any(
            isinstance(item, str) and len(item) > MAX_PROMPT_CACHE_ENTRY_BYTES
            for item in value.values()
        ):
            self._store(key, None, ttl)
            return
        if not estimated_json_size_exceeds(
            value, JSON_EXECUTOR_THRESHOLD, use_encoded_upper_bound=True
        ):
            self._store(key, self._encode(value), ttl)
            return
        write = self._pending_writes[key] = object()
        try:
            if not await self._async_reserve_job_slot(wait_for_slot=wait_for_slot):
                return
            if self._pending_writes.get(key) is not write:
                self._job_slots.release()
                return
            job = self._submit_job(hass, self._encode_bounded, value)
            encoded = await asyncio.shield(job)
        finally:
            newest = self._pending_writes.get(key) is write
            if newest:
                del self._pending_writes[key]
        if newest and (can_store is None or can_store()):
            self._store(key, encoded, ttl)

    async def async_run_job[InputT, ResultT](
        self, hass: HomeAssistant, work: Callable[[InputT], ResultT], value: InputT
    ) -> ResultT:
        """Wait for capacity when key hashing or response isolation is required."""
        await self._async_reserve_job_slot(wait_for_slot=True)
        return await asyncio.shield(self._submit_job(hass, work, value))

    async def _async_reserve_job_slot(self, *, wait_for_slot: bool) -> bool:
        """Reserve an executor slot, optionally bypassing a saturated cache."""
        if not wait_for_slot and self._job_slots.locked():
            return False
        await self._job_slots.acquire()
        return True

    def _submit_job[InputT, ResultT](
        self, hass: HomeAssistant, work: Callable[[InputT], ResultT], value: InputT
    ) -> asyncio.Future[ResultT]:
        """Transfer an acquired slot to the executor job until it settles."""
        try:
            job = asyncio.ensure_future(hass.async_add_executor_job(work, value))
        except BaseException:
            self._job_slots.release()
            raise
        job.add_done_callback(self._job_finished)
        return job

    def _job_finished(self, job: asyncio.Future[Any]) -> None:
        """Release admission only when the worker settles."""
        self._job_slots.release()
        if not job.cancelled():
            job.exception()

    @staticmethod
    def _encode(value: dict[str, Any]) -> bytes:
        return json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode()

    @classmethod
    def _encode_bounded(cls, value: dict[str, Any]) -> bytes | None:
        if minimum_json_size_exceeds(value, MAX_PROMPT_CACHE_ENTRY_BYTES):
            return None
        return cls._encode(value)

    def _store(self, key: str, encoded: bytes | None, ttl: int | None) -> None:
        self._purge_expired()
        self._remove(key)
        if encoded is None:
            return
        size_bytes = len(encoded) + len(key.encode())
        if size_bytes > min(self._max_bytes, MAX_PROMPT_CACHE_ENTRY_BYTES):
            return
        ttl_value = self._default_ttl if ttl is None else ttl
        now = monotonic()
        expires_at = None if ttl_value is None else now + int(ttl_value)
        self._entries[key] = PromptCacheEntry(
            value=encoded,
            size_bytes=size_bytes,
            expires_at=expires_at,
        )
        self._size_bytes += size_bytes
        if expires_at is not None:
            heappush(self._expiry_heap, (expires_at, key))
        self._entries.move_to_end(key)
        while len(self._entries) > self._max_size or self._size_bytes > self._max_bytes:
            self._remove(next(iter(self._entries)))
        self._compact_expiry_heap_if_needed()

    def clear(self) -> int:
        """Clear the cache and return the number of removed entries."""
        count = len(self._entries)
        self._entries.clear()
        self._expiry_heap.clear()
        self._size_bytes = 0
        self._pending_writes.clear()
        self._flights.clear()
        return count

    def close(self) -> None:
        """Release this entry's cache and discard pending writes."""
        self._closed = True
        self.clear()

    def _remove(self, key: str) -> None:
        """Remove an entry and its retained content accounting."""
        if (entry := self._entries.pop(key, None)) is not None:
            self._size_bytes -= entry.size_bytes

    def _purge_expired(self) -> None:
        """Remove expired entries."""
        now = monotonic()
        while self._expiry_heap and self._expiry_heap[0][0] <= now:
            expires_at, key = heappop(self._expiry_heap)
            entry = self._entries.get(key)
            if entry is not None and entry.expires_at == expires_at:
                self._remove(key)

    def _compact_expiry_heap_if_needed(self) -> None:
        """Rebuild expiry bookkeeping when stale heap entries accumulate."""
        if len(self._expiry_heap) <= max(64, len(self._entries) * 2):
            return
        self._expiry_heap = [
            (entry.expires_at, key)
            for key, entry in self._entries.items()
            if entry.expires_at is not None
        ]
        self._expiry_heap.sort()
