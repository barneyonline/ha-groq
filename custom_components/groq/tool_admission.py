"""Limit active Home Assistant tools and avoid deadlocks between nested turns."""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from homeassistant.core import HomeAssistant
from homeassistant.util.hass_dict import HassKey

from .const import MAX_CONCURRENT_TOOL_CALLS, NESTED_TOOL_SLOT_TIMEOUT


class ToolCallSlots(asyncio.BoundedSemaphore):
    """Account-wide tool permits with a known capacity."""

    def __init__(self, capacity: int = MAX_CONCURRENT_TOOL_CALLS) -> None:
        super().__init__(capacity)
        self.capacity = capacity


@dataclass(eq=False, slots=True)
class _ToolPermit:
    """Share the lifetime and wait dependencies of a running tool."""

    slots: ToolCallSlots | None
    waiting_for: Counter[ToolCallSlots] = field(default_factory=Counter)


_ACTIVE_TOOL_PERMITS: ContextVar[tuple[_ToolPermit, ...]] = ContextVar(
    "groq_active_tool_permits", default=()
)
type _ToolPools = dict[ToolCallSlots, set[_ToolPermit]]
_TOOL_POOLS: HassKey[_ToolPools] = HassKey("groq_active_tool_pools")


def _pool_stays_blocked(pools: _ToolPools, requested: ToolCallSlots) -> bool:
    """Return whether a full pool lacks any path to a releasable permit."""
    # A pool with spare capacity or a granted waiter yet to run has a path
    # to progress. In a full pool, independently finishing holders can make
    # one slot available to every waiter in succession.
    blocked = {pool for pool, holders in pools.items() if len(holders) >= pool.capacity}
    while requested in blocked:
        releasable = {
            pool
            for pool in blocked
            if any(
                permit.waiting_for.keys().isdisjoint(blocked) for permit in pools[pool]
            )
        }
        if not releasable:
            return True
        blocked.difference_update(releasable)
    return False


async def _async_acquire_tool_slot(
    pools: _ToolPools, slots: ToolCallSlots, permits: tuple[_ToolPermit, ...]
) -> bool:
    active = tuple(permit for permit in permits if permit.slots is not None)
    if not active or not slots.locked():
        await slots.acquire()
        return True

    for permit in active:
        permit.waiting_for[slots] += 1
    try:
        if _pool_stays_blocked(pools, slots):
            return False
        # Queued HA scripts can hold permits while waiting on dependencies
        # outside this graph. Give those permits time to clear, then unblock
        # the nested turn so it can finish even when they cannot.
        async with asyncio.timeout(NESTED_TOOL_SLOT_TIMEOUT):
            await slots.acquire()
    except TimeoutError:
        return False
    finally:
        for permit in active:
            targets = permit.waiting_for
            targets[slots] -= 1
            if not targets[slots]:
                del targets[slots]
    return True


@asynccontextmanager
async def async_tool_slot(
    hass: HomeAssistant, slots: ToolCallSlots
) -> AsyncIterator[bool]:
    """Hold an account permit with bounded waiting for nested calls."""
    permits = _ACTIVE_TOOL_PERMITS.get()
    pools = hass.data.setdefault(_TOOL_POOLS, {})
    if not await _async_acquire_tool_slot(pools, slots, permits):
        yield False
        return
    permit = _ToolPermit(slots)
    holders = pools.setdefault(slots, set())
    holders.add(permit)
    token = _ACTIVE_TOOL_PERMITS.set((*permits, permit))
    try:
        yield True
    finally:
        permit.slots = None
        _ACTIVE_TOOL_PERMITS.reset(token)
        holders.remove(permit)
        if not holders:
            del pools[slots]
        slots.release()
