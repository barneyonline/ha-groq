"""Offline regressions for bounded processing, attempt accounting and ownership."""

import asyncio
from contextlib import aclosing
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from threading import get_ident
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiohttp
import pytest
from homeassistant.components.conversation import (
    AssistantContent,
    ChatLog,
    SystemContent,
    ToolResultContent,
    UserContent,
)
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm
from pytest_homeassistant.common import MockConfigEntry

from custom_components.groq import api, audio_files, chat, runtime, text_generation, tts
from custom_components.groq.api import (
    GroqApiClient,
    SpeechRequest,
    StructuredGenerationRequest,
    TextGenerationRequest,
)
from custom_components.groq.chat import (
    ChatHistoryCache,
    _assistant_native,
    _async_chat_log_messages,
    _result_tool_calls,
)
from custom_components.groq.conversation import GroqConversationEntity
from custom_components.groq.errors import GroqApiError, GroqRateLimitExceeded
from custom_components.groq.json_utils import copy_json_object
from custom_components.groq.model_registry import GroqModel, GroqModelRegistry
from custom_components.groq.prompt_cache import GroqPromptCache
from custom_components.groq.services import _async_cache_key
from custom_components.groq.streaming import ChatStream
from custom_components.groq.text_generation import (
    async_request_context_window_error,
)

from .test_transport_architecture import Hass, Response, Session


@pytest.mark.asyncio
@pytest.mark.parametrize(("text_size", "depth"), [(1, 0), (70_000, 0), (1, 600)])
async def test_shared_prompt_result_survives_one_waiter_cancelling(
    hass, text_size, depth
):
    cache = GroqPromptCache()
    started, release = asyncio.Event(), asyncio.Event()
    data = {"data": {"value": 1, "text": "x" * text_size}}
    if depth:
        data["data"]["nested"] = json.loads("[" * depth + "0" + "]" * depth)

    async def generate():
        started.set()
        await release.wait()
        return data

    response = AsyncMock(side_effect=generate)
    first = asyncio.create_task(cache.async_get_or_create(hass, "key", response))
    async with asyncio.timeout(3):
        await started.wait()
        followers = [
            asyncio.create_task(cache.async_get_or_create(hass, "key", response))
            for _ in range(2)
        ]
        await asyncio.sleep(0)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert all(not follower.done() for follower in followers)
        release.set()
        (left, left_cached), (right, right_cached) = await asyncio.gather(*followers)
    response.assert_awaited_once()
    assert not left_cached and not right_cached
    left["data"]["value"] = 2
    assert json.dumps(right) == json.dumps(data)
    warm, hit = await cache.async_get_or_create(hass, "key", response)
    assert hit and json.dumps(warm) == json.dumps(right)


@pytest.mark.asyncio
async def test_shared_prompt_response_copies_obey_cache_executor_limit(
    hass, monkeypatch
):
    cache = GroqPromptCache()
    generating, release_generation = asyncio.Event(), asyncio.Event()
    copying, release_copies = asyncio.Event(), asyncio.Event()
    copied = 0

    async def generate():
        generating.set()
        await release_generation.wait()
        return {"data": [0] * 50_000}

    async def executor(job, value):
        nonlocal copied
        if job is copy_json_object:
            copied += 1
            if copied == 8:
                copying.set()
            await release_copies.wait()
        return job(value)

    monkeypatch.setattr(hass, "async_add_executor_job", executor)
    response = AsyncMock(side_effect=generate)
    callers = [
        asyncio.create_task(cache.async_get_or_create(hass, "key", response))
        for _ in range(16)
    ]
    try:
        async with asyncio.timeout(3):
            await generating.wait()
            release_generation.set()
            await copying.wait()
            await asyncio.sleep(0)
            assert copied == 8
            response.assert_awaited_once()
            release_copies.set()
            values = await asyncio.gather(*callers)
        assert copied == len(callers)
        assert len({id(value["data"]) for value, _ in values}) == len(callers)
    finally:
        release_generation.set()
        release_copies.set()
        for caller in callers:
            if not caller.done() and not caller.cancelling():
                caller.cancel()
        await asyncio.gather(*callers, return_exceptions=True)


@pytest.mark.asyncio
async def test_cold_flight_waits_to_cache_while_other_calls_hash(hass, monkeypatch):
    cache = GroqPromptCache()
    request_fields = {"prompt": "x" * 70_000}
    response = {"text": "y" * 70_000}
    hashes_full, final_hash = asyncio.Event(), asyncio.Event()
    first_hash, remaining_hashes = asyncio.Event(), asyncio.Event()
    generating, release_generation = asyncio.Event(), asyncio.Event()
    hash_count = 0

    async def executor(job, value):
        nonlocal hash_count
        if value is request_fields:
            hash_count += 1
            if hash_count == 8:
                hashes_full.set()
            elif hash_count == 9:
                final_hash.set()
            await (first_hash if hash_count == 1 else remaining_hashes).wait()
        return job(value)

    async def generate():
        generating.set()
        await release_generation.wait()
        return response

    provider = AsyncMock(side_effect=generate)

    async def call():
        key = await _async_cache_key(hass, cache, "text", request_fields)
        return await cache.async_get_or_create(hass, key, provider)

    monkeypatch.setattr(hass, "async_add_executor_job", executor)
    callers = [asyncio.create_task(call()) for _ in range(9)]
    try:
        async with asyncio.timeout(3):
            await hashes_full.wait()
            first_hash.set()
            await final_hash.wait()
            await generating.wait()
            release_generation.set()
            while not cache._pending_writes and not callers[0].done():
                await asyncio.sleep(0)
            assert not callers[0].done()
            remaining_hashes.set()
            results = await asyncio.gather(*callers)
            provider.assert_awaited_once()
            assert cache.size == 1
            assert await call() == (response, True)
        assert all(result == response for result, _ in results)
        provider.assert_awaited_once()
    finally:
        first_hash.set()
        remaining_hashes.set()
        release_generation.set()
        for caller in callers:
            if not caller.done() and not caller.cancelling():
                caller.cancel()
        await asyncio.gather(*callers, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["clear", "close", "replace", "expire", "evict"])
async def test_queued_cache_read_revalidates_entry_at_executor_admission(
    hass, monkeypatch, change
):
    clock = 10.0
    monkeypatch.setattr("custom_components.groq.prompt_cache.monotonic", lambda: clock)
    cache = GroqPromptCache(max_size=1, default_ttl=1)
    old_value, new_value = {"text": "x" * 70_000}, {"text": "y" * 70_000}
    cache.set("key", old_value)
    filled, release = asyncio.Event(), asyncio.Event()
    blockers_running = 0
    decoded = []
    blocker_value = object()

    async def executor(job, value):
        nonlocal blockers_running
        if value is blocker_value:
            blockers_running += 1
            if blockers_running == 8:
                filled.set()
            await release.wait()
            return None
        result = job(value)
        if job is json.loads:
            decoded.append(result)
        return result

    monkeypatch.setattr(hass, "async_add_executor_job", executor)
    blockers = [
        asyncio.create_task(cache.async_run_job(hass, id, blocker_value))
        for _ in range(8)
    ]
    callers = []
    provider = AsyncMock(return_value={"text": "from provider"})
    try:
        async with asyncio.timeout(3):
            await filled.wait()
            reader = asyncio.create_task(
                cache.async_get_or_create(hass, "key", provider)
            )
            callers.append(reader)
            if change in ("clear", "close"):
                callers.append(
                    asyncio.create_task(
                        cache.async_set(hass, "retired", old_value, wait_for_slot=True)
                    )
                )
            await asyncio.sleep(0)
            assert not reader.done()
            if change == "clear":
                cache.clear()
            elif change == "close":
                cache.close()
            elif change == "replace":
                cache.set("key", new_value)
            elif change == "expire":
                clock = 12.0
            else:
                cache.set("different", {"text": "evicts old value"})
            release.set()
            if change == "replace":
                assert await reader == (new_value, True)
                assert decoded == [new_value]
                provider.assert_not_awaited()
            else:
                assert await reader == ({"text": "from provider"}, False)
                assert decoded == []
                provider.assert_awaited_once()
            if change == "close":
                assert cache.size == 0
    finally:
        release.set()
        for task in (*blockers, *callers):
            if not task.done() and not task.cancelling():
                task.cancel()
        await asyncio.gather(*blockers, *callers, return_exceptions=True)
    assert cache.get("retired") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("release_before_lookup", [False, True])
@pytest.mark.parametrize("waiter_count", [1, 2])
async def test_cancelled_prompt_generation_drains_and_releases_same_key(
    hass, release_before_lookup, waiter_count
):
    cache = GroqPromptCache()
    started, cleaning, cleaned = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def generate():
        started.set()
        try:
            await asyncio.Future()
        finally:
            cleaning.set()
            await cleaned.wait()

    first = asyncio.create_task(cache.async_get_or_create(hass, "key", generate))
    next_response = AsyncMock(return_value={"text": "next"})
    original_callers = [first]
    callers = [first]
    try:
        async with asyncio.timeout(3):
            await started.wait()
            if waiter_count > 1:
                follower = asyncio.create_task(
                    cache.async_get_or_create(hass, "key", generate)
                )
                original_callers.append(follower)
                callers.append(follower)
                await asyncio.sleep(0)
            for caller in original_callers:
                caller.cancel()
            await cleaning.wait()
            if release_before_lookup:
                # The replacement runs after completion but before eviction.
                cleaned.set()
            second = asyncio.create_task(
                cache.async_get_or_create(hass, "key", next_response)
            )
            callers.append(second)
            if not release_before_lookup:
                await asyncio.sleep(0)
                next_response.assert_not_called()
                cleaned.set()
            for caller in original_callers:
                with pytest.raises(asyncio.CancelledError):
                    await caller
            assert await second == ({"text": "next"}, False)
    finally:
        cleaned.set()
        for caller in callers:
            if not caller.done() and not caller.cancelling():
                caller.cancel()
        await asyncio.gather(*callers, return_exceptions=True)
    next_response.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("close", [False, True])
async def test_prompt_clear_retires_inflight_write(hass, close):
    cache = GroqPromptCache()
    started, release = asyncio.Event(), asyncio.Event()

    async def generate():
        started.set()
        await release.wait()
        return {"text": "stale"}

    first = asyncio.create_task(cache.async_get_or_create(hass, "key", generate))
    new_response = AsyncMock(return_value={"text": "new"})
    try:
        async with asyncio.timeout(3):
            await started.wait()
            if close:
                cache.close()
                await cache.async_set(hass, "key", {"text": "ignored after close"})
            else:
                assert cache.clear() == 0
            assert await cache.async_get_or_create(hass, "key", new_response) == (
                {"text": "new"},
                False,
            )
            release.set()
            assert await first == ({"text": "stale"}, False)
    finally:
        release.set()
        await asyncio.gather(first, return_exceptions=True)
    assert cache.get("key") == (None if close else {"text": "new"})


@pytest.mark.asyncio
async def test_failed_prompt_flight_allows_retry_and_other_keys(hass):
    cache = GroqPromptCache()
    started, release = asyncio.Event(), asyncio.Event()

    async def failed():
        started.set()
        await release.wait()
        raise GroqApiError("fixture failure")

    first = asyncio.create_task(cache.async_get_or_create(hass, "key", failed))
    successful = AsyncMock(return_value={"text": "ok"})
    callers = [first]
    try:
        async with asyncio.timeout(3):
            await started.wait()
            callers.append(
                asyncio.create_task(cache.async_get_or_create(hass, "key", successful))
            )
            await asyncio.sleep(0)
            assert await cache.async_get_or_create(hass, "other", successful) == (
                {"text": "ok"},
                False,
            )
            release.set()
            for caller in callers:
                with pytest.raises(GroqApiError, match="fixture failure"):
                    await caller
            assert await cache.async_get_or_create(hass, "key", successful) == (
                {"text": "ok"},
                False,
            )
    finally:
        release.set()
        await asyncio.gather(*callers, return_exceptions=True)
    assert successful.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("change_at", ["generation", "encode"])
async def test_prompt_generation_rechecks_cache_eligibility_before_storing(
    hass, monkeypatch, change_at
):
    cache = GroqPromptCache()
    eligible = True
    result = {"text": "x" * 70_000}

    async def generate():
        nonlocal eligible
        if change_at == "generation":
            eligible = False
        return result

    async def executor(job, value):
        nonlocal eligible
        eligible = False
        return job(value)

    monkeypatch.setattr(hass, "async_add_executor_job", executor)
    assert await cache.async_get_or_create(
        hass, "key", generate, can_store=lambda: eligible
    ) == (result, False)
    assert cache.get("key") is None


@pytest.mark.asyncio
async def test_native_history_indexes_across_turns_and_keeps_system_order(hass):
    class CountedHistory(list):
        reads = 0

        def __getitem__(self, index):
            self.reads += 1
            return super().__getitem__(index)

    history = CountedHistory(
        [
            SystemContent(content="initial"),
            UserContent(content="prior"),
            SystemContent(content="interleaved"),
        ]
        + [UserContent(content="history")] * 10_000
    )
    log = ChatLog(hass, "long-history", content=history)

    def prepare():
        system, turns = chat._chat_log_history(log, ChatHistoryCache())
        assert len(turns) <= chat.MAX_HISTORY_MESSAGES
        return [item["content"] for item in system]

    assert prepare() == ["initial", "interleaved"]
    history[0] = SystemContent(content="refreshed")
    history.append(SystemContent(content="appended"))
    history.append(UserContent(content="current"))
    tool_ids = ["first", "second"]
    history.append(
        AssistantContent(
            agent_id="groq",
            tool_calls=[
                llm.ToolInput(tool_name="fixture", tool_args={}, id=tool_id)
                for tool_id in tool_ids
            ],
        )
    )
    history.extend(
        ToolResultContent(
            agent_id="groq",
            tool_name="fixture",
            tool_call_id=tool_id,
            result=llm.ToolResult(data={"id": tool_id}),
        )
        for tool_id in tool_ids
    )
    history.reads = 0
    assert prepare() == ["refreshed", "interleaved", "appended"]
    assert history.reads < 20
    _, turns = chat._chat_log_history(log, ChatHistoryCache())
    assert [call["id"] for call in turns[-3]["tool_calls"]] == tool_ids
    assert [turn["tool_call_id"] for turn in turns[-2:]] == tool_ids
    history[:] = [SystemContent(content="shorter"), UserContent(content="current")]
    assert prepare() == ["shorter"]
    log.content = [SystemContent(content="replacement"), SystemContent(content="extra")]
    assert prepare() == ["replacement", "extra"]


@pytest.mark.asyncio
async def test_context_budget_skips_oversized_prompt_before_encoding(hass, monkeypatch):
    dumps = json.dumps

    def record(value, *args, **kwargs):
        if isinstance(value, str):
            assert len(value) < 1024
        return dumps(value, *args, **kwargs)

    monkeypatch.setattr(json, "dumps", record)
    request = TextGenerationRequest(
        model="openai/gpt-oss-20b", prompt="é" * (4 * 1024**2)
    )
    error = await async_request_context_window_error(hass, GroqModelRegistry(), request)
    assert "context window" in error
    assert "exceed that window" in error


@pytest.mark.parametrize(
    "value",
    [
        pytest.param("é" * (4 * 1024**2), id="non-ascii"),
        pytest.param("\x01" * 500_000, id="control-characters"),
    ],
)
@pytest.mark.asyncio
async def test_context_budget_skips_full_encoding_of_oversized_tuple_schema(
    hass, monkeypatch, value
):
    dumps = json.dumps

    def record(value, *args, **kwargs):
        assert not isinstance(value, tuple)
        if isinstance(value, str):
            assert len(value) <= 16 * 1024
        return dumps(value, *args, **kwargs)

    monkeypatch.setattr(json, "dumps", record)
    request = StructuredGenerationRequest(
        model="openai/gpt-oss-20b",
        prompt="Return data",
        schema={"type": "object", "default": (value,)},
    )
    assert "context window" in await async_request_context_window_error(
        hass, GroqModelRegistry(), request
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("sequence_type", [list, tuple])
async def test_dense_schema_context_check_runs_in_executor(
    hass, monkeypatch, sequence_type
):
    loop_thread = get_ident()
    executor = hass.async_add_executor_job
    threads = []

    async def record(job, *args):
        def run():
            threads.append(get_ident())
            return job(*args)

        return await executor(run)

    monkeypatch.setattr(hass, "async_add_executor_job", record)
    request = StructuredGenerationRequest(
        model="openai/gpt-oss-20b",
        prompt="x" * 2048,
        schema={
            "type": "object",
            "default": sequence_type([None] * 150_000),
            "description": "é" * (4 * 1024**2),
        },
    )
    estimates = {}
    error = await async_request_context_window_error(
        hass, GroqModelRegistry(), request, string_estimates=estimates
    )
    assert "context window" in error
    assert len(threads) == 1 and threads[0] != loop_thread
    assert estimates[id(request.prompt)][0] is request.prompt


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["openai/gpt-oss-20b", "no-context-window"])
async def test_oversized_plain_prompt_context_check_remains_inline(
    hass, monkeypatch, model
):
    executor = AsyncMock()
    monkeypatch.setattr(hass, "async_add_executor_job", executor)
    request = TextGenerationRequest(model=model, prompt="é" * (4 * 1024**2))
    error = await async_request_context_window_error(hass, GroqModelRegistry(), request)
    if model == "no-context-window":
        assert error is None
    else:
        assert "context window" in error
    executor.assert_not_awaited()


@pytest.mark.asyncio
async def test_dense_context_boundary_includes_schema_and_completion_allowance(
    hass, monkeypatch
):
    model, completion_tokens = "fixture-model", 19
    request = StructuredGenerationRequest(
        model=model,
        prompt='Summarize "café"\\notes\n',
        max_tokens=completion_tokens,
        schema={
            "type": "object",
            "description": "Résumé\nbrief",
            "default": [None] * 2500,
        },
    )
    unbounded = text_generation._payload_token_estimate(
        api.build_structured_generation_payload(request)
    )
    context_window = unbounded + completion_tokens
    executor = hass.async_add_executor_job
    for remaining in (context_window, context_window - 1):
        started, release = asyncio.Event(), asyncio.Event()

        async def gated(job, *args):
            started.set()
            await release.wait()
            return await executor(job, *args)

        monkeypatch.setattr(hass, "async_add_executor_job", gated)
        registry = GroqModelRegistry([GroqModel(model, context_window=remaining)])
        validation = asyncio.create_task(
            async_request_context_window_error(hass, registry, request)
        )
        try:
            async with asyncio.timeout(3):
                await started.wait()
                loop = asyncio.get_running_loop()
                checkpoint = loop.create_future()
                loop.call_soon(checkpoint.set_result, None)
                await checkpoint
                assert not validation.done()
                release.set()
                result = await validation
            assert (result is None) == (remaining == context_window)
        finally:
            release.set()
            await asyncio.gather(validation, return_exceptions=True)


def test_context_budget_preserves_escaping_and_exact_admission_boundary():
    value = 'é"\\\n\x01🚀' * 3000
    tokens = (len(json.dumps(value, ensure_ascii=False).encode()) + 3) // 4
    estimates = {}
    assert text_generation._payload_token_estimate(value, estimates, budget=100) > 100
    escape_budget = len(value) // 4 + 1
    assert (
        text_generation._payload_token_estimate(value, estimates, budget=escape_budget)
        > escape_budget
    )
    assert id(value) not in estimates
    assert (
        text_generation._payload_token_estimate(value, estimates, budget=tokens)
        == tokens
    )
    assert estimates[id(value)] == (value, tokens)
    compact_tuple = (value, {"nested": [True, False, None], 2.5: {}, None: ()})
    tuple_tokens = (
        len(
            json.dumps(
                compact_tuple, separators=(",", ":"), ensure_ascii=False
            ).encode()
        )
        + 3
    ) // 4
    assert (
        text_generation._payload_token_estimate(compact_tuple, budget=tuple_tokens)
        == tuple_tokens
    )
    assert text_generation._payload_token_estimate(([], [], [], []), budget=1) > 1
    assert text_generation._payload_token_estimate(({object(): "invalid"},)) == 0


@pytest.mark.asyncio
async def test_cache_executor_submission_failure_releases_slot(hass, monkeypatch):
    cache = GroqPromptCache()
    executor = hass.async_add_executor_job

    def fail(*_args):
        raise RuntimeError("fixture cannot submit")

    monkeypatch.setattr(hass, "async_add_executor_job", fail)
    async with asyncio.timeout(3):
        for _ in range(8):
            with pytest.raises(RuntimeError, match="fixture cannot submit"):
                await cache.async_run_job(hass, len, [])
        monkeypatch.setattr(hass, "async_add_executor_job", executor)
        assert await cache.async_run_job(hass, len, [0]) == 1


@pytest.mark.asyncio
async def test_stream_framing_does_not_rescan_pending_bytes(monkeypatch):
    searched = 0

    class CountingBuffer(bytearray):
        def find(self, value, start=0):
            nonlocal searched
            searched += len(self) - start
            return super().find(value, start)

    class FragmentedResponse(Response):
        async def iter_chunked(self, _size):
            for _ in range(128):
                yield b"x" * 4096
            yield b"\nlast"

    monkeypatch.setattr(api, "bytearray", CountingBuffer, raising=False)
    size = 128 * 4096
    lines = [
        line
        async for line in api._iter_limited_response_lines(
            FragmentedResponse(), size + 5, "stream"
        )
    ]
    assert lines == [b"x" * size + b"\n", b"last"]
    assert searched <= size + 10


@pytest.mark.asyncio
async def test_cached_speech_bypasses_saturated_worker_pool(monkeypatch):
    monkeypatch.setattr(api, "MAX_SPEECH_INFLIGHT", 1)
    client, request, session = speech_client(monkeypatch)
    monkeypatch.setattr(api.asyncio, "sleep", AsyncMock())
    assert await client.async_synthesize_speech(request) == b"audio"
    worker_started, release = asyncio.Event(), asyncio.Event()

    async def synthesize(_):
        worker_started.set()
        await release.wait()
        return b"fresh"

    monkeypatch.setattr(client, "_async_synthesize_speech", synthesize)
    worker = asyncio.create_task(
        client.async_synthesize_speech(replace(request, text="uncached"))
    )
    try:
        await asyncio.wait_for(worker_started.wait(), 1)
        assert (
            await asyncio.wait_for(client.async_synthesize_speech(request), 0.1)
            == b"audio"
        )
        assert not release.is_set()
        assert session.calls == 2
    finally:
        release.set()
        await worker
        await client.async_shutdown()


@pytest.mark.asyncio
async def test_audio_timeout_after_response_starts_does_not_retry(monkeypatch, caplog):
    class InterruptedResponse(Response):
        async def iter_chunked(self, _size):
            yield b"partial audio"
            raise TimeoutError

    response = InterruptedResponse(headers={"content-type": "audio/wav"})
    session = Session(response)
    client, request, _ = speech_client(monkeypatch, session=session)
    backoff = AsyncMock()
    monkeypatch.setattr(api.asyncio, "sleep", backoff)
    with pytest.raises(GroqApiError, match="Timed out"):
        await client.async_synthesize_speech(request)
    assert response.closed
    assert len(session.calls) == 1
    assert len(client._tts_usage_state(request).request_timestamps) == 1
    backoff.assert_not_awaited()
    assert (
        "Timed out calling Groq API; the next request will check connectivity again"
        in caplog.text
    )


@pytest.mark.asyncio
async def test_concurrent_cold_ffmpeg_checks_share_probe(monkeypatch):
    entity = tts.GroqTTSEntity(
        Hass(), SimpleNamespace(data={}, options={}, unique_id="offline"), object()
    )
    started, release = asyncio.Event(), asyncio.Event()

    async def run(_cmd):
        started.set()
        await release.wait()
        return b""

    ffmpeg = AsyncMock(side_effect=run)
    monkeypatch.setattr(entity, "_async_run_ffmpeg", ffmpeg)
    callers = [
        asyncio.create_task(entity._async_check_ffmpeg("wav", True)) for _ in range(8)
    ]
    try:
        await asyncio.wait_for(started.wait(), 1)
        await asyncio.sleep(0)
        callers[0].cancel()
        with pytest.raises(asyncio.CancelledError):
            await callers[0]
    finally:
        release.set()
        await asyncio.wait_for(asyncio.gather(*callers[1:]), 1)
    assert ffmpeg.await_count == 2
    await entity._async_check_ffmpeg("wav", True)
    assert ffmpeg.await_count == 2


@pytest.mark.asyncio
async def test_ffmpeg_probe_recovers_after_last_waiter_cancels(monkeypatch):
    entity = tts.GroqTTSEntity(
        Hass(), SimpleNamespace(data={}, options={}, unique_id="offline"), object()
    )
    started, cleaning, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    calls = 0

    async def ffmpeg(_):
        nonlocal calls
        calls += 1
        if calls == 1:
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cleaning.set()
                await release.wait()
        return b""

    monkeypatch.setattr(entity, "_async_run_ffmpeg", ffmpeg)
    first = asyncio.create_task(entity._async_check_ffmpeg("wav", False))
    await asyncio.wait_for(started.wait(), 1)
    first.cancel()
    await asyncio.wait_for(cleaning.wait(), 1)
    replacement = asyncio.create_task(entity._async_check_ffmpeg("wav", False))
    await asyncio.sleep(0)
    assert calls == 1
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await first
    await asyncio.wait_for(replacement, 1)
    assert calls == 3
    assert not entity._ffmpeg_probes


@pytest.mark.asyncio
async def test_failed_ffmpeg_probe_can_retry_and_profiles_are_independent(monkeypatch):
    entity = tts.GroqTTSEntity(
        Hass(), SimpleNamespace(data={}, options={}, unique_id="offline"), object()
    )
    ffmpeg = AsyncMock(side_effect=[HomeAssistantError("failed"), b"", b"", b"", b""])
    monkeypatch.setattr(entity, "_async_run_ffmpeg", ffmpeg)
    with pytest.raises(HomeAssistantError, match="failed"):
        await entity._async_check_ffmpeg("wav", False)
    await asyncio.gather(
        entity._async_check_ffmpeg("wav", False),
        entity._async_check_ffmpeg("mp3", False),
    )
    assert ffmpeg.await_count == 5
    assert entity._ffmpeg_capabilities == {("wav", False, None), ("mp3", False, None)}


@pytest.mark.asyncio
async def test_speech_queue_rejects_excess_and_reclaims_cancelled_waiter(monkeypatch):
    monkeypatch.setattr(api, "MAX_SPEECH_INFLIGHT", 1)
    monkeypatch.setattr(api, "MAX_SPEECH_QUEUED", 1)
    client, request, _ = speech_client(monkeypatch)
    started, release = asyncio.Event(), asyncio.Event()

    async def synthesize(_):
        started.set()
        await release.wait()
        return b"audio"

    monkeypatch.setattr(client, "_async_synthesize_speech", synthesize)
    first = asyncio.create_task(client.async_synthesize_speech(request))
    await asyncio.wait_for(started.wait(), 1)
    queued = asyncio.create_task(
        client.async_synthesize_speech(replace(request, text="queued"))
    )
    await asyncio.sleep(0)
    with pytest.raises(GroqApiError, match="queue is full"):
        await client.async_synthesize_speech(replace(request, text="overflow"))
    queued.cancel()
    with pytest.raises(asyncio.CancelledError):
        await queued
    assert set(client._speech_inflight) == {request}
    release.set()
    assert await first == b"audio"


@pytest.mark.asyncio
async def test_identical_queued_speech_shares_one_admission(monkeypatch):
    monkeypatch.setattr(api, "MAX_SPEECH_INFLIGHT", 1)
    monkeypatch.setattr(api, "MAX_SPEECH_QUEUED", 2)
    client, request, _ = speech_client(monkeypatch)
    started, release = asyncio.Event(), asyncio.Event()
    shared = replace(request, text="shared", cache_max=0)
    independent = replace(request, text="independent")
    calls = []

    async def synthesize(current):
        calls.append(current.text)
        if current == request:
            started.set()
            await release.wait()
        return current.text.encode()

    monkeypatch.setattr(client, "_async_synthesize_speech", synthesize)
    first = asyncio.create_task(client.async_synthesize_speech(request))
    await asyncio.wait_for(started.wait(), 1)
    duplicates = [
        asyncio.create_task(client.async_synthesize_speech(shared)) for _ in range(4)
    ]
    other = asyncio.create_task(client.async_synthesize_speech(independent))
    try:
        await asyncio.sleep(0)
        duplicates[0].cancel()
        with pytest.raises(asyncio.CancelledError):
            await duplicates[0]
    finally:
        release.set()
        results = await asyncio.gather(
            first, *duplicates[1:], other, return_exceptions=True
        )
        await client.async_shutdown()
    assert results == [
        request.text.encode(),
        b"shared",
        b"shared",
        b"shared",
        b"independent",
    ]
    assert calls == [request.text, "shared", "independent"]


@pytest.mark.asyncio
async def test_speech_queued_before_cache_fill_reuses_completed_result(monkeypatch):
    monkeypatch.setattr(api, "MAX_SPEECH_INFLIGHT", 1)
    client, request, session = speech_client(monkeypatch)
    started, release = asyncio.Event(), asyncio.Event()

    async def audio(*_args, **_kwargs):
        started.set()
        await release.wait()
        return b"audio"

    fetch = AsyncMock(side_effect=audio)
    monkeypatch.setattr(client, "_request_audio", fetch)
    first = asyncio.create_task(client.async_synthesize_speech(request))
    await asyncio.wait_for(started.wait(), 1)
    # Different synthesis settings give a distinct flight and the same cache key.
    queued = asyncio.create_task(
        client.async_synthesize_speech(replace(request, protect_free_tier=False))
    )
    await asyncio.sleep(0)
    assert not queued.done()
    release.set()
    assert await asyncio.gather(first, queued) == [b"audio", b"audio"]
    fetch.assert_awaited_once()
    assert session.calls == 0


@pytest.mark.asyncio
async def test_audio_resource_budget_released_after_overflow_and_success(monkeypatch):
    monkeypatch.setattr(audio_files, "MAX_AUDIO_SPOOL_BYTES", 8)
    budget = audio_files.AudioResourceBudget()

    async def chunks(*values):
        for value in values:
            yield value

    async with audio_files.async_audio_chunk_paths(
        Hass(), chunks(b"123456"), budget
    ) as first:
        assert budget.used == 6
        with pytest.raises(GroqApiError, match="temporary audio storage"):
            async with audio_files.async_audio_chunk_paths(
                Hass(), chunks(b"1", b"23"), budget
            ):
                pytest.fail("the second announcement must exceed the shared budget")
        assert budget.used == 6
        assert Path(first[0]).read_bytes() == b"123456"
    assert budget.used == 0
    assert not Path(first[0]).exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("removed_externally", [False, True])
async def test_audio_spool_stays_charged_until_failed_removal_succeeds(
    hass, monkeypatch, caplog, removed_externally
):
    monkeypatch.setattr(audio_files, "MAX_AUDIO_SPOOL_BYTES", 8)
    entry = MockConfigEntry(domain="groq", data={"api_key": "fixture"})
    entry.add_to_hass(hass)
    client = runtime.build_runtime(hass, entry).client
    budget = client.audio_resource_budget
    real_remove = audio_files.shutil.rmtree
    failed_path = None

    def remove(directory, ignore_errors=False):
        if Path(directory) == failed_path:
            if ignore_errors:
                return
            raise PermissionError("fixture denied removal")
        real_remove(directory, ignore_errors=ignore_errors)

    monkeypatch.setattr(audio_files.shutil, "rmtree", remove)

    async def chunks(value):
        yield value

    try:
        async with audio_files.async_audio_chunk_paths(
            hass, chunks(b"123456"), budget
        ) as paths:
            failed_path = Path(paths[0]).parent
        assert failed_path.exists()
        assert budget.used == 6
        assert "fixture denied removal" in caplog.text
        await client.async_shutdown()
        budget = runtime.build_runtime(hass, entry).client.audio_resource_budget
        with pytest.raises(GroqApiError, match="temporary audio storage"):
            async with audio_files.async_audio_chunk_paths(
                hass, chunks(b"123"), budget
            ):
                pytest.fail("files left by failed cleanup still occupy the budget")
        assert budget.used == 6
        old_path, failed_path = failed_path, None
        if removed_externally:
            real_remove(old_path)
        async with audio_files.async_audio_chunk_paths(
            hass, chunks(b"12345678"), budget
        ):
            assert not old_path.exists()
            assert budget.used == 8
        assert budget.used == 0
    finally:
        if failed_path is not None:
            real_remove(failed_path, ignore_errors=True)


def test_tts_stops_consuming_chunks_once_limit_is_exceeded(monkeypatch):
    def chunks(*_):
        yield from ("chunk" for _ in range(tts.MAX_LONG_TTS_CHUNKS + 1))
        pytest.fail("splitter consumed more than the first excess chunk")

    monkeypatch.setattr(tts, "_split_tts_text", chunks)
    with pytest.raises(ValueError, match="too many"):
        tts._tts_input_chunks("oversized", "")


@pytest.mark.parametrize("enable_long_tts", [False, True])
@pytest.mark.parametrize("word", ["é", "a "])
def test_tts_rejects_large_text_before_splitting(monkeypatch, enable_long_tts, word):
    def unexpected_split(*_):
        pytest.fail("a prefix already exceeds the total chunk capacity")

    monkeypatch.setattr(tts, "_split_tts_text", unexpected_split)
    with pytest.raises(ValueError, match="Groq Orpheus TTS"):
        tts._tts_input_chunks(word * 100_000, "", enable_long_tts=enable_long_tts)


def test_tts_length_precheck_accepts_collapsible_whitespace():
    assert tts._tts_input_chunks("a" + " " * 500 + "b", "", enable_long_tts=False) == [
        "a b"
    ]


@pytest.mark.asyncio
async def test_tool_iterations_reuse_serialization_and_token_estimates(
    hass, monkeypatch
):
    result = {"data": "é" * 2048}
    content = [
        {"role": "system", "content": "instructions"},
        {"role": "user", "content": "question"},
        {
            "role": "assistant",
            "tool_calls": [{"id": "one", "tool_name": "Read", "tool_args": {"n": 1}}],
        },
        {
            "role": "tool_result",
            "tool_call_id": "one",
            "tool_name": "Read",
            "result": result,
        },
    ]
    log = SimpleNamespace(content=content)
    registry = GroqModelRegistry()
    cache = ChatHistoryCache()
    calls = []
    real_dumps = json.dumps

    def dumps(value, **kwargs):
        if isinstance(value, str) and len(value) >= 1024:
            calls.append(value)
        return real_dumps(value, **kwargs)

    monkeypatch.setattr(chat.json, "dumps", dumps)
    for _ in range(2):
        messages = await _async_chat_log_messages(
            Hass(), registry, "openai/gpt-oss-20b", log, "question", history_cache=cache
        )
        request = TextGenerationRequest(
            prompt="question", model="openai/gpt-oss-20b", messages=messages
        )
        assert (
            await async_request_context_window_error(
                hass, registry, request, string_estimates=cache.string_estimates
            )
            is None
        )
        assert json.loads(messages[3]["content"])["data"] == result["data"]
        messages[0]["content"] = "changed request"
        assert content[0]["content"] == "instructions"
    assert len(calls) == 1
    assert len(cache.tool_payloads) == 2


@pytest.mark.asyncio
async def test_tool_iteration_refreshes_replaced_home_assistant_system_prompt():
    content = [
        SystemContent(content="old instructions"),
        SystemContent(content="another instruction"),
        {"role": "user", "content": "question"},
    ]
    log = SimpleNamespace(content=content)
    cache = ChatHistoryCache()
    registry = GroqModelRegistry()
    for prompt in ("old instructions", "replacement", "", "restored"):
        content[0] = SystemContent(content=prompt)
        messages = await _async_chat_log_messages(
            Hass(), registry, "fake", log, "question", history_cache=cache
        )
        assert [message["content"] for message in messages] == [
            *([prompt] if prompt else []),
            "another instruction",
            "question",
        ]
    content[:] = [
        SystemContent(content="reset"),
        {"role": "user", "content": "question"},
    ]
    messages = await _async_chat_log_messages(
        Hass(), registry, "fake", log, "question", history_cache=cache
    )
    assert [message["content"] for message in messages] == ["reset", "question"]


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [4, 2048])
async def test_json_uses_executor_for_large_bodies_and_keeps_session_serializer(
    monkeypatch, size
):
    calls = []
    payload = {"value": "é" * size}

    monkeypatch.setattr(api, "JSON_EXECUTOR_THRESHOLD", 1024)

    def serialize(value):
        calls.append(value)
        return json.dumps(value, ensure_ascii=False)

    def request(_session, _method, _url, **kwargs):
        if size >= 1024:
            assert kwargs["headers"]["Content-Type"] == "application/json"
            assert json.loads(kwargs["data"]) == payload
            assert "json" not in kwargs
        else:
            assert kwargs["json"] == payload
        return Response(body=json.dumps(payload).encode())

    monkeypatch.setattr(aiohttp.ClientSession, "request", request)
    async with aiohttp.ClientSession(json_serialize=serialize) as session:
        hass = Hass()
        executor = AsyncMock(wraps=hass.async_add_executor_job)
        monkeypatch.setattr(hass, "async_add_executor_job", executor)
        client = GroqApiClient(hass, api_key="fake", session=session)
        assert (
            await client._request_json("POST", "/test", json_payload=payload) == payload
        )
        assert calls == ([payload] if size >= 1024 else [])
        assert executor.await_count == (2 if size >= 1024 else 0)


@pytest.mark.asyncio
async def test_large_json_preserves_aiohttp_bytes_serializer(hass, monkeypatch, caplog):
    monkeypatch.setattr(api, "JSON_EXECUTOR_THRESHOLD", 64)
    payload = {"value": "é" * 256}
    bodies = []
    locale = ContextVar("locale", default="en")
    locale.set("fr")

    async def capture(request, _handler):
        assert request.body is not None
        bodies.append(await request.body.as_bytes())
        raise aiohttp.ClientConnectionError("offline capture")

    def serialize(value):
        return json.dumps(
            {**value, "locale": locale.get()}, ensure_ascii=False, separators=(",", ":")
        ).encode()

    async with aiohttp.ClientSession(
        json_serialize_bytes=serialize, middlewares=(capture,)
    ) as session:
        url = "http://localhost/test"
        with pytest.raises(aiohttp.ClientConnectionError, match="offline capture"):
            async with session.post(url, json=payload):
                pytest.fail("the middleware must stop the request before network I/O")
        client = GroqApiClient(
            hass, api_key="fake", base_url="http://localhost", session=session
        )
        with pytest.raises(GroqApiError, match="Network error"):
            await client._request_json("POST", "/test", json_payload=payload)
    assert bodies == [serialize(payload), serialize(payload)]
    assert (
        "Network error calling Groq API; the next request will check connectivity again"
        in caplog.text
    )


class DiscardedValue:
    def __str__(self):
        raise AssertionError("Discarded tool results must not be serialized")


@pytest.mark.asyncio
@pytest.mark.parametrize("objects", [False, True])
async def test_history_selects_before_serializing_tools_and_leaves_log_unchanged(
    objects,
):
    items = [
        {"role": "system", "content": "Keep this instruction"},
        {"role": "user", "content": "old"},
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "old", "tool_name": "Read", "tool_args": {"discard": object()}}
            ],
        },
        {
            "role": "tool_result",
            "tool_call_id": "old",
            "tool_name": "Read",
            "result": {"data": DiscardedValue()},
        },
        *[
            {"role": "user" if i % 2 == 0 else "assistant", "content": str(i)}
            for i in range(14)
        ],
        {"role": "user", "content": "current"},
        {
            "role": "assistant",
            "tool_calls": [{"id": "new", "tool_name": "Read", "tool_args": {"n": 1}}],
        },
        {
            "role": "tool_result",
            "tool_call_id": "new",
            "tool_name": "Read",
            "result": {"data": {"value": 2}, "error": True},
        },
    ]
    if objects:
        items = [SimpleNamespace(**item) for item in items]
    snapshot = deepcopy(items)
    result = await _async_chat_log_messages(
        Hass(),
        GroqModelRegistry(),
        "openai/gpt-oss-20b",
        SimpleNamespace(content=items),
        "current",
    )
    assert result[0] == {"role": "system", "content": "Keep this instruction"}
    assert len(result) == 13
    assert result[1] == {"role": "assistant", "content": "5"}
    assert result[-2]["tool_calls"][0]["function"]["arguments"] == '{"n":1}'
    assert json.loads(result[-1]["content"]) == {"data": {"value": 2}, "error": True}
    # Compare JSON-compatible retained inputs, including the original tool_args.
    assert items[4:] == snapshot[4:]


def test_stream_joins_fragmented_interleaved_names_once_without_mutating_results():
    def event(calls, finish=None):
        return {"choices": [{"delta": {"tool_calls": calls}, "finish_reason": finish}]}

    stream = ChatStream("fake")
    for index, call_id in ((1, "second"), (0, "first")):
        stream.add(
            event(
                [
                    {
                        "index": index,
                        "id": call_id,
                        "function": {"name": "Re", "arguments": '{"value":"'},
                    }
                ]
            )
        )
    for _ in range(1000):
        stream.add(
            event(
                [
                    {"index": index, "function": {"arguments": "x" * 16}}
                    for index in (0, 1)
                ]
            )
        )
    for index in (0, 1):
        stream.add(
            event(
                [
                    {
                        "index": index,
                        "function": {"name": "ad", "arguments": '"}'},
                    }
                ]
            )
        )
    stream.add(event([], "tool_calls"))
    first = stream.result()
    assert stream.result() == first
    calls = first["choices"][0]["message"]["tool_calls"]
    assert [call["id"] for call in calls] == ["first", "second"]
    assert all(call["function"]["name"] == "Read" for call in calls)
    assert all(
        json.loads(call["function"]["arguments"]) == {"value": "x" * 16000}
        for call in calls
    )
    calls[0]["function"]["arguments"] = "changed"
    fresh_calls = stream.result()["choices"][0]["message"]["tool_calls"]
    assert json.loads(fresh_calls[0]["function"]["arguments"]) == {"value": "x" * 16000}


class FlakySession:
    def __init__(self, status=200):
        self.calls = 0
        self.response = Response(
            status=status, body=b"audio", headers={"content-type": "audio/wav"}
        )

    def request(self, *args, **kwargs):
        self.calls += 1
        if self.calls == 1:
            raise aiohttp.ClientError("offline transient failure")
        return self.response


def speech_client(monkeypatch, *, limit=10, protect=True, session=None):
    session = session or FlakySession()
    client = GroqApiClient(Hass(), api_key="fake", session=session)
    monkeypatch.setattr(
        client,
        "_free_tier_limits",
        lambda _: {
            "requests_per_minute": limit,
            "requests_per_day": 100,
            "tokens_per_minute": 10000,
            "tokens_per_day": 100000,
        },
    )
    request = SpeechRequest(
        text="fake",
        model="fake",
        voice="fake",
        service_id="test",
        protect_free_tier=protect,
    )
    return client, request, session


@pytest.mark.asyncio
@pytest.mark.parametrize("protect", [False, True])
async def test_audio_retry_counts_each_attempt_and_cache_hits_cost_nothing(
    monkeypatch, protect
):
    client, request, session = speech_client(monkeypatch, protect=protect)
    sleep = AsyncMock()
    monkeypatch.setattr("random.uniform", lambda *_: 0.25)
    monkeypatch.setattr(api.asyncio, "sleep", sleep)
    assert await client.async_synthesize_speech(request) == b"audio"
    assert await client.async_synthesize_speech(request) == b"audio"
    assert session.calls == 2
    sleep.assert_awaited_once_with(1.25)
    if protect:
        assert len(client._tts_usage_state(request).request_timestamps) == 2
    else:
        assert client._tts_usage == {}


@pytest.mark.asyncio
async def test_retry_stops_at_local_limit_without_charging_blocked_attempt(monkeypatch):
    client, request, session = speech_client(monkeypatch, limit=1)
    monkeypatch.setattr(api.asyncio, "sleep", AsyncMock())
    with pytest.raises(GroqApiError, match="requests per minute"):
        await client.async_synthesize_speech(request)
    assert session.calls == 1
    assert len(client._tts_usage_state(request).request_timestamps) == 1


@pytest.mark.asyncio
async def test_retry_rechecks_cooldown_established_during_backoff(monkeypatch):
    client, request, session = speech_client(monkeypatch)

    async def backoff(_):
        client._rate_limiter.update_from_headers("test", {"retry-after": "60"})

    monkeypatch.setattr(api.asyncio, "sleep", backoff)
    with pytest.raises(GroqRateLimitExceeded):
        await client.async_synthesize_speech(request)
    assert session.calls == 1
    assert len(client._tts_usage_state(request).request_timestamps) == 1


@pytest.mark.asyncio
async def test_cancellation_during_audio_backoff_does_not_retry(monkeypatch):
    client, request, session = speech_client(monkeypatch)
    sleeping = asyncio.Event()

    async def backoff(_):
        sleeping.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(api.asyncio, "sleep", backoff)
    task = asyncio.create_task(client.async_synthesize_speech(request))
    await sleeping.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert session.calls == 1
    assert len(client._tts_usage_state(request).request_timestamps) == 1
    assert not client._speech_inflight


@pytest.mark.asyncio
async def test_coalesced_speech_waiters_share_one_quota_reservation(monkeypatch):
    entered, release = asyncio.Event(), asyncio.Event()

    class WaitingResponse(Response):
        async def iter_chunked(self, _):
            entered.set()
            await release.wait()
            yield self.body

    response = WaitingResponse(body=b"audio", headers={"content-type": "audio/wav"})
    session = Session(response)
    client, request, _ = speech_client(monkeypatch, session=session)
    first = asyncio.create_task(client.async_synthesize_speech(request))
    await entered.wait()
    second = asyncio.create_task(client.async_synthesize_speech(request))
    release.set()
    assert await asyncio.gather(first, second) == [b"audio", b"audio"]
    assert len(session.calls) == 1
    assert len(client._tts_usage_state(request).request_timestamps) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["async_stream_chat", "async_stream_text"])
@pytest.mark.parametrize("end", ["close", "complete", "consumer_error", "cancel_read"])
async def test_public_streams_release_response_before_returning(method, end):
    waiting = asyncio.Event()

    class StreamResponse(Response):
        async def iter_chunked(self, _):
            yield b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
            if end == "cancel_read":
                waiting.set()
                await asyncio.Event().wait()
            yield b"data: [DONE]\n\n"

    response = StreamResponse()
    client = GroqApiClient(Hass(), api_key="fake", session=Session(response))
    stream = getattr(client, method)(TextGenerationRequest(prompt="fake", model="fake"))
    assert await anext(stream) == "hello"
    if end == "complete":
        async for _ in stream:
            pass
    elif end == "consumer_error":
        with pytest.raises(ValueError, match="downstream"):
            async with aclosing(stream):
                raise ValueError("downstream")
    elif end == "cancel_read":
        task = asyncio.create_task(anext(stream))
        await waiting.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        await stream.aclose()
    assert response.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ["error", "cancel", "invalid_tool"])
async def test_assist_closes_stream_on_failure_or_cancellation(hass, end):
    processing = asyncio.Event()

    class StreamingResponse(Response):
        async def iter_chunked(self, _size):
            yield b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
            if end == "cancel":
                processing.set()
                await asyncio.Future()
            yield (
                b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call",'
                b'"function":{"name":"Unexposed","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}\n\n'
                b"data: [DONE]\n\n"
            )

    response = StreamingResponse()
    client = GroqApiClient(hass, api_key="fake", session=Session(response))

    def delta_listener(_log, delta):
        if end == "error" and delta == {"content": "hello"}:
            raise ValueError("downstream")

    request = TextGenerationRequest(prompt="fake", model="fake")
    log = ChatLog(hass, "stream-failure", delta_listener=delta_listener)
    coroutine = GroqConversationEntity._async_stream_message(
        SimpleNamespace(_client=client),
        SimpleNamespace(agent_id="fake"),
        log,
        request,
    )
    if end == "error":
        with pytest.raises(ValueError, match="downstream"):
            await coroutine
    elif end == "invalid_tool":
        with pytest.raises(HomeAssistantError, match="unexposed"):
            await coroutine
    elif end == "cancel":
        task = asyncio.create_task(coroutine)
        await processing.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert response.closed
    assert all(content.role != "assistant" for content in log.content)


@pytest.mark.asyncio
async def test_discarded_history_does_not_build_tool_descriptors(monkeypatch):
    from custom_components.groq import chat

    build_call = chat._tool_call_message

    def inspect_call(call):
        assert call["id"] != "discarded"
        return build_call(call)

    monkeypatch.setattr(chat, "_tool_call_message", inspect_call)
    content = [
        {"role": "system", "content": "first instruction"},
        {
            "role": "assistant",
            "tool_calls": [{"id": "discarded", "tool_name": "Read", "tool_args": {}}],
        },
        {"role": "system", "content": "second instruction"},
        *({"role": "user", "content": str(i)} for i in range(12)),
    ]
    messages = await _async_chat_log_messages(
        Hass(), GroqModelRegistry(), "fake", SimpleNamespace(content=content), "11"
    )
    assert [message["content"] for message in messages] == [
        "first instruction",
        "second instruction",
        *(str(i) for i in range(12)),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["async_stream_text", "async_stream_chat"])
async def test_stream_validates_arguments_once_and_only_chat_collects_text(
    monkeypatch, method
):
    arguments = '{"entity":"light.a"}'
    parse = json.loads
    parsed = []
    collected = []
    result = ChatStream.result

    def count_parses(data, *args, **kwargs):
        if data == arguments:
            parsed.append(data)
        return parse(data, *args, **kwargs)

    def inspect_result(stream, *args, **kwargs):
        collected.extend(stream.content)
        return result(stream, *args, **kwargs)

    monkeypatch.setattr(json, "loads", count_parses)
    monkeypatch.setattr(ChatStream, "result", inspect_result)
    tool_delta = {
        "index": 0,
        "id": "call",
        "function": {"name": "Read", "arguments": arguments},
    }
    events = [
        {"choices": [{"delta": {"content": "Checking", "tool_calls": [tool_delta]}}]},
        {"choices": [{"finish_reason": "tool_calls"}], "usage": {"total_tokens": 5}},
    ]
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    response = Response(body=(body + "data: [DONE]\n\n").encode())
    client = GroqApiClient(Hass(), api_key="fake", session=Session(response))
    request = TextGenerationRequest(prompt="fake", model="fake", service_id="test")
    chunks = [chunk async for chunk in getattr(client, method)(request)]
    assert parsed == [arguments]
    assert chunks[0] == "Checking"
    assert client.usage.values["test"]["requests"] == 1
    if method == "async_stream_text":
        assert chunks == ["Checking"]
        assert collected == []
    else:
        assert collected == ["Checking"]
        assert _result_tool_calls(chunks[-1])[0].tool_args == {"entity": "light.a"}
        assert chunks[-1].tool_calls[0]["function"]["parsed_arguments"] == {
            "entity": "light.a"
        }
        assert (
            "parsed_arguments"
            not in chunks[-1].raw["choices"][0]["message"]["tool_calls"][0]["function"]
        )
    assert parsed == [arguments] * (2 if method == "async_stream_chat" else 1)


@pytest.mark.asyncio
async def test_simultaneous_model_refreshes_share_fetch_and_survive_one_cancellation():
    client = GroqApiClient(Hass(), api_key="fake")
    entered, release = asyncio.Event(), asyncio.Event()

    async def request(_method, path, **_kwargs):
        if path == "/models":
            return {"data": [{"id": "custom-model"}]}
        assert path == "/models/custom-model"
        entered.set()
        await release.wait()
        return {"id": "custom-model", "context_window": 100}

    client._request_json = AsyncMock(side_effect=request)
    first = asyncio.create_task(client.async_list_models())
    await entered.wait()
    second = asyncio.create_task(client.async_list_models())
    await asyncio.sleep(0)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    release.set()
    assert (await second)[0].context_window == 100
    assert client._request_json.await_count == 2
    assert (await client.async_list_models())[0].context_window == 100
    assert client._request_json.await_count == 4


@pytest.mark.asyncio
async def test_simultaneous_audio_retries_are_spread(monkeypatch):
    from dataclasses import replace

    class ConcurrentFailures:
        def __init__(self):
            self.attempts = {}

        def request(self, *_args, json, **_kwargs):
            text = json["input"]
            self.attempts[text] = self.attempts.get(text, 0) + 1
            if self.attempts[text] == 1:
                raise aiohttp.ClientError("offline transient failure")
            return Response(body=b"audio", headers={"content-type": "audio/wav"})

    session = ConcurrentFailures()
    client, request, _ = speech_client(monkeypatch, session=session)
    delays = []
    both_waiting = asyncio.Event()
    sleep = asyncio.sleep

    async def backoff(delay):
        delays.append(delay)
        if len(delays) == 2:
            both_waiting.set()
        await both_waiting.wait()
        await sleep(0)

    monkeypatch.setattr(api.asyncio, "sleep", backoff)
    monkeypatch.setattr("random.uniform", lambda *_: 0.1 if not delays else 0.4)
    await asyncio.gather(
        client.async_synthesize_speech(request),
        client.async_synthesize_speech(replace(request, text="other")),
    )
    assert sorted(delays) == [1.1, 1.4]
    assert session.attempts == {"fake": 2, "other": 2}


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ["last_waiter", "shutdown", "caller_during_shutdown"])
async def test_model_refresh_cancellation_drains_owned_work(monkeypatch, end):
    client = GroqApiClient(Hass(), api_key="fake")
    entered, draining, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def fetch(*, hydrate):
        assert hydrate
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            draining.set()
            await release.wait()

    monkeypatch.setattr(client, "_async_list_models", fetch)
    refresh = asyncio.create_task(client.async_list_models())
    await entered.wait()
    if end != "last_waiter":
        shutdown = asyncio.create_task(client.async_shutdown())
        await draining.wait()
        with pytest.raises(GroqApiError, match="unloaded"):
            await client.async_list_models()
        assert not shutdown.done()
        if end == "caller_during_shutdown":
            refresh.cancel()
            with pytest.raises(asyncio.CancelledError):
                await refresh
            assert not shutdown.done()
        release.set()
        await shutdown
    else:
        refresh.cancel()
        await draining.wait()
        replacement = AsyncMock(return_value=[])
        monkeypatch.setattr(client, "_async_list_models", replacement)
        next_refresh = asyncio.create_task(client.async_list_models())
        await asyncio.sleep(0)
        replacement.assert_not_awaited()
        release.set()
        assert await next_refresh == []
        replacement.assert_awaited_once_with(hydrate=True)
    if end == "shutdown":
        with pytest.raises(GroqApiError, match="unloaded"):
            await refresh
    else:
        with pytest.raises(asyncio.CancelledError):
            await refresh
    assert client._model_refresh is None


@pytest.mark.asyncio
async def test_repeated_cancellation_of_last_refresh_waiter_drains_detail(monkeypatch):
    client = GroqApiClient(Hass(), api_key="fake")
    entered, cleaning, release, finished = (asyncio.Event() for _ in range(4))

    async def request(_method, path, **_kwargs):
        if path == "/models":
            return {"data": [{"id": "custom-model"}]}
        assert path == "/models/custom-model"
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await release.wait()
            finished.set()

    monkeypatch.setattr(client, "_request_json", request)
    async with asyncio.timeout(3):
        refresh = asyncio.create_task(client.async_list_models())
        try:
            await entered.wait()
            refresh.cancel()
            await cleaning.wait()
            assert refresh.cancel()
            await asyncio.sleep(0)
            assert not refresh.done()
            assert not finished.is_set()
        finally:
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await refresh
            try:
                assert finished.is_set()
            finally:
                await client.async_shutdown()
        assert client._model_refresh is None


@pytest.mark.asyncio
async def test_shutdown_waits_for_already_cancelling_model_refresh(monkeypatch):
    client = GroqApiClient(Hass(), api_key="fake")
    entered, draining, release, cleaned = (asyncio.Event() for _ in range(4))

    async def request(_method, path, **_kwargs):
        if path == "/models":
            return {"data": [{"id": "custom-model"}]}
        assert path == "/models/custom-model"
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            draining.set()
            await release.wait()
            cleaned.set()

    monkeypatch.setattr(client, "_request_json", request)
    async with asyncio.timeout(3):
        refresh = asyncio.create_task(client.async_list_models())
        await entered.wait()
        refresh.cancel()
        await draining.wait()
        shutdown = asyncio.create_task(client.async_shutdown())
        try:
            await asyncio.sleep(0)
            assert not shutdown.done()
        finally:
            release.set()
            await shutdown
            with pytest.raises(asyncio.CancelledError):
                await refresh
        assert cleaned.is_set()
        assert client._model_refresh is None


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["shutdown", "replace"])
async def test_model_refresh_drains_every_detail_request(monkeypatch, action):
    client = GroqApiClient(Hass(), api_key="fake")
    started = asyncio.Event()
    slow_cleaning = asyncio.Event()
    release_slow = asyncio.Event()
    slow_finished = asyncio.Event()
    detail_tasks = {}
    catalog_requests = 0

    async def request(_method, path, **_kwargs):
        nonlocal catalog_requests
        if path == "/models":
            catalog_requests += 1
            if catalog_requests > 1:
                assert slow_finished.is_set()
                return {"data": []}
            return {"data": [{"id": "fast"}, {"id": "slow"}]}

        detail_tasks[path] = asyncio.current_task()
        if len(detail_tasks) == 2:
            started.set()
        try:
            await asyncio.Event().wait()
        finally:
            if path == "/models/slow":
                slow_cleaning.set()
                await release_slow.wait()
                slow_finished.set()

    monkeypatch.setattr(client, "_request_json", request)
    async with asyncio.timeout(3):
        refresh = asyncio.create_task(client.async_list_models())
        await started.wait()
        if action == "shutdown":
            operation = asyncio.create_task(client.async_shutdown())
        else:
            refresh.cancel()
            operation = asyncio.create_task(client.async_list_models())
        try:
            await slow_cleaning.wait()
            with pytest.raises(asyncio.CancelledError):
                await detail_tasks["/models/fast"]
            # Let the cancellation propagate through the worker and its waiters.
            for _ in range(10):
                await asyncio.sleep(0)
            assert not operation.done()
            assert client._model_refresh is not None
        finally:
            release_slow.set()
            await asyncio.gather(operation, refresh, return_exceptions=True)
        assert slow_finished.is_set()
        assert client._model_refresh is None
        if action == "shutdown":
            assert operation.result() is None
            with pytest.raises(GroqApiError, match="unloaded"):
                refresh.result()
        else:
            assert operation.result() == []
            with pytest.raises(asyncio.CancelledError):
                refresh.result()


@pytest.mark.asyncio
async def test_model_refresh_propagates_unexpected_detail_failure(monkeypatch):
    client = GroqApiClient(Hass(), api_key="fake")
    sibling_started = asyncio.Event()
    sibling_cleaning = asyncio.Event()
    release_sibling = asyncio.Event()
    sibling_finished = asyncio.Event()

    async def request(_method, path, **_kwargs):
        if path == "/models":
            return {"data": [{"id": "failing"}, {"id": "stalled"}]}
        if path == "/models/failing":
            await sibling_started.wait()
            raise RuntimeError("unexpected detail failure")
        sibling_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            sibling_cleaning.set()
            await release_sibling.wait()
            sibling_finished.set()

    monkeypatch.setattr(client, "_request_json", request)
    refresh = asyncio.create_task(client.async_list_models())
    try:
        await asyncio.wait_for(sibling_cleaning.wait(), 2)
        assert not refresh.done()
    finally:
        release_sibling.set()
        if not sibling_cleaning.is_set():
            refresh.cancel()
        await asyncio.wait_for(asyncio.gather(refresh, return_exceptions=True), 2)
    with pytest.raises(RuntimeError, match="unexpected detail failure"):
        refresh.result()
    assert sibling_finished.is_set()
    assert client._model_refresh is None


@pytest.mark.asyncio
async def test_cancelled_shutdown_preserves_model_detail_cleanup(monkeypatch):
    client = GroqApiClient(Hass(), api_key="fake")
    entered, cleaning, release, finished = (asyncio.Event() for _ in range(4))

    async def request(_method, path, **_kwargs):
        if path == "/models":
            return {"data": [{"id": "custom-model"}]}
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await release.wait()
            finished.set()

    monkeypatch.setattr(client, "_request_json", request)
    async with asyncio.timeout(3):
        refresh = asyncio.create_task(client.async_list_models())
        await entered.wait()
        shutdown = asyncio.create_task(client.async_shutdown())
        try:
            await cleaning.wait()
            for _ in range(2):
                shutdown.cancel()
                await asyncio.sleep(0)
            assert not shutdown.done()
            assert client._model_refresh is not None
        finally:
            release.set()
            await asyncio.gather(shutdown, refresh, return_exceptions=True)
        assert finished.is_set()
        assert client._model_refresh is None
        with pytest.raises(asyncio.CancelledError):
            shutdown.result()
        with pytest.raises(GroqApiError, match="unloaded"):
            refresh.result()


@pytest.mark.asyncio
@pytest.mark.parametrize("other_waiter", [False, True])
async def test_model_refresh_failure_is_retrieved_when_waiter_cancels(
    monkeypatch, other_waiter
):
    import gc
    import weakref

    client = GroqApiClient(Hass(), api_key="fake")
    loop = asyncio.get_running_loop()
    reported = []
    handler = loop.get_exception_handler()
    release = asyncio.Event()

    async def fetch(*, hydrate):
        assert hydrate
        await release.wait()
        waiter.cancel()
        raise GroqApiError("offline refresh failure")

    monkeypatch.setattr(client, "_async_list_models", fetch)
    loop.set_exception_handler(lambda _, context: reported.append(context["message"]))
    try:
        waiter = asyncio.create_task(client.async_list_models())
        await asyncio.sleep(0)
        worker_ref = weakref.ref(client._model_refresh.task)
        if other_waiter:
            remaining = asyncio.create_task(client.async_list_models())
            await asyncio.sleep(0)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        if other_waiter:
            with pytest.raises(GroqApiError, match="offline refresh failure"):
                await remaining
            del remaining
        assert client._model_refresh is None
        if not other_waiter:
            # Prove the task was collected so an unretrieved failure would report.
            gc.collect()
            await asyncio.sleep(0)
            assert worker_ref() is None
        assert reported == []
    finally:
        loop.set_exception_handler(handler)


@pytest.mark.asyncio
async def test_history_counts_only_messages_with_valid_content():
    messages = await _async_chat_log_messages(
        Hass(),
        GroqModelRegistry(),
        "fake",
        SimpleNamespace(
            content=[
                {"role": "user", "content": "old user"},
                {"role": "tool_result", "result": {"data": "missing identity"}},
                {"role": "assistant", "tool_calls": [{"tool_args": {}}]},
                {"role": "assistant", "content": "reply"},
            ]
        ),
        "current user",
    )
    assert [message["content"] for message in messages] == [
        "old user",
        "reply",
        "current user",
    ]


def test_normalized_tool_arguments_reject_json_encoded_strings():
    client = GroqApiClient(Hass(), api_key="fake")
    call = {
        "id": "call",
        "function": {"name": "Read", "arguments": json.dumps("{}")},
    }
    result = client._chat_result({"choices": [{"message": {"tool_calls": [call]}}]})
    with pytest.raises(HomeAssistantError, match="invalid tool arguments"):
        _result_tool_calls(result)


@pytest.mark.parametrize("wire_format", [True, False])
def test_tool_execution_cannot_mutate_native_trace_arguments(monkeypatch, wire_format):
    from custom_components.groq import chat

    def unexpected_copy(_value):
        pytest.fail("Wire JSON should be decoded instead of deep-copied")

    client = GroqApiClient(Hass(), api_key="fake")
    original = {"area": "Kitchen", "options": {"targets": ["light.kitchen"]}}
    encoded = json.dumps(original)
    arguments = encoded if wire_format else deepcopy(original)
    call = {"id": "call", "function": {"name": "Read", "arguments": arguments}}
    result = client._chat_result({"choices": [{"message": {"tool_calls": [call]}}]})
    trace = _assistant_native(result)
    if wire_format:
        monkeypatch.setattr(chat, "copy_json_object", unexpected_copy)

    (tool_input,) = _result_tool_calls(result)
    tool_input.tool_args["area"] = "kitchen_id"
    tool_input.tool_args["options"]["targets"].append("light.hall")

    function = trace["tool_calls"][0]["function"]
    if wire_format:
        assert function["arguments"] == encoded
        assert function["parsed_arguments"] == original
    else:
        assert function["arguments"] == original


@pytest.mark.parametrize("wire_format", [True, False])
def test_deeply_nested_tool_arguments_keep_execution_and_trace_isolated(wire_format):
    client = GroqApiClient(Hass(), api_key="fake")
    depth = 510
    encoded = '{"options":' + "[" * depth + '{"area":"Kitchen"}' + "]" * depth + "}"
    arguments = encoded if wire_format else json.loads(encoded)
    call = {"id": "call", "function": {"name": "Read", "arguments": arguments}}
    result = client._chat_result({"choices": [{"message": {"tool_calls": [call]}}]})
    (tool_input,) = _result_tool_calls(result)
    function = _assistant_native(result)["tool_calls"][0]["function"]
    source = function["parsed_arguments"] if wire_format else function["arguments"]
    original, execution = source["options"], tool_input.tool_args["options"]
    for _ in range(depth):
        original, execution = original[0], execution[0]
    assert execution == {"area": "Kitchen"}
    execution["area"] = "kitchen_id"
    assert original == {"area": "Kitchen"}


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_unload_during_request_encoding_prevents_dispatch(
    hass, monkeypatch, stream
):
    encoding, release = asyncio.Event(), asyncio.Event()

    async def executor(job, *args):
        encoding.set()
        await release.wait()
        return job(*args)

    def unexpected_request(*_args, **_kwargs):
        pytest.fail("retired client attempted to dispatch a request")

    monkeypatch.setattr(hass, "async_add_executor_job", executor)
    monkeypatch.setattr(aiohttp.ClientSession, "request", unexpected_request)

    async with aiohttp.ClientSession() as session:
        client = GroqApiClient(hass, api_key="fake", session=session)
        request = TextGenerationRequest(prompt="x" * 65536, model="fake")

        async def generate():
            if stream:
                async with aclosing(client.async_stream_chat(request)) as chunks:
                    await anext(chunks)
            else:
                await client.async_generate_text(request)

        task = asyncio.create_task(generate())
        try:
            async with asyncio.timeout(3):
                await encoding.wait()
                await client.async_shutdown()
                release.set()
                with pytest.raises(GroqApiError, match="unloaded"):
                    await task
            assert not session.closed
        finally:
            release.set()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("interruption", ["clear", "close", "replace"])
async def test_pending_large_cache_write_cannot_restore_stale_entry(
    hass, monkeypatch, interruption
):
    from custom_components.groq.prompt_cache import GroqPromptCache

    encoding, release = asyncio.Event(), asyncio.Event()

    async def executor(job, *args):
        encoding.set()
        await release.wait()
        return job(*args)

    monkeypatch.setattr(hass, "async_add_executor_job", executor)
    cache = GroqPromptCache()
    cache.set("key", {"text": "original"})
    task = asyncio.create_task(cache.async_set(hass, "key", {"text": "x" * 65536}))
    try:
        async with asyncio.timeout(3):
            await encoding.wait()
            if interruption == "clear":
                assert cache.clear() == 1
            elif interruption == "close":
                cache.close()
            else:
                await cache.async_set(hass, "key", {"text": "replacement"})
            release.set()
            await task
        if interruption == "replace":
            assert cache.get("key") == {"text": "replacement"}
        else:
            assert cache.size_bytes == 0
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("newer_finishes_first", [False, True])
async def test_overlapping_cache_writes_keep_latest_response(
    hass, monkeypatch, newer_finishes_first
):
    from custom_components.groq.prompt_cache import GroqPromptCache

    started = [asyncio.Event(), asyncio.Event()]
    release = [asyncio.Event(), asyncio.Event()]

    async def executor(job, value):
        index = value["index"]
        started[index].set()
        await release[index].wait()
        return job(value)

    monkeypatch.setattr(hass, "async_add_executor_job", executor)
    cache = GroqPromptCache()
    values = [{"index": i, "text": "x" * 65536} for i in range(2)]
    tasks = [
        asyncio.create_task(cache.async_set(hass, "key", value)) for value in values
    ]
    try:
        async with asyncio.timeout(3):
            await asyncio.gather(*(event.wait() for event in started))
            first = int(newer_finishes_first)
            release[first].set()
            await tasks[first]
            release[1 - first].set()
            await tasks[1 - first]
        assert cache.get("key") == values[1]
    finally:
        for event in release:
            event.set()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("replacement", ["evicted", "oversized"])
async def test_cache_does_not_resurrect_older_pending_response(
    hass, monkeypatch, replacement
):
    from custom_components.groq.prompt_cache import GroqPromptCache

    started, release = asyncio.Event(), asyncio.Event()

    async def executor(job, value):
        started.set()
        await release.wait()
        return job(value)

    monkeypatch.setattr(hass, "async_add_executor_job", executor)
    cache = GroqPromptCache(max_size=1)
    task = asyncio.create_task(cache.async_set(hass, "key", {"text": "x" * 65536}))
    try:
        async with asyncio.timeout(3):
            await started.wait()
            if replacement == "evicted":
                cache.set("key", {"text": "new"})
                cache.set("other", {"text": "keep"})
            else:
                cache.set("key", {"text": "x" * (2 * 1024 * 1024)})
            release.set()
            await task
        assert cache.get("key") is None
        assert cache.get("other") == (
            {"text": "keep"} if replacement == "evicted" else None
        )
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_cache_jobs_are_bounded_until_workers_finish(hass, monkeypatch):
    from custom_components.groq.prompt_cache import GroqPromptCache

    started, release = asyncio.Event(), asyncio.Event()
    submissions = []

    async def executor(job, value):
        submissions.append(value)
        if len(submissions) == 8:
            started.set()
        await release.wait()
        return job(value)

    monkeypatch.setattr(hass, "async_add_executor_job", executor)
    cache = GroqPromptCache()
    value = {"text": "x" * 65536}
    cache.set("read", value)
    workers = [
        asyncio.create_task(
            cache.async_get(hass, "read")
            if i % 2
            else cache.async_set(hass, str(i), value)
        )
        for i in range(8)
    ]
    try:
        async with asyncio.timeout(3):
            await started.wait()
            workers[0].cancel()
            with pytest.raises(asyncio.CancelledError):
                await workers[0]
            assert await cache.async_get(hass, "read") is None
            await cache.async_set(hass, "bypassed", value)
            assert len(submissions) == 8
            assert cache.get("bypassed") is None
            release.set()
            await asyncio.gather(*workers[1:])
            assert await cache.async_get(hass, "read") == value
    finally:
        release.set()
        await asyncio.gather(*workers, return_exceptions=True)


@pytest.mark.asyncio
async def test_closed_client_does_not_publish_completed_model_refresh(monkeypatch):
    client = GroqApiClient(Hass(), api_key="fake")
    model = GroqModelRegistry().all_models()[0]

    async def complete_then_close(*, hydrate):
        assert hydrate
        asyncio.create_task(client.async_shutdown())
        return [model]

    monkeypatch.setattr(client, "_async_list_models", complete_then_close)
    with pytest.raises(GroqApiError, match="unloaded"):
        await client.async_list_models()
