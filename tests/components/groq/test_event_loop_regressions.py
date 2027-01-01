"""Regression coverage for cooperative stream processing and large JSON decode."""

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import aclosing
from threading import Event
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from homeassistant.components import conversation
from homeassistant.components.ai_task import GenDataTask
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm
from homeassistant.helpers.chat_session import async_get_chat_session

from custom_components.groq import ai_task, api
from custom_components.groq.errors import GroqResponseError

from .test_foundation import DummyEntry
from .test_tool_turn_lifecycle import ToolSession, fixture_tool_api, tool_turn
from .test_transport_architecture import Response, Session


class BufferedResponse(Response):
    """Yield immediately available slices as an aiohttp response can."""

    max_fragment_size: int | None = None

    async def iter_chunked(self, size):
        if self.max_fragment_size is not None:
            size = min(size, self.max_fragment_size)
        for start in range(0, len(self.body), size):
            yield self.body[start : start + size]


@pytest.mark.asyncio
async def test_fragmented_body_yields_before_draining() -> None:
    body = bytes(range(256)) * 4
    received = 0
    observed: list[int] = []
    loop = asyncio.get_running_loop()

    class FragmentedBody(Response):
        async def iter_chunked(self, _size: int) -> AsyncIterator[bytes]:
            nonlocal received
            for byte in body:
                if received in (0, len(body) // 2):
                    loop.call_soon(lambda: observed.append(received))
                received += 1
                yield bytes([byte])

    response = FragmentedBody()
    assert await api._read_limited_response(response, len(body), "audio") == body
    assert 0 < observed[0] <= len(body) // 2 < observed[1] < len(body)


@pytest.mark.asyncio
async def test_body_cancellation_closes_response(hass: HomeAssistant) -> None:
    response = BufferedResponse(body=b"x" * 1024)
    response.max_fragment_size = 1
    client = api.GroqApiClient(hass, api_key="fake", session=Session(response))
    task = asyncio.create_task(client._request_json("GET", "/models"))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert response.closed


@pytest.mark.asyncio
@pytest.mark.parametrize(("line_size", "fragment_size"), [(1025, 1), (131073, 16384)])
async def test_fragmented_stream_yields_while_framing_first_line(
    line_size, fragment_size
):
    data = b"x" * (line_size - 1) + b"\n"
    observed = []
    received_chunks = 0

    class FragmentedResponse(Response):
        async def iter_chunked(self, _size):
            nonlocal received_chunks
            for offset in range(0, len(data), fragment_size):
                received_chunks += 1
                yield data[offset : offset + fragment_size]

    asyncio.get_running_loop().call_soon(lambda: observed.append(received_chunks))
    async with aclosing(
        api._iter_limited_response_lines(FragmentedResponse(), line_size, "stream")
    ) as lines:
        assert await anext(lines) == data
        assert observed and 0 < observed[0] < received_chunks


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("count", "content_size", "fragment_size"),
    [(512, 1, None), (16, 16384, None), (16, 128, 1)],
)
async def test_buffered_stream_yields_before_draining(
    hass, count, content_size, fragment_size
):
    chunks = [str(i) + "x" * content_size for i in range(count)]
    events = [
        f"data: {json.dumps({'choices': [{'delta': {'content': chunk}}]})}\n\n"
        for chunk in chunks
    ]
    response = BufferedResponse(body=("".join(events) + "data: [DONE]\n\n").encode())
    response.max_fragment_size = fragment_size
    client = api.GroqApiClient(hass, api_key="fake", session=Session(response))
    received = []
    counts = []
    asyncio.get_running_loop().call_soon(lambda: counts.append(len(received)))
    async with aclosing(
        client.async_stream_text(api.TextGenerationRequest(prompt="test", model="test"))
    ) as stream:
        async for chunk in stream:
            received.append(chunk)

    assert received == chunks
    assert counts and 0 < counts[0] < len(chunks)
    assert response.closed


@pytest.mark.asyncio
async def test_buffered_stream_cancellation_at_checkpoint_closes_response(hass):
    event = b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n'
    response = BufferedResponse(body=event * 512 + b"data: [DONE]\n\n")
    client = api.GroqApiClient(hass, api_key="fake", session=Session(response))

    async def consume():
        task = asyncio.current_task()
        asyncio.get_running_loop().call_soon(task.cancel)
        async with aclosing(
            client.async_stream_text(
                api.TextGenerationRequest(prompt="test", model="test")
            )
        ) as stream:
            async for _ in stream:
                pass

    task = asyncio.create_task(consume())
    with pytest.raises(asyncio.CancelledError):
        await task
    assert response.closed


class RecordingExecutor:
    """Record and execute the jobs the integration submits to Home Assistant."""

    def __init__(self):
        self.calls = []

    async def async_add_executor_job(self, target, *args):
        self.calls.append((target, args))
        return await asyncio.to_thread(target, *args)


@pytest.fixture
def executor() -> RecordingExecutor:
    return RecordingExecutor()


@pytest.fixture
def client(executor: RecordingExecutor) -> api.GroqApiClient:
    return api.GroqApiClient(executor, api_key="fixture")


_FIRST_URL = "https://example.org/a"
_LAST_URL = "https://example.org/b"
_DUPLICATE_URLS = [_FIRST_URL] * 5000 + [_LAST_URL]
_SHORT_RESULTS = [_FIRST_URL] + ["x"] * 5000 + [_LAST_URL]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("top_level", "fields", "expected_jobs"),
    [
        pytest.param({"citations": _DUPLICATE_URLS}, {}, 1, id="top-level"),
        pytest.param(
            {},
            {"executed_tools": [{"search_results": {"results": _SHORT_RESULTS}}]},
            1,
            id="search",
        ),
        pytest.param(
            {},
            {"executed_tools": [{"browser_results": _SHORT_RESULTS}]},
            1,
            id="browser",
        ),
        pytest.param(
            {"citations": _DUPLICATE_URLS},
            {"citations": [_FIRST_URL, _LAST_URL]},
            0,
            id="message-override",
        ),
        pytest.param(
            {},
            {"citations": [_FIRST_URL] + [" " * 4000] * 5 + [_LAST_URL]},
            1,
            id="long-urls",
        ),
        pytest.param(
            {},
            {
                "executed_tools": [{}] * 5000
                + [{"browser_results": [_FIRST_URL, _LAST_URL]}]
            },
            1,
            id="many-tools",
        ),
    ],
)
async def test_citation_processing_preserves_late_sources(
    client: api.GroqApiClient,
    executor: RecordingExecutor,
    top_level: dict[str, Any],
    fields: dict[str, Any],
    expected_jobs: int,
) -> None:
    payload = {**top_level, "choices": [{"message": {"content": "reply", **fields}}]}
    result = await client._async_chat_result(payload, None)
    assert len(executor.calls) == expected_jobs
    assert [item["url"] for item in result.citations] == [_FIRST_URL, _LAST_URL]


@pytest.mark.asyncio
async def test_offloaded_annotations_reuse_parsed_arguments(
    client: api.GroqApiClient, executor: RecordingExecutor
) -> None:
    message = {
        "annotations": _DUPLICATE_URLS,
        "tool_calls": [{"id": "call", "function": {"name": "Read", "arguments": "{}"}}],
    }
    parsed: dict[str, dict[str, Any]] = {"call": {}}
    result = await client._async_chat_result(
        {"choices": [{"message": message}]}, None, parsed_arguments=parsed
    )
    assert len(executor.calls) == 1
    assert [item["url"] for item in result.citations] == [_FIRST_URL, _LAST_URL]
    assert result.tool_calls[0]["function"]["parsed_arguments"] is parsed["call"]


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", [1, "x" * 5000], ids=["number", "string"])
async def test_malformed_executed_tools_are_ignored(
    client: api.GroqApiClient, executor: RecordingExecutor, invalid: int | str
) -> None:
    payload = {
        "choices": [{"message": {"content": "reply", "executed_tools": invalid}}]
    }
    result = await client._async_chat_result(payload, None)
    assert result.citations == []
    assert not executor.calls


@pytest.fixture
async def hass_executor(
    hass: HomeAssistant, executor: RecordingExecutor, monkeypatch: pytest.MonkeyPatch
) -> RecordingExecutor:
    monkeypatch.setattr(hass, "async_add_executor_job", executor.async_add_executor_job)
    return executor


@pytest.mark.asyncio
async def test_stream_offloads_nested_citations(
    hass: HomeAssistant, hass_executor: RecordingExecutor
) -> None:
    url = "https://example.org/source"
    delta = {"executed_tools": [{"browser_results": ["x"] * 5000 + [url]}]}
    event = json.dumps({"choices": [{"delta": delta, "finish_reason": "stop"}]})
    response = BufferedResponse(body=f"data: {event}\n\ndata: [DONE]\n\n".encode())
    client = api.GroqApiClient(hass, api_key="fixture", session=Session(response))
    request = api.TextGenerationRequest(prompt="test", model="test")
    async with aclosing(client.async_stream_chat(request)) as stream:
        (result,) = [chunk async for chunk in stream]
    assert result.citations == [{"url": url, "title": ""}]
    assert len(hass_executor.calls) == 1
    assert response.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["valid", "malformed", "wrong_shape"])
async def test_structured_api_offloads_large_inner_json(hass, monkeypatch, outcome):
    content = '["' + "x" * 65536 + ("" if outcome == "malformed" else '"]')
    body = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
    response = BufferedResponse(body=body)
    loop = asyncio.get_running_loop()
    checkpoint = Event()
    executor = RecordingExecutor()

    def decode_after_checkpoint(value):
        # A ready loop callback can run while the worker job is pending.
        assert checkpoint.wait(3)
        return json.loads(value)

    async def schedule_job(target, *args):
        if target is json.loads:
            loop.call_soon(checkpoint.set)
            target = decode_after_checkpoint
        return await executor.async_add_executor_job(target, *args)

    monkeypatch.setattr(hass, "async_add_executor_job", schedule_job)
    client = api.GroqApiClient(hass, api_key="fake", session=Session(response))
    request = api.StructuredGenerationRequest(
        prompt="test",
        model="test",
        schema={"type": "object"} if outcome == "wrong_shape" else None,
    )
    if outcome == "malformed":
        with pytest.raises(GroqResponseError, match="structured response"):
            await client.async_generate_structured(request)
    elif outcome == "wrong_shape":
        with pytest.raises(HomeAssistantError, match="requested structure") as error:
            await client.async_generate_structured(request)
        assert error.value.translation_key == "structured_response_invalid"
    else:
        assert (await client.async_generate_structured(request))["data"] == [
            "x" * 65536
        ]
    assert response.closed
    assert (decode_after_checkpoint, (content,)) in executor.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("use_tools", [False, True])
@pytest.mark.parametrize("valid", [True, False])
async def test_ai_task_offloads_large_fenced_json(
    hass: HomeAssistant,
    monkeypatch: pytest.MonkeyPatch,
    hass_executor: RecordingExecutor,
    use_tools: bool,
    valid: bool,
) -> None:
    schema = {"type": "string"}
    content = '```json\n"' + "x" * 65536
    content += ('"' if valid else "") + "\n```"
    tools_called = []

    async def run_tool(tool_input):
        tools_called.append(tool_input.id)
        return llm.ToolResult(data={"ready": True})

    final_round = 2 if use_tools else 1
    session = ToolSession(int(use_tools), final_round=final_round, final_text=content)
    client = api.GroqApiClient(hass, api_key="fake", session=session)
    model = "openai/gpt-oss-20b" if use_tools else "llama-3.1-8b-instant"
    entity = ai_task.GroqAITaskEntity(
        hass,
        DummyEntry(),
        {"model": model, "schema": schema, "structured_outputs": True},
        client,
    )
    entity.platform = SimpleNamespace(domain="groq")
    entity.entity_id = "ai_task.fixture"
    monkeypatch.setattr(entity, "async_write_ha_state", Mock())
    task = GenDataTask(
        name="fixture",
        instructions="Return text",
        llm_api=fixture_tool_api(hass, "large_json", run_tool) if use_tools else None,
    )
    with async_get_chat_session(hass, context=None) as chat_session:
        if valid:
            result = await entity.internal_async_generate_data(chat_session, task)
            assert result.data == "x" * 65536
            with conversation.async_get_chat_log(hass, chat_session) as log:
                assert log.content[-1].content == content
        else:
            with pytest.raises(HomeAssistantError, match="requested structure"):
                await entity.internal_async_generate_data(chat_session, task)

    assert (ai_task._decode_json_text, (content,)) in hass_executor.calls
    assert len(session.requests) == final_round
    assert all(response.closed for response in session.responses)
    if use_tools:
        assert tools_called == ["1-0"]
        assert session.requests[-1]["messages"][-1]["role"] == "tool"
    else:
        assert not tools_called


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", ["assist", "assist_stream", "ai_task"])
@pytest.mark.parametrize("size", [4096, 65536, 1024 * 1024])
async def test_tool_only_completion_prepares_arguments_in_size_appropriate_context(
    hass, monkeypatch, platform, size
):
    content = "x" * size
    arguments = json.dumps({"unused": content})
    decodes = []
    running = asyncio.get_running_loop()
    original_loads = json.loads

    def observe_decode(value, *args, **kwargs):
        if isinstance(value, str) and value == arguments:
            try:
                on_loop = asyncio.get_running_loop() is running
            except RuntimeError:
                on_loop = False
            decodes.append(on_loop)
            if not on_loop:
                checkpoint = Event()
                running.call_soon_threadsafe(checkpoint.set)
                assert checkpoint.wait(3)
        return original_loads(value, *args, **kwargs)

    class ArgumentSession(ToolSession):
        def request(self, method, url, **kwargs):
            response = super().request(method, url, **kwargs)
            if len(self.requests) == 1:
                if kwargs["json"].get("stream"):
                    lines = [line for line in response.body.splitlines() if line]
                    event = original_loads(lines[1].removeprefix(b"data: "))
                    event["choices"][0]["delta"]["tool_calls"][0]["function"][
                        "arguments"
                    ] = arguments
                    response.body = (
                        f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode()
                    )
                    self.responses[-1] = response = BufferedResponse(body=response.body)
                else:
                    payload = original_loads(response.body)
                    message = payload["choices"][0]["message"]
                    message["content"] = None
                    message["tool_calls"][0]["function"]["arguments"] = arguments
                    response.body = json.dumps(payload).encode()
            return response

    async def run_tool(tool_input):
        assert tool_input.tool_args.pop("unused") == content
        return llm.ToolResult(data={"ok": True})

    monkeypatch.setattr(json, "loads", observe_decode)
    session = ArgumentSession(1, final_round=2)
    turn, log = tool_turn(hass, platform, session, run_tool)
    await turn()
    assert decodes == [size < 65536] * 2
    assistant = next(item for item in log.content if item.role == "assistant")
    assert (
        assistant.native["tool_calls"][0]["function"]["parsed_arguments"]["unused"]
        == content
    )
    assert all(response.closed for response in session.responses)


@pytest.mark.parametrize("object_form", [False, True])
@pytest.mark.parametrize("difference", [0, 1, 10])
def test_equivalent_tool_arguments_share_character_limit(object_form, difference):
    overhead = len(json.dumps({"unused": ""}, separators=(",", ":")))
    characters = api.MAX_TOOL_ARGUMENT_CHARS - overhead + difference
    argument = {"unused": "x" * characters}
    wire = json.dumps(argument, separators=(",", ":"))
    payload = {
        "choices": [
            {
                "message": {
                    "tool_calls": [
                        {
                            "id": "call",
                            "function": {
                                "name": "Fixture",
                                "arguments": argument if object_form else wire,
                            },
                        }
                    ]
                }
            }
        ]
    }
    if difference:
        with pytest.raises(GroqResponseError, match="tool arguments exceeded"):
            api.extract_tool_calls(payload)
    else:
        calls = api.extract_tool_calls(payload)
        assert calls is not None
        assert calls[0]["function"]["arguments"] == (argument if object_form else wire)


@pytest.mark.parametrize("count", [24_000, 800_000])
def test_dense_object_arguments_account_for_json_separators(count):
    argument = {"values": [""] * count}
    size = len(json.dumps(argument, separators=(",", ":")))
    tool_calls = [
        {"id": "call", "function": {"name": "Fixture", "arguments": argument}}
    ]
    payload = {"choices": [{"message": {"tool_calls": tool_calls}}]}
    if size > api.MAX_TOOL_ARGUMENT_CHARS:
        with pytest.raises(GroqResponseError, match="tool arguments exceeded"):
            api.extract_tool_calls(payload)
    else:
        assert size > api.JSON_EXECUTOR_THRESHOLD
        assert api.large_tool_arguments(tool_calls)
        assert api.extract_tool_calls(payload) == tool_calls
