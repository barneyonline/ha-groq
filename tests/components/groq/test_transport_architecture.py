"""Behavioral regressions for transport, cache and media ownership."""

import asyncio
import json
import math
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest
from homeassistant.exceptions import ConfigEntryAuthFailed, HomeAssistantError

from custom_components.groq import (
    api,
    attachments,
    audio_files,
    flow_schemas,
    prompt_cache,
    tts,
)
from custom_components.groq.api import (
    GroqApiClient,
    SpeechRequest,
    TextGenerationRequest,
)
from custom_components.groq.errors import (
    GroqApiError,
    GroqRateLimitExceeded,
    safe_error_payload,
)
from custom_components.groq.model_registry import GroqModel
from custom_components.groq.rate_limit import (
    GroqRateLimiter,
    GroqRateLimitInfo,
    _duration_seconds,
    _guard_delay_seconds,
)
from custom_components.groq.tts import _normalize_sample_rate, _normalize_speed
from custom_components.groq.usage import GroqUsage

from .unit_helpers import unit_hass_data


class Hass:
    def __init__(self):
        self.data = unit_hass_data()

    async def async_add_executor_job(self, func, *args):
        return await asyncio.to_thread(func, *args)


@pytest.mark.parametrize("value", [float("inf"), float("nan"), 16000.5])
def test_invalid_numeric_tts_defaults_remain_selector_safe(value):
    assert flow_schemas._sample_rate_default({"sample_rate": value}) is None
    assert flow_schemas._speed_default({"speed": value}) == 1.0


@pytest.mark.asyncio
async def test_ffmpeg_pipe_failure_kills_and_reaps_process():
    stdout, stderr = asyncio.StreamReader(), asyncio.StreamReader()
    stdout.feed_eof()
    stderr.feed_eof()
    process = SimpleNamespace(
        returncode=None,
        kill=Mock(),
        wait=AsyncMock(),
        stdin=Mock(),
        stdout=stdout,
        stderr=stderr,
    )
    with (
        patch.object(tts.asyncio, "create_subprocess_exec", return_value=process),
        patch.object(
            tts, "async_communicate_audio", side_effect=OSError("broken pipe")
        ),
        pytest.raises(HomeAssistantError, match="pipe I/O"),
    ):
        await tts.GroqTTSEntity._async_execute_ffmpeg(
            SimpleNamespace(), ["ffmpeg"], create_repair=False
        )
    process.kill.assert_called_once()
    process.stdin.close.assert_called_once()
    process.wait.assert_awaited_once()


class Response:
    def __init__(self, status=200, body=b"{}", headers=None):
        self.status = status
        self.body = body
        self.headers = headers or {}
        self.content = self
        self.closed = False

    async def iter_chunked(self, _size):
        yield self.body

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        self.closed = True


class Session:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def request(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.response


async def perform(client, transport, *, service_id="service"):
    kwargs = {
        "json_payload": {"model": "model"},
        "repair_service_id": service_id,
        "repair_subentry_id": "subentry",
    }
    if transport == "stream":
        return [
            event
            async for event in client._request_stream(
                "POST", "/chat/completions", **kwargs
            )
        ]
    if transport == "audio":
        return await client._request_audio("POST", "/audio/speech", **kwargs)
    return await client._request_json("POST", "/chat/completions", **kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["json", "stream", "audio"])
@pytest.mark.parametrize(
    "code", ["model_permission_blocked_org", "model_permission_blocked_project"]
)
async def test_permission_failure_is_model_scoped_not_reauth(transport, code):
    response = Response(
        403,
        json.dumps(
            {
                "error": {
                    "type": "permissions_error",
                    "code": code,
                    "message": "echoed private prompt",
                }
            }
        ).encode(),
    )
    reauth = []
    client = GroqApiClient(
        Hass(),
        api_key="key",
        session=Session(response),
        entry_id="account",
        auth_failure_callback=lambda: reauth.append(True),
    )
    with (
        patch.object(api, "async_create_model_access_issue") as create,
        pytest.raises(GroqApiError) as caught,
    ):
        await perform(client, transport)
    assert caught.value.status == 403
    assert caught.value.error_type == "permissions_error"
    assert "echoed" not in str(caught.value)
    assert caught.value.payload == {
        "error": {"type": "permissions_error", "code": code}
    }
    create.assert_called_once_with(
        client._hass,
        "model",
        "service",
        entry_id="account",
        subentry_id="subentry",
        reason="permissions",
    )
    assert not reauth
    assert response.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["json", "stream", "audio"])
@pytest.mark.parametrize("status", [401, 403])
async def test_unknown_auth_failure_preserves_reauth(transport, status):
    response = Response(status, b"not json")
    reauth = []
    client = GroqApiClient(
        Hass(),
        api_key="key",
        session=Session(response),
        auth_failure_callback=lambda: reauth.append(True),
    )
    with pytest.raises(ConfigEntryAuthFailed):
        await perform(client, transport)
    assert reauth == [True]
    assert response.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["json", "stream", "audio"])
@pytest.mark.parametrize("body", [b"", b"upstream unavailable", b"[]", b"{bad"])
@pytest.mark.parametrize("status", [429, 503])
async def test_http_error_classification_survives_malformed_body(
    transport, body, status
):
    response = Response(status, body, {"retry-after": "3"})
    client = GroqApiClient(Hass(), api_key="key", session=Session(response))
    with pytest.raises(GroqApiError) as caught:
        await perform(client, transport)
    assert caught.value.status == status
    assert response.closed
    if status == 429:
        assert isinstance(caught.value, GroqRateLimitExceeded)
        assert caught.value.retry_after == "3"
    else:
        assert not client.available


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body, message",
    [
        (b"data: \xff\n", "UTF-8"),
        (b'data: {"choices":[{"delta":{"content":"partial"}}]}\n', "before completion"),
        (b'data: {"error":{"message":"private","type":"server_error"}}\n', "HTTP 200"),
    ],
)
async def test_bad_stream_cannot_be_success(body, message):
    response = Response(body=body)
    client = GroqApiClient(Hass(), api_key="key", session=Session(response))
    with pytest.raises(GroqApiError, match=message):
        await perform(client, "stream")
    assert response.closed


@pytest.mark.asyncio
async def test_stream_finish_reason_and_matching_repair_recovery():
    response = Response(body=b'data: {"choices":[{"finish_reason":"stop"}]}\n')
    client = GroqApiClient(
        Hass(), api_key="key", session=Session(response), entry_id="account"
    )
    with patch.object(api, "async_delete_model_access_issue") as clear:
        assert len(await perform(client, "stream")) == 1
    clear.assert_called_once_with(
        client._hass, "model", "service", entry_id="account", subentry_id="subentry"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("chunk_size", [1, 2, 7, 31, 4096])
@pytest.mark.parametrize("ending", [b"\n", b"\r\n", b""])
async def test_stream_reassembles_arbitrary_transport_fragments(chunk_size, ending):
    text = "Café 🌞"
    event = json.dumps(
        {"choices": [{"delta": {"content": text}}]}, ensure_ascii=False
    ).encode()
    body = b": keepalive\r\n\r\ndata: " + event + b"\r\n\r\ndata: [DONE]" + ending

    class FragmentedResponse(Response):
        async def iter_chunked(self, _size):
            for offset in range(0, len(self.body), chunk_size):
                yield self.body[offset : offset + chunk_size]

    response = FragmentedResponse(body=body)
    client = GroqApiClient(Hass(), api_key="key", session=Session(response))
    chunks = [
        chunk
        async for chunk in client.async_stream_text(
            TextGenerationRequest(prompt="Hello", model="model")
        )
    ]
    assert chunks == [text]
    assert response.closed


@pytest.mark.asyncio
async def test_fragmented_stream_enforces_cumulative_byte_limit(monkeypatch):
    chunks = (b":123\n", b":456\n", b"data: ", b"[DONE]\n")
    consumed = []

    class FragmentedResponse(Response):
        async def iter_chunked(self, _size):
            for chunk in chunks:
                consumed.append(chunk)
                yield chunk

    response = FragmentedResponse()
    client = GroqApiClient(Hass(), api_key="key", session=Session(response))
    monkeypatch.setattr(api, "MAX_STREAM_RESPONSE_BYTES", 9)
    with pytest.raises(GroqApiError, match="response byte limit"):
        await perform(client, "stream")
    # Every chunk is below the limit; the second takes the total to ten bytes.
    assert consumed == list(chunks[:2])
    assert response.closed


@pytest.mark.parametrize(
    "value, expected",
    [
        ("2m59.56s", 180),
        ("1h2m3s4ms", 3724),
        ("7.66s", 8),
        ("250ms", 1),
        (" 3.1 ", 4),
        ("0", 1),
        ("-1", None),
        ("inf", None),
        ("nan", None),
        ("infs", None),
        ("nans", None),
        ("2mgarbage3s", None),
        ("", None),
        ("2m3", None),
    ],
)
def test_duration_headers(value, expected):
    assert _duration_seconds(value) == expected


def test_guard_uses_only_exhausted_windows_and_preserves_longer_block(monkeypatch):
    assert (
        _guard_delay_seconds(
            GroqRateLimitInfo(
                remaining_requests="1",
                remaining_tokens="0",
                reset_requests="2h",
                reset_tokens="7.66s",
            )
        )
        == 8
    )
    assert (
        _guard_delay_seconds(
            GroqRateLimitInfo(
                retry_after="bad", remaining_requests="0", reset_requests="2m59.56s"
            )
        )
        == 180
    )
    assert (
        _guard_delay_seconds(
            GroqRateLimitInfo(
                remaining_requests="0", remaining_tokens="0", reset_tokens="3s"
            )
        )
        == 60
    )
    limiter = GroqRateLimiter()
    monkeypatch.setattr("custom_components.groq.rate_limit.time.monotonic", lambda: 0)
    limiter.update_from_headers("service", {"retry-after": "10"})
    limiter.update_from_headers("service", {"retry-after": "2"})
    monkeypatch.setattr("custom_components.groq.rate_limit.time.monotonic", lambda: 1.1)
    with pytest.raises(GroqRateLimitExceeded) as caught:
        limiter.raise_if_blocked("service")
    assert caught.value.retry_after == "9"


def test_error_metadata_never_echoes_provider_content():
    secret = "private input api_key=synthetic"
    for payload in [
        None,
        [],
        {"request": secret},
        {"error": secret},
        {"error": {"message": secret, "type": secret, "code": secret}},
    ]:
        assert safe_error_payload(payload) == {}
        error = GroqApiClient._api_error(500, payload)
        assert secret not in str(error)
        assert error.payload == {}
    assert safe_error_payload({"error": {"type": "a" * 65, "code": "bad\n"}}) == {}


def test_prompt_cache_owns_nested_values_and_enforces_bytes(monkeypatch):
    cache = prompt_cache.GroqPromptCache(max_size=3, max_bytes=70)
    original = {"data": {"items": [1]}}
    cache.set("a", original)
    original["data"]["items"].append(2)
    result = cache.get("a")
    result["data"]["items"].append(3)
    assert cache.get("a") == {"data": {"items": [1]}}
    first_size = cache.size_bytes
    cache.set("a", {"data": "x"})
    assert cache.size_bytes < first_size
    cache.set("b", {"data": "b" * 30})
    cache.set("c", {"data": "c" * 30})
    assert cache.size_bytes <= 70
    assert cache.get("a") is None
    cache.set("c", {"data": "z" * 100})
    assert cache.get("c") is None
    cache.clear()
    assert cache.size_bytes == 0
    disabled = prompt_cache.GroqPromptCache(max_bytes=0)
    disabled.set("a", {"x": 1})
    assert disabled.size == 0


def test_expired_entries_are_removed_before_live_eviction(monkeypatch):
    now = [0]
    monkeypatch.setattr(prompt_cache, "monotonic", lambda: now[0])
    cache = prompt_cache.GroqPromptCache(max_size=2)
    cache.set("live", {"v": 1}, ttl=50)
    cache.set("expired", {"v": 2}, ttl=1)
    now[0] = 2
    cache.set("new", {"v": 3})
    assert cache.get("live") == {"v": 1}
    assert cache.get("expired") is None
    assert cache.size == 2


def test_prompt_cache_entry_cap_accounts_for_json_escaping(monkeypatch):
    monkeypatch.setattr(prompt_cache, "MAX_PROMPT_CACHE_ENTRY_BYTES", 128)
    cache = prompt_cache.GroqPromptCache()
    cache.set("key", {"text": "small"})
    assert cache.get("key") == {"text": "small"}
    cache.set("key", {"text": "\n" * 65})
    assert cache.get("key") is None
    assert cache.size_bytes == 0


@pytest.mark.parametrize("value", ["nan", float("nan"), "inf", -float("inf")])
def test_tts_rejects_nonfinite_speed(value):
    with pytest.raises(ValueError):
        _normalize_speed(value)


@pytest.mark.parametrize("value", [24000.5, "24000.5", math.inf, math.nan])
def test_tts_rejects_nonintegral_rate(value):
    with pytest.raises(ValueError):
        _normalize_sample_rate(value)


def test_attachment_read_is_bounded(tmp_path):
    path = tmp_path / "image.png"
    path.write_bytes(b"123456")
    assert attachments.read_bounded_file(path, 6) == b"123456"
    with patch.object(Path, "open") as opened:
        opened.return_value.__enter__.return_value.read.return_value = b"123456"
        with pytest.raises(ValueError):
            attachments.read_bounded_file(path, 5)
        opened.return_value.__enter__.return_value.read.assert_called_once_with(6)
    with (
        patch.object(attachments, "read_bounded_file", side_effect=PermissionError),
        pytest.raises(HomeAssistantError),
    ):
        attachments._read_attachment_group(
            (("image/png", path),),
            attachments.MAX_IMAGE_ATTACHMENT_TOTAL_BYTES,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_during", ["create", "write", "body"])
async def test_temp_audio_files_are_cleaned_after_cancellation(
    tmp_path, monkeypatch, cancel_during
):
    started, release = Event(), Event()
    real_write = Path.write_bytes
    directory = tmp_path / "audio"

    def mkdtemp(*_args):
        directory.mkdir()
        if cancel_during == "create":
            started.set()
            release.wait(3)
        return str(directory)

    def write(path, value):
        if cancel_during == "write":
            started.set()
            release.wait(3)
        return real_write(path, value)

    monkeypatch.setattr(audio_files.tempfile, "mkdtemp", mkdtemp)
    monkeypatch.setattr(Path, "write_bytes", write)

    async def chunks():
        yield b"audio"

    async def use():
        async with audio_files.async_audio_chunk_paths(Hass(), chunks()) as paths:
            assert Path(paths[0]).exists()
            started.set()
            await asyncio.Event().wait()

    task = asyncio.create_task(use())
    assert await asyncio.to_thread(started.wait, 3)
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not directory.exists()


@pytest.mark.asyncio
async def test_audio_write_failure_closes_source_and_cleans_directory(
    tmp_path, monkeypatch
):
    directory = tmp_path / "audio"
    directory.mkdir()
    monkeypatch.setattr(audio_files.tempfile, "mkdtemp", lambda *_: str(directory))
    closed = False

    async def chunks():
        nonlocal closed
        try:
            yield b"audio"
        finally:
            closed = True

    with patch.object(Path, "write_bytes", side_effect=OSError), pytest.raises(OSError):
        async with audio_files.async_audio_chunk_paths(Hass(), chunks()):
            pytest.fail("Unexpected stitch")
    assert closed
    assert not directory.exists()


@pytest.mark.asyncio
async def test_duplicate_speech_is_coalesced_and_one_cancel_preserves_other():
    started, release = asyncio.Event(), asyncio.Event()
    client = GroqApiClient(Hass(), api_key="key")
    request = SpeechRequest(text="hello", model="custom", voice="voice")

    async def produce(_request):
        started.set()
        await release.wait()
        return b"audio"

    with patch.object(
        client, "_async_synthesize_speech", side_effect=produce
    ) as synthesis:
        first = asyncio.create_task(client.async_synthesize_speech(request))
        await started.wait()
        second = asyncio.create_task(client.async_synthesize_speech(request))
        await asyncio.sleep(0)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        release.set()
        assert await second == b"audio"
    assert synthesis.call_count == 1
    assert not client._speech_inflight


@pytest.mark.asyncio
async def test_shutdown_and_last_waiter_cancel_stop_owned_speech():
    for shutdown in (False, True):
        started = asyncio.Event()
        client = GroqApiClient(Hass(), api_key="key")

        async def produce(_request, started=started):
            started.set()
            await asyncio.Event().wait()

        with patch.object(client, "_async_synthesize_speech", side_effect=produce):
            task = asyncio.create_task(
                client.async_synthesize_speech(
                    SpeechRequest(text="x", model="custom", voice="v")
                )
            )
            await started.wait()
            if shutdown:
                await client.async_shutdown()
            else:
                task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert not client._speech_inflight
        await client.async_shutdown()
        with pytest.raises(GroqApiError, match="unloaded"):
            await client.async_synthesize_speech(
                SpeechRequest(text="x", model="custom", voice="v")
            )


@pytest.mark.asyncio
async def test_speech_cache_global_budget_and_credential_namespaces(monkeypatch):
    monkeypatch.setattr(api, "MAX_SPEECH_CACHE_BYTES", 35)
    client = GroqApiClient(Hass(), api_key="key")
    with patch.object(client, "_request_audio", return_value=b"12345") as request_audio:
        first = SpeechRequest(text="a", model="custom", voice="v", service_id="one")
        second = SpeechRequest(text="b", model="custom", voice="v", service_id="two")
        await client.async_synthesize_speech(first)
        await client.async_synthesize_speech(first)
        assert request_audio.call_count == 1
        await client.async_synthesize_speech(second)
        assert client._speech_cache_bytes == 19
        await client.async_synthesize_speech(first)
        assert request_audio.call_count == 3
        assert client._speech_namespace(
            SpeechRequest(text="a", model="custom", voice="v", api_key="override")
        ) != client._speech_namespace(first)
    with patch.object(client, "_request_audio", return_value=b"x" * 36):
        await client.async_synthesize_speech(second)
        assert "two" not in client._speech_caches
    await client.async_shutdown()
    assert client._speech_cache_bytes == 0


def test_credential_cache_identity_is_stable_only_within_one_client():
    first = GroqApiClient(Hass(), api_key="account-key")
    second = GroqApiClient(Hass(), api_key="account-key")
    request = SpeechRequest(
        text="hello",
        model="custom",
        voice="v",
        service_id="same-service",
        api_key="override-key",
    )
    namespace = first._speech_namespace(request)
    assert namespace == first._speech_namespace(request)
    assert namespace != second._speech_namespace(request)
    assert "override-key" not in namespace


@pytest.mark.parametrize(
    "first_key,second_key",
    [("override-key", "override-key\0"), ("\u00e9", "e\u0301")],
)
def test_credential_cache_identity_preserves_exact_key_bytes(first_key, second_key):
    client = GroqApiClient(Hass(), api_key="account-key")
    requests = [
        SpeechRequest(
            text="hello",
            model="custom",
            voice="v",
            service_id="same-service",
            api_key=key,
        )
        for key in (first_key, second_key)
    ]
    assert client._speech_namespace(requests[0]) != client._speech_namespace(
        requests[1]
    )


@pytest.mark.asyncio
async def test_speech_cache_isolates_credentials_within_the_same_service():
    client = GroqApiClient(Hass(), api_key="account-key")
    with patch.object(
        client,
        "_request_audio",
        side_effect=[
            b"first",
            b"second",
            b"default",
            b"explicit-account",
            b"other-service",
        ],
    ) as upstream:
        for service_id, credential, expected in (
            ("same-service", "first-key", b"first"),
            ("same-service", "second-key", b"second"),
            ("same-service", None, b"default"),
            ("same-service", "", b"default"),
            ("same-service", "account-key", b"explicit-account"),
            ("other-service", "first-key", b"other-service"),
        ):
            request = SpeechRequest(
                text="hello",
                model="custom",
                voice="v",
                service_id=service_id,
                api_key=credential,
            )
            assert await client.async_synthesize_speech(request) == expected
            assert await client.async_synthesize_speech(request) == expected
    assert [call.kwargs["api_key"] for call in upstream.call_args_list] == [
        "first-key",
        "second-key",
        None,
        "account-key",
        "first-key",
    ]
    assert len(client._speech_caches) == 5
    assert all(
        "first-key" not in key and "second-key" not in key
        for key in client._speech_caches
    )


@pytest.mark.asyncio
async def test_batch_preflight_uses_the_synthesis_credential_namespace():
    client = GroqApiClient(
        Hass(),
        api_key="account-key",
        session=Session(Response(body=b"audio", headers={"content-type": "audio/wav"})),
    )
    requests = [
        SpeechRequest(
            text="hello",
            model="custom",
            voice="v",
            service_id="same-service",
            api_key=key,
        )
        for key in ("first-key", "second-key")
    ]
    limits = {
        "requests_per_minute": 1,
        "requests_per_day": 100,
        "tokens_per_minute": 1000,
        "tokens_per_day": 1000,
    }
    with patch.object(client, "_free_tier_limits", return_value=limits):
        assert await client.async_synthesize_speech(requests[0]) == b"audio"
        assert client.check_tts_batch([requests[0]]) == [5]
        with pytest.raises(GroqApiError, match="batch usage"):
            client.check_tts_batch([requests[1]])


@pytest.mark.asyncio
async def test_new_speech_request_waits_for_cancelled_flight_cleanup():
    started, cleaning, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    client = GroqApiClient(Hass(), api_key="key")
    request = SpeechRequest(text="hello", model="custom", voice="voice")
    calls = 0

    async def produce(_request):
        nonlocal calls
        calls += 1
        if calls == 1:
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cleaning.set()
                await release.wait()
        return b"fresh audio"

    with patch.object(client, "_async_synthesize_speech", side_effect=produce):
        first = asyncio.create_task(client.async_synthesize_speech(request))
        await started.wait()
        first.cancel()
        await cleaning.wait()
        second = asyncio.create_task(client.async_synthesize_speech(request))
        await asyncio.sleep(0)
        assert not second.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert await second == b"fresh audio"
    assert calls == 2
    assert not client._speech_inflight


@pytest.mark.asyncio
@pytest.mark.parametrize("api_key", [None, "override-key"])
async def test_failed_speech_does_not_retain_empty_cache_namespaces(api_key):
    client = GroqApiClient(Hass(), api_key="key")
    with patch.object(client, "_request_audio", side_effect=GroqApiError("offline")):
        for index in range(20):
            with pytest.raises(GroqApiError):
                await client.async_synthesize_speech(
                    SpeechRequest(
                        text="hello",
                        model="custom",
                        voice="v",
                        service_id=str(index),
                        api_key=api_key,
                    )
                )
    assert not client._speech_caches
    assert not client._speech_cache_order


@pytest.mark.asyncio
async def test_temp_cleanup_finishes_despite_repeated_cancellation(
    tmp_path, monkeypatch
):
    started, release = Event(), Event()
    real_remove = audio_files.shutil.rmtree
    paths = []

    def remove(directory, ignore_errors):
        paths.append(directory)
        started.set()
        release.wait(3)
        real_remove(directory, ignore_errors=ignore_errors)

    monkeypatch.setattr(audio_files.shutil, "rmtree", remove)

    async def chunks():
        yield b"audio"

    async def use():
        async with audio_files.async_audio_chunk_paths(Hass(), chunks()):
            pass

    task = asyncio.create_task(use())
    assert await asyncio.to_thread(started.wait, 3)
    task.cancel()
    await asyncio.sleep(0)
    task.cancel()
    await asyncio.sleep(0)
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not Path(paths[0]).exists()


@pytest.mark.asyncio
async def test_queued_speech_does_not_restart_after_shutdown(monkeypatch):
    monkeypatch.setattr(api, "MAX_SPEECH_INFLIGHT", 1)
    started = asyncio.Event()
    client = GroqApiClient(Hass(), api_key="key")

    async def produce(_):
        started.set()
        await asyncio.Event().wait()

    with patch.object(client, "_async_synthesize_speech", side_effect=produce):
        first = asyncio.create_task(
            client.async_synthesize_speech(
                SpeechRequest(text="a", model="m", voice="v")
            )
        )
        await started.wait()
        second = asyncio.create_task(
            client.async_synthesize_speech(
                SpeechRequest(text="b", model="m", voice="v")
            )
        )
        await asyncio.sleep(0)
        await client.async_shutdown()
        with pytest.raises(asyncio.CancelledError):
            await first
        with pytest.raises(GroqApiError, match="unloaded"):
            await second


@pytest.mark.asyncio
async def test_queued_duplicate_speech_rechecks_existing_flight(monkeypatch):
    monkeypatch.setattr(api, "MAX_SPEECH_INFLIGHT", 2)
    client = GroqApiClient(Hass(), api_key="key")
    initial_release, final_release = asyncio.Event(), asyncio.Event()
    started = []

    async def produce(request):
        started.append(request.text)
        await (initial_release if request.text in ("a", "b") else final_release).wait()
        return b"audio"

    with patch.object(
        client, "_async_synthesize_speech", side_effect=produce
    ) as synthesis:
        initial = [
            asyncio.create_task(
                client.async_synthesize_speech(
                    SpeechRequest(text=t, model="m", voice="v")
                )
            )
            for t in ("a", "b")
        ]
        while len(started) < 2:
            await asyncio.sleep(0)
        queued = [
            asyncio.create_task(
                client.async_synthesize_speech(
                    SpeechRequest(text="c", model="m", voice="v")
                )
            )
            for _ in range(2)
        ]
        await asyncio.sleep(0)
        initial_release.set()
        await asyncio.gather(*initial)
        while len(started) < 3:
            await asyncio.sleep(0)
        final_release.set()
        assert await asyncio.gather(*queued) == [b"audio", b"audio"]
    assert synthesis.call_count == 3


@pytest.mark.asyncio
async def test_ffmpeg_output_cap_and_stderr_drain(monkeypatch):
    monkeypatch.setattr(audio_files, "MAX_FFMPEG_OUTPUT_BYTES", 4)
    monkeypatch.setattr(audio_files, "MAX_FFMPEG_STDERR_BYTES", 3)

    def reader(data):
        stream = asyncio.StreamReader()
        stream.feed_data(data)
        stream.feed_eof()
        return stream

    writer = SimpleNamespace(
        write=lambda _: None, drain=lambda: asyncio.sleep(0), close=lambda: None
    )
    process = SimpleNamespace(
        stdin=writer,
        stdout=reader(b"abcd"),
        stderr=reader(b"abcdef"),
        wait=lambda: asyncio.sleep(0),
    )
    assert await audio_files.async_communicate_audio(process, b"input") == (
        b"abcd",
        b"abc",
    )
    process.stdout = reader(b"abcde")
    process.stderr = reader(b"")
    with pytest.raises(HomeAssistantError, match="byte limit"):
        await audio_files.async_communicate_audio(process, None)

    def broken(_):
        raise BrokenPipeError

    writer.write = broken
    await audio_files._feed_input(writer, b"input")


@pytest.mark.asyncio
async def test_ffmpeg_overflow_cancels_pending_pipe_reader(monkeypatch):
    monkeypatch.setattr(audio_files, "MAX_FFMPEG_OUTPUT_BYTES", 1)
    output = asyncio.StreamReader()
    output.feed_data(b"too much")
    output.feed_eof()
    pending_errors = asyncio.StreamReader()
    writer = SimpleNamespace(
        write=lambda _: None, drain=lambda: asyncio.sleep(0), close=lambda: None
    )
    process = SimpleNamespace(
        stdin=writer,
        stdout=output,
        stderr=pending_errors,
        wait=lambda: asyncio.sleep(0),
    )
    with pytest.raises(HomeAssistantError, match="byte limit"):
        await audio_files.async_communicate_audio(process, b"input")
    assert pending_errors._waiter is None


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_ffmpeg_input_respects_backpressure(cancel):
    draining = asyncio.Event()
    writable = asyncio.Event()

    async def drain():
        draining.set()
        await writable.wait()

    writer = Mock(drain=AsyncMock(side_effect=drain))
    block = 64 * 1024
    source = b"a" * block + b"b" * block + b"tail"
    async with asyncio.timeout(3):
        feed = asyncio.create_task(audio_files._feed_input(writer, source))
        try:
            await draining.wait()
            writer.write.assert_called_once_with(source[:block])
            assert not feed.done()
            if cancel:
                feed.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await feed
            else:
                writable.set()
                await feed
                assert [len(call.args[0]) for call in writer.write.call_args_list] == [
                    block,
                    block,
                    4,
                ]
                assert (
                    b"".join(call.args[0] for call in writer.write.call_args_list)
                    == source
                )
                assert writer.drain.await_count == 3
        finally:
            if not feed.done():
                feed.cancel()
                await asyncio.gather(feed, return_exceptions=True)
    writer.close.assert_called_once_with()


@pytest.mark.parametrize("format, codec", [("ogg", "libopus"), ("mulaw", "pcm_mulaw")])
def test_ffmpeg_formats_preserve_codec_contract(format, codec):
    from custom_components.groq.tts import _ffmpeg_output_args

    assert codec in _ffmpeg_output_args(format, None)


@pytest.mark.asyncio
async def test_stt_permission_error_has_model_and_account_context():
    response = Response(403, b'{"error":{"code":"model_permission_blocked_project"}}')
    client = GroqApiClient(
        Hass(), api_key="key", session=Session(response), entry_id="account"
    )
    with (
        patch.object(api, "async_create_model_access_issue") as create,
        pytest.raises(GroqApiError),
    ):
        await client.async_transcribe_audio(
            audio=b"audio",
            filename="audio.wav",
            model="whisper",
            service_id="stt-service",
            config_subentry_id="stt-subentry",
            protect_free_tier=False,
        )
    create.assert_called_once_with(
        client._hass,
        "whisper",
        "stt-service",
        entry_id="account",
        subentry_id="stt-subentry",
        reason="permissions",
    )


@pytest.mark.asyncio
async def test_stt_success_clears_repair_without_adding_json_to_multipart():
    response = Response(body=b'{"text":"transcribed"}')
    session = Session(response)
    client = GroqApiClient(Hass(), api_key="key", session=session, entry_id="account")
    with patch.object(api, "async_delete_model_access_issue") as clear:
        assert (
            await client.async_transcribe_audio(
                audio=b"audio",
                filename="audio.wav",
                model="whisper",
                service_id="stt-service",
                config_subentry_id="stt-subentry",
                protect_free_tier=False,
            )
            == "transcribed"
        )
    clear.assert_called_once_with(
        client._hass,
        "whisper",
        "stt-service",
        entry_id="account",
        subentry_id="stt-subentry",
    )
    assert "json" not in session.calls[0][1]
    assert "data" in session.calls[0][1]


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ["overflow", "timeout", "cancel"])
async def test_ffmpeg_failure_closes_paused_real_pipe(monkeypatch, end):
    import sys

    spawn = asyncio.create_subprocess_exec
    process = None
    ready = asyncio.Event()

    async def spawn_with_full_pipe(*args, **kwargs):
        nonlocal process
        process = await spawn(*args, **kwargs)
        async with asyncio.timeout(3):
            while not process.stdout._paused:
                await asyncio.sleep(0.001)
        ready.set()
        return process

    monkeypatch.setattr(tts.asyncio, "create_subprocess_exec", spawn_with_full_pipe)
    if end == "overflow":
        monkeypatch.setattr(audio_files, "MAX_FFMPEG_OUTPUT_BYTES", 16 * 1024)
    elif end == "timeout":
        monkeypatch.setattr(tts, "FFMPEG_TIMEOUT_SECONDS", 0)
    if end != "overflow":

        async def wait_for_cancel(*_args):
            await asyncio.Event().wait()

        monkeypatch.setattr(tts, "async_communicate_audio", wait_for_cancel)

    cmd = [
        sys.executable,
        "-c",
        "import os\nfor _ in range(4096):\n os.write(1, b'x' * 4096)",
    ]
    try:
        async with asyncio.timeout(5):
            task = asyncio.create_task(
                tts.GroqTTSEntity._async_execute_ffmpeg(
                    SimpleNamespace(), cmd, create_repair=False
                )
            )
            if end == "cancel":
                await ready.wait()
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                match = "byte limit" if end == "overflow" else "timed out"
                with pytest.raises(HomeAssistantError, match=match):
                    await task
        assert process.returncode is not None
        assert process.stdout.at_eof()
        assert process.stderr.at_eof()
    finally:
        if process is not None:
            if process.returncode is None:
                process.kill()
            await asyncio.wait_for(process.communicate(), 3)


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ["timeout", "cancel"])
async def test_ffmpeg_cleanup_releases_inherited_pipes(tmp_path, monkeypatch, end):
    import sys

    release = tmp_path / "release"
    child_done = tmp_path / "child-done"
    child = (
        "from pathlib import Path\n"
        "import sys, time\n"
        "release, done = map(Path, sys.argv[1:])\n"
        "deadline = time.monotonic() + 10\n"
        "while not release.exists() and time.monotonic() < deadline:\n"
        "    time.sleep(0.01)\n"
        "done.touch()\n"
    )
    wrapper = (
        "import subprocess, sys\n"
        "subprocess.Popen([sys.executable, '-c', *sys.argv[1:]], "
        "stdin=subprocess.DEVNULL)\n"
    )
    cmd = [sys.executable, "-c", wrapper, child, str(release), str(child_done)]
    spawn = asyncio.create_subprocess_exec
    process = None
    exited = asyncio.Event()

    async def spawn_wrapper(*args, **kwargs):
        nonlocal process
        process = await spawn(*args, **kwargs)
        async with asyncio.timeout(3):
            # Process.wait() can wait for pipe EOF if the exit has not arrived.
            while process.returncode is None:
                await asyncio.sleep(0.001)
        exited.set()
        return process

    monkeypatch.setattr(tts.asyncio, "create_subprocess_exec", spawn_wrapper)
    if end == "timeout":
        monkeypatch.setattr(tts, "FFMPEG_TIMEOUT_SECONDS", 0.05)
    task = asyncio.create_task(
        tts.GroqTTSEntity._async_execute_ffmpeg(
            SimpleNamespace(), cmd, create_repair=False
        )
    )
    try:
        await asyncio.wait_for(exited.wait(), 3)
        if end == "cancel":
            task.cancel()
        done, _ = await asyncio.wait({task}, timeout=2)
        assert done == {task}
        if end == "timeout":
            with pytest.raises(HomeAssistantError, match="timed out"):
                await task
        else:
            with pytest.raises(asyncio.CancelledError):
                await task
        assert process.returncode == 0
        assert not child_done.exists()
        assert process.stdout.at_eof()
        assert process.stderr.at_eof()
    finally:
        release.touch()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 3)
        if process is not None:
            await asyncio.wait_for(process.communicate(), 3)
            if process.returncode == 0:
                async with asyncio.timeout(3):
                    while not child_done.exists():
                        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_long_tts_spools_in_order_before_synthesizing_next_chunk(
    tmp_path, monkeypatch
):
    temp = tmp_path / "audio"

    def make_directory(*_args):
        temp.mkdir()
        return str(temp)

    monkeypatch.setattr(audio_files.tempfile, "mkdtemp", make_directory)
    starts = []

    async def synthesize(request):
        paths = sorted(temp.glob("*.wav"))
        assert [path.read_bytes() for path in paths] == starts
        audio = request.text.encode()
        starts.append(audio)
        return audio

    async def stitch(cmd, *_args, **_kwargs):
        paths = [Path(cmd[i + 1]) for i, arg in enumerate(cmd) if arg == "-i"]
        assert [path.read_bytes() for path in paths] == starts
        return b"stitched"

    entity = tts.GroqTTSEntity(
        Hass(),
        SimpleNamespace(unique_id="test", options={}, data={}),
        SimpleNamespace(
            usage=GroqUsage(),
            check_tts_batch=lambda _: None,
            async_synthesize_speech=synthesize,
        ),
        {
            tts.CONF_MODEL: "fake",
            tts.CONF_VOICE: "fake",
            tts.CONF_ENABLE_LONG_TTS: True,
        },
    )
    monkeypatch.setattr(entity, "_async_check_ffmpeg", AsyncMock())
    monkeypatch.setattr(entity, "_async_run_ffmpeg", stitch)
    monkeypatch.setattr(tts, "async_delete_ffmpeg_missing_issue", Mock())
    assert await entity.async_get_tts_audio("a" * 200 + "b" * 200, "en") == (
        "wav",
        b"stitched",
    )
    assert starts == [b"a" * 200, b"b" * 200]
    assert not temp.exists()


def test_prompt_cache_accepts_compact_structured_response_below_cap():
    cache = prompt_cache.GroqPromptCache()
    data = [0] * 150_000
    response = {"text": json.dumps(data, separators=(",", ":")), "data": data}
    size = len(json.dumps(response, separators=(",", ":")).encode()) + len("key")
    assert size < prompt_cache.MAX_PROMPT_CACHE_ENTRY_BYTES
    cache.set("key", response)
    assert cache.size_bytes == size
    assert cache.get("key") == response


@pytest.mark.asyncio
@pytest.mark.parametrize("text_size", [4096, 1024 * 1024, 4 * 1024 * 1024])
async def test_structured_response_cache_size_matrix(hass, text_size):
    cache = prompt_cache.GroqPromptCache()
    data = {"content": "x" * text_size}
    response = {"text": json.dumps(data), "data": data}
    encoded_size = len(json.dumps(response, separators=(",", ":")).encode()) + len(
        "key"
    )
    await cache.async_set(hass, "key", response)
    result = await cache.async_get(hass, "key")
    if encoded_size <= prompt_cache.MAX_PROMPT_CACHE_ENTRY_BYTES:
        assert cache.size_bytes == encoded_size
        assert result == response
        result["data"]["content"] = "mutated"
        assert await cache.async_get(hass, "key") == response
    else:
        assert cache.size_bytes == 0
        assert result is None


@pytest.mark.asyncio
async def test_retired_client_rejects_long_speech_after_held_ffmpeg_preflight(
    monkeypatch,
):
    preflight, release = asyncio.Event(), asyncio.Event()
    session = Session(Response())
    hass = Hass()
    client = GroqApiClient(hass, api_key="fake", session=session)
    entity = tts.GroqTTSEntity(
        hass,
        SimpleNamespace(unique_id="test", options={}, data={}),
        client,
        {
            tts.CONF_MODEL: "canopylabs/orpheus-v1-english",
            tts.CONF_VOICE: "autumn",
            tts.CONF_ENABLE_LONG_TTS: True,
        },
    )

    async def held_preflight(*_args):
        preflight.set()
        await release.wait()

    monkeypatch.setattr(entity, "_async_check_ffmpeg", held_preflight)
    audio = asyncio.create_task(entity.async_get_tts_audio("a" * 400, "en"))
    try:
        async with asyncio.timeout(3):
            await preflight.wait()
            await client.async_shutdown()
            release.set()
            assert await audio == (None, None)
        assert not client._tts_usage
        assert not session.calls
    finally:
        release.set()
        await asyncio.gather(audio, return_exceptions=True)


@pytest.mark.asyncio
async def test_dense_cache_entry_uses_executor_for_json_separators(hass, monkeypatch):
    original = hass.async_add_executor_job
    encode_jobs = []

    async def record(job, *args):
        encode_jobs.append(job)
        return await original(job, *args)

    monkeypatch.setattr(hass, "async_add_executor_job", record)
    cache = prompt_cache.GroqPromptCache()
    response = {"text": "ok", "usage": {"values": [""] * 24_000}}
    size = len(json.dumps(response, separators=(",", ":")).encode()) + len("key")
    assert size > prompt_cache.JSON_EXECUTOR_THRESHOLD
    await cache.async_set(hass, "key", response)
    assert len(encode_jobs) == 1
    assert cache.size_bytes == size
    assert await cache.async_get(hass, "key") == response


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 403, 429])
async def test_model_refresh_stops_admission_on_auth_failure_or_throttle(
    status: int,
) -> None:
    rows: list[dict[str, Any]] = [{"id": str(index)} for index in range(40)]
    rows[0].update(context_window=100, max_completion_tokens=10)
    started: list[str] = []
    responses: list[Response] = []
    ready = asyncio.Event()
    cleaning = asyncio.Event()
    sibling_finished = asyncio.Event()

    class Detail(Response):
        async def __aenter__(self) -> "Detail":
            if self.status == status:
                await ready.wait()
            else:
                await cleaning.wait()
            return self

        async def iter_chunked(self, size: int):
            if self.status == 429:
                # Siblings may finish while the throttled body is pending.
                cleaning.set()
                await sibling_finished.wait()
            async for chunk in super().iter_chunked(size):
                yield chunk

        async def __aexit__(self, *args: Any) -> None:
            if self.status == status:
                cleaning.set()
                await sibling_finished.wait()
            else:
                sibling_finished.set()
            await super().__aexit__(*args)

    class Catalog:
        def request(self, method: str, url: str, **kwargs: Any) -> Response:
            if url.endswith("/models"):
                return Response(body=json.dumps({"data": rows}).encode())
            model_id = url.rsplit("/", 1)[-1]
            started.append(model_id)
            if len(started) == api.MODEL_DETAIL_CONCURRENCY:
                ready.set()
            if model_id == "1":
                response = Detail(status=status, headers={"retry-after": "60"})
            else:
                response = Detail(
                    body=json.dumps({"id": model_id, "context_window": 200}).encode()
                )
            responses.append(response)
            return response

    client = GroqApiClient(Hass(), api_key="fixture", session=Catalog())
    models = await asyncio.wait_for(client.async_list_models(), 3)
    assert len(started) == api.MODEL_DETAIL_CONCURRENCY
    assert all(response.closed for response in responses)
    assert [model.model_id for model in models] == [row["id"] for row in rows]
    assert models[0].context_window == 100
    assert models[1].context_window is None
    assert models[2].context_window == 200
    assert models[-1].context_window is None


@pytest.mark.asyncio
async def test_complete_catalog_skips_detail_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = GroqApiClient(Hass(), api_key="fixture")
    models = [
        GroqModel(str(i), context_window=100, max_completion_tokens=5)
        for i in range(256)
    ]
    with monkeypatch.context() as patch:
        patch.setattr(
            asyncio, "create_task", lambda *_: pytest.fail("unexpected worker")
        )
        assert await client._async_hydrate_models(models) == models


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "reason"),
    [
        ("model_terms_required", "terms"),
        ("model_decommissioned", "retired"),
        ("model_not_found", "missing"),
    ],
)
async def test_code_only_model_rejection_skips_account_reauth(code, reason):
    response = Response(403, json.dumps({"error": {"code": code}}).encode())
    client = GroqApiClient(Hass(), api_key="key", session=Session(response))
    with (
        patch.object(api, "async_create_model_access_issue") as create,
        pytest.raises(GroqApiError),
    ):
        await perform(client, "json")
    assert create.call_args.kwargs["reason"] == reason
    assert "openai/gpt-oss-safeguard-20b" not in api.BROWSER_SEARCH_MODELS


@pytest.mark.asyncio
async def test_rate_limit_diagnostics_capture_only_dimensions():
    limiter = GroqRateLimiter()
    response = Response(
        429, b'{"error":{"message":"OTPM quota exceeded private-input"}}'
    )
    client = GroqApiClient(
        Hass(), api_key="key", session=Session(response), rate_limiter=limiter
    )
    with pytest.raises(GroqRateLimitExceeded):
        await perform(client, "json")
    limiter.record_rejection({"error": {"code": "input_tokens_per_minute"}})
    limiter.record_rejection([])
    limiter.update_from_headers(
        "guard",
        {
            "X-RateLimit-Remaining-Input-Tokens": "0",
            "X-RateLimit-Reset-Input-Tokens": "20s",
            "X-RateLimit-Limit-Output-Tokens": "500",
            "X-RateLimit-Reset-Output-Tokens": "private-input",
            "X-RateLimit-Limit-Requests": "secret",
        },
    )
    with pytest.raises(GroqRateLimitExceeded):
        limiter.raise_if_blocked("guard")
    assert limiter.diagnostics() == {
        "rejections_since_setup": {
            "input_tokens_per_minute": 1,
            "output_tokens_per_minute": 1,
            "other": 1,
        },
        "last_response_limits": {
            "remaining_input_tokens": "0",
            "reset_input_tokens": "20s",
            "limit_output_tokens": "500",
        },
    }
