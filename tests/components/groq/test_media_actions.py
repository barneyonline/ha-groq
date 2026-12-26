"""Exercise media actions through Home Assistant with synthetic media."""

import asyncio
import io
import json
import wave
from base64 import b64decode
from collections.abc import AsyncIterator, Callable, Coroutine
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest
from homeassistant.components import camera
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ServiceValidationError
from homeassistant.helpers.selector import MediaSelector
from homeassistant.setup import async_setup_component

from custom_components.groq import rate_limit
from custom_components.groq.audio_files import _AudioSlots
from custom_components.groq.const import CONF_PROTECT_FREE_TIER, QWEN_VISION_MODEL
from custom_components.groq.errors import GroqRateLimitExceeded
from custom_components.groq.types import GroqConfigEntry

from .test_foundation import DummyResponse
from .test_lifecycle_contracts import LifecycleSession, account

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.usefixtures("enable_custom_integrations"),
]

PNG = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
    "+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


class DoorCamera(camera.Camera):
    """Supply a fixed one-pixel PNG without contacting a camera."""

    _attr_name = "Door"

    def __init__(self):
        super().__init__()
        self.content_type = "image/png"

    async def async_camera_image(self, width=None, height=None):
        return b64decode(PNG)


class MediaSession(LifecycleSession):
    """Serve synthetic Groq responses and retain the outgoing payloads."""

    def __init__(self):
        super().__init__()
        self.chat = []
        self.uploads = []
        self.transcripts = iter(
            ["Direct upload", "The back door.", "Back door is open"]
        )
        self.delivery = {"package_present": True, "package_count": 2}

    def request(self, method, url, **kwargs):
        if url.endswith("/models"):
            return super().request(method, url, **kwargs)
        if url.endswith("/chat/completions"):
            self.chat.append(kwargs["json"])
            message = {"content": json.dumps(self.delivery)}
            return DummyResponse(
                200, {}, {"model": QWEN_VISION_MODEL, "choices": [{"message": message}]}
            )
        assert url.endswith(("/audio/transcriptions", "/audio/translations"))
        self.uploads.append(
            {field["name"]: value for field, _, value in kwargs["data"]._fields}
        )
        return DummyResponse(200, {}, {"text": next(self.transcripts)})


@pytest.fixture
async def provider(hass, request):
    assert await async_setup_component(hass, "homeassistant", {})
    services = [
        {
            "subentry_id": service_id,
            "subentry_type": kind,
            "title": service_id,
            "unique_id": None,
            "data": {"service_type": kind, "name": service_id, "model": model},
        }
        for service_id, kind, model in (
            ("door", "image_recognition", QWEN_VISION_MODEL),
            ("speech", "speech_to_text", "whisper-large-v3-turbo"),
        )
    ]
    if hasattr(request, "param"):
        services[1]["data"].update(request.param)
    entry = account(hass, services=services)
    session = MediaSession()
    with patch(
        "custom_components.groq.api.async_get_clientsession", return_value=session
    ):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()
        yield session
        assert await hass.config_entries.async_unload(entry.entry_id)


@pytest.mark.parametrize(
    ("action", "kind"),
    [
        ("analyze_image", "image"),
        ("extract_text_from_image", "image"),
        ("transcribe_audio", "audio"),
        ("translate_audio", "audio"),
    ],
)
@pytest.mark.parametrize("picker", [False, True])
async def test_media_source_actions(hass, provider, tmp_path, action, kind, picker):
    """A picker selection and a YAML media ID resolve to the same local file."""
    image = kind == "image"
    path = tmp_path / ("door.png" if image else "speech.wav")
    await hass.async_add_executor_job(
        path.write_bytes, b64decode(PNG) if image else b"recording"
    )
    hass.config.allowlist_external_dirs.add(str(tmp_path))
    media_id = f"media-source://media_source/local/{path.name}"
    mime = "image/png" if image else "audio/wav"
    selection = MediaSelector({"accept": [f"{kind}/*"]})(
        {"media_content_id": media_id, "media_content_type": mime, "metadata": {}}
    )
    data = {
        "service_id": "door" if image else "speech",
        "prompt": "Describe",
        f"{kind}_file": selection if picker else media_id,
    }
    with patch(
        "custom_components.groq.services.async_resolve_media",
        return_value=SimpleNamespace(path=path, mime_type=mime),
    ) as resolve:
        await hass.services.async_call(
            "groq", action, data, blocking=True, return_response=True
        )
    resolve.assert_awaited_once_with(hass, media_id, None)
    (entry,) = hass.config_entries.async_entries("groq")
    assert entry.runtime_data.client.usage.timings[action]["attempts"] == 1
    if image:
        assert (
            provider.chat[0]["messages"][-1]["content"][1]["image_url"]["url"]
            == f"data:image/png;base64,{PNG}"
        )
    else:
        assert provider.uploads[0]["file"] == b"recording"


@pytest.mark.parametrize("option", [{"strict": True}, {"schema_name": "delivery"}])
async def test_missing_camera_schema(hass, provider, option):
    with pytest.raises(ServiceValidationError) as err:
        await hass.services.async_call(
            "groq",
            "analyze_image",
            {
                "service_id": "door",
                "camera_entity_id": "camera.door",
                "prompt": "Count packages.",
                **option,
            },
            blocking=True,
            return_response=True,
        )
    assert err.value.translation_key == "schema_required"
    assert not provider.chat


async def test_structured_camera_action(hass, provider):
    assert await async_setup_component(hass, "camera", {})
    await hass.data[camera.DATA_COMPONENT].async_add_entities([DoorCamera()])
    schema = {
        "type": "object",
        "properties": {
            "package_present": {"type": "boolean"},
            "package_count": {"type": "integer"},
        },
        "required": ["package_present", "package_count"],
        "additionalProperties": False,
    }
    result = await hass.services.async_call(
        "groq",
        "analyze_image",
        {
            "service_id": "door",
            "camera_entity_id": "camera.door",
            "prompt": "Are there packages at the door? Count them.",
            "schema_name": "delivery",
            "schema": schema,
            "strict": True,
        },
        blocking=True,
        return_response=True,
    )
    assert result["data"] == provider.delivery
    assert result["model"] == QWEN_VISION_MODEL
    (payload,) = provider.chat
    assert payload["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "delivery", "schema": schema, "strict": True},
    }
    assert {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{PNG}"},
    } in payload["messages"][-1]["content"]


type TranscribeRecording = Callable[[], Coroutine[Any, Any, dict[str, Any]]]


@pytest.fixture
async def transcribe_recording(
    hass: HomeAssistant, tmp_path: Path
) -> TranscribeRecording:
    """Submit a local fixture through the long recording service."""
    path = tmp_path / "meeting.wav"
    await hass.async_add_executor_job(path.write_bytes, b"fixture")
    hass.config.allowlist_external_dirs.add(str(tmp_path))

    async def transcribe() -> dict[str, Any]:
        return await hass.services.async_call(
            "groq",
            "transcribe_audio",
            {"service_id": "speech", "audio_file": str(path), "long_recording": True},
            blocking=True,
            return_response=True,
        )

    return transcribe


_COOLDOWN_SECONDS = 60


def _start_speech_cooldown(limiter: rate_limit.GroqRateLimiter) -> None:
    limiter.update_from_headers("speech", {"retry-after": str(_COOLDOWN_SECONDS)})


@asynccontextmanager
async def _occupy_all_slots(slots: _AudioSlots) -> AsyncIterator[None]:
    """Hold every worker until the test releases the waiting recording."""
    async with AsyncExitStack() as stack:
        for _ in range(slots.capacity):
            await stack.enter_async_context(slots())
        yield


async def _queue_until_cooldown(
    transcribe: TranscribeRecording,
    slots: _AudioSlots,
    limiter: rate_limit.GroqRateLimiter,
) -> asyncio.Task[dict[str, Any]]:
    """Activate the cooldown only after the request joins a full queue."""
    queued = asyncio.create_task(transcribe())
    while slots._jobs <= slots.capacity and not queued.done():
        await asyncio.sleep(0)
    _start_speech_cooldown(limiter)
    return queued


@pytest.fixture
async def recording_entry(
    hass: HomeAssistant, provider: MediaSession
) -> GroqConfigEntry:
    """Get the account after the fake media provider has set it up."""
    (entry,) = hass.config_entries.async_entries("groq")
    return entry


@pytest.mark.parametrize(
    "provider", [{}, {CONF_PROTECT_FREE_TIER: False}], indirect=True
)
async def test_long_recording_cooldown(
    recording_entry: GroqConfigEntry,
    provider: MediaSession,
    transcribe_recording: TranscribeRecording,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check the configured guard before queueing, after waiting and at expiry."""
    runtime = recording_entry.runtime_data
    slots = runtime.client.audio_resource_budget.recording_slot
    clock = SimpleNamespace(now=100)
    monkeypatch.setattr(
        rate_limit, "time", SimpleNamespace(monotonic=lambda: clock.now)
    )
    _start_speech_cooldown(runtime.rate_limiter)
    if recording_entry.subentries["speech"].data.get(CONF_PROTECT_FREE_TIER, True):
        with (
            patch("custom_components.groq.services.read_bounded_file") as read,
            patch("asyncio.create_subprocess_exec") as spawn,
        ):
            async with asyncio.timeout(3):
                async with _occupy_all_slots(slots):
                    with pytest.raises(GroqRateLimitExceeded):
                        await transcribe_recording()
                    clock.now += _COOLDOWN_SECONDS
                    queued = await _queue_until_cooldown(
                        transcribe_recording, slots, runtime.rate_limiter
                    )
                with pytest.raises(GroqRateLimitExceeded):
                    await queued
            read.assert_not_called()
            spawn.assert_not_awaited()
            assert not provider.uploads
        clock.now += _COOLDOWN_SECONDS

    with patch("custom_components.groq.long_recording._decode", return_value=bytes(32)):
        assert (await transcribe_recording())["text"] == "Direct upload"
    assert len(provider.uploads) == 1


async def test_recording_cooldown_while_waiting_for_ffmpeg(
    recording_entry: GroqConfigEntry,
    provider: MediaSession,
    transcribe_recording: TranscribeRecording,
) -> None:
    runtime = recording_entry.runtime_data
    slots = runtime.client.audio_resource_budget.ffmpeg_slot
    with (
        patch("custom_components.groq.long_recording._decode") as decode,
        patch("custom_components.groq.long_recording._wav_chunk") as wav,
    ):
        async with asyncio.timeout(3):
            async with _occupy_all_slots(slots):
                task = await _queue_until_cooldown(
                    transcribe_recording, slots, runtime.rate_limiter
                )
            with pytest.raises(GroqRateLimitExceeded):
                await task
        decode.assert_not_awaited()
        wav.assert_not_called()
    assert not provider.uploads
    assert slots._jobs == 0


async def test_recording_cooldown_before_next_chunk(
    hass: HomeAssistant,
    recording_entry: GroqConfigEntry,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from custom_components.groq import long_recording

    runtime = recording_entry.runtime_data
    client = runtime.client

    async def upload(**kwargs: Any) -> str:
        _start_speech_cooldown(runtime.rate_limiter)
        return "first"

    sample_bytes = 2
    chunk_bytes = long_recording._OVERLAP_BYTES + sample_bytes
    monkeypatch.setattr(long_recording, "_CHUNK_BYTES", chunk_bytes)
    with (
        patch.object(
            long_recording, "_decode", return_value=bytes(chunk_bytes + sample_bytes)
        ),
        patch.object(long_recording, "_wav_chunk", return_value=b"wav") as wav,
        patch.object(client, "async_transcribe_audio", side_effect=upload) as send,
        pytest.raises(GroqRateLimitExceeded),
    ):
        await long_recording.async_transcribe_recording(
            hass,
            b"fixture",
            client,
            {
                "service_id": "speech",
                "protect_free_tier": True,
                "model": "whisper-large-v3",
            },
        )
    wav.assert_called_once()
    send.assert_awaited_once()


async def test_long_recording_opt_in(hass, provider, tmp_path):
    path = tmp_path / "meeting.wav"
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        output.writeframes(bytes(32))
    hass.config.allowlist_external_dirs.add(str(tmp_path))
    data = {"service_id": "speech", "audio_file": str(path), "language": "en"}
    process = Mock(returncode=0, wait=AsyncMock())
    process.stdin.drain = AsyncMock()
    # Ten minutes plus one second crosses the production chunk boundary.
    process.stdout.read = AsyncMock(side_effect=[bytes(601 * 32000), b""])
    process.stderr.read = AsyncMock(return_value=b"")
    with patch("asyncio.create_subprocess_exec", return_value=process) as spawn:
        direct = await hass.services.async_call(
            "groq", "transcribe_audio", data, blocking=True, return_response=True
        )
        spawn.assert_not_awaited()
        assert direct["text"] == "Direct upload"
        assert provider.uploads[0]["file"] == path.read_bytes()
        result = await hass.services.async_call(
            "groq",
            "transcribe_audio",
            {**data, "long_recording": True},
            blocking=True,
            return_response=True,
        )
    spawn.assert_awaited_once()
    process.stdin.write.assert_called_once_with(path.read_bytes())
    assert result == {
        "filename": "meeting.wav",
        "model": "whisper-large-v3-turbo",
        "language": "en",
        "text": "The back door is open",
    }
    for upload, seconds in zip(provider.uploads[1:], (600, 3), strict=True):
        assert upload["language"] == "en"
        with wave.open(io.BytesIO(upload["file"])) as chunk:
            assert chunk.getframerate() == 16000
            assert chunk.getnframes() == seconds * 16000
