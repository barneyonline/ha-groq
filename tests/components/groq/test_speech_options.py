"""Model-specific speech options and bounded local recordings."""

from __future__ import annotations

import asyncio
import io
import wave
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from homeassistant.exceptions import HomeAssistantError

from custom_components.groq import flow_schemas, long_recording, services
from custom_components.groq.const import ORPHEUS_ARABIC_MODEL, ORPHEUS_ENGLISH_MODEL
from custom_components.groq.audio_files import AudioResourceBudget
from custom_components.groq.feature_registry import GroqFeature, GroqFeatureRegistry
from custom_components.groq.model_registry import GroqModelRegistry
from custom_components.groq.tts import GroqTTSEntity
from custom_components.groq.usage import GroqUsage

from .test_foundation import DummyEntry, service_call
from .test_groq import DummyClient


@pytest.mark.asyncio
async def test_orpheus_language_voice_and_directions(hass):
    client = DummyClient()
    data = {"model": ORPHEUS_ARABIC_MODEL, "voice": "aisha", "vocal_directions": "warm"}
    entity = GroqTTSEntity(hass, DummyEntry(), client, data)
    assert entity.default_language == "ar"
    assert entity.supported_languages == ["ar"]
    assert entity.default_options["vocal_directions"] == ""
    assert "vocal_directions" not in flow_schemas.text_to_speech_schema(data).schema
    for options in (None, {"vocal_directions": "calm"}):
        await entity.async_get_tts_audio("س" * 200, "ar", options)
        assert client.calls[-1]["text"] == "س" * 200
    for options in ({"voice": "troy"}, {"model": ORPHEUS_ENGLISH_MODEL}):
        assert await entity.async_get_tts_audio("x", "ar", options) == (None, None)
    assert len(client.calls) == 2
    english = {"model": ORPHEUS_ENGLISH_MODEL, "voice": "troy"}
    await entity.async_get_tts_audio(
        "Hi", "en", {**english, "vocal_directions": "warm"}
    )
    assert client.calls[-1]["text"] == "[warm] Hi"
    assert GroqTTSEntity(hass, DummyEntry(), client, english).supported_languages == [
        "en"
    ]


@pytest.mark.asyncio
async def test_long_recording_action(hass, monkeypatch, tmp_path):
    data = {
        "unique_id": "speech",
        "model": "whisper-large-v3-turbo",
        "language": "en",
        "prompt": "Example",
    }
    transcribe = AsyncMock(side_effect=["The back door.", "Back door is open"])
    runtime = SimpleNamespace(
        client=SimpleNamespace(
            usage=GroqUsage(),
            async_transcribe_audio=transcribe,
            can_update_repairs=False,
            audio_resource_budget=AudioResourceBudget(),
            ensure_open=lambda: None,
            ensure_request_allowed=lambda _: None,
        ),
        model_registry=GroqModelRegistry(),
        feature_registry=GroqFeatureRegistry([GroqFeature.SPEECH_TO_TEXT]),
        services_by_type={"speech_to_text": (data,)},
    )
    monkeypatch.setattr(
        services, "_runtime_from_call", AsyncMock(return_value=(DummyEntry(), runtime))
    )
    monkeypatch.setattr(services, "MAX_AUDIO_BYTES", 2)
    monkeypatch.setattr(services, "MAX_RECORDING_BYTES", 6)
    monkeypatch.setattr(long_recording, "_CHUNK_BYTES", 4)
    monkeypatch.setattr(long_recording, "_OVERLAP_BYTES", 2)
    path = tmp_path / "a.wav"
    path.write_bytes(b"audio")
    hass.config.allowlist_external_dirs.add(str(tmp_path))
    process = SimpleNamespace(returncode=0)
    spawn = AsyncMock(return_value=process)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(
        long_recording,
        "async_communicate_audio",
        AsyncMock(return_value=(b"123456", b"")),
    )
    handler = services._handle_transcribe_audio(hass)
    inputs = {"service_id": "speech", "audio_file": str(path)}
    with pytest.raises(HomeAssistantError):
        await handler(service_call(inputs, service="transcribe_audio"))
    inputs = services.TRANSCRIBE_AUDIO_SCHEMA({**inputs, "long_recording": True})
    with pytest.raises(HomeAssistantError, match="Long recordings"):
        await handler(
            service_call(
                {**inputs, "response_format": "verbose_json"},
                service="transcribe_audio",
            )
        )
    result = await handler(service_call(inputs, service="transcribe_audio"))
    assert result["filename"] == "a.wav"
    assert result["text"] == "The back door is open"
    assert transcribe.await_count == 2
    for call, expected in zip(
        transcribe.await_args_list, (b"1234", b"3456"), strict=True
    ):
        assert call.kwargs["prompt"] == "Example"
        assert call.kwargs["service_id"] == "speech"
        assert call.kwargs["protect_free_tier"] is True
        with wave.open(io.BytesIO(call.kwargs["audio"])) as chunk:
            assert chunk.getframerate() == 16000
            assert chunk.readframes(2) == expected
    path.write_bytes(b"x" * 7)
    with pytest.raises(HomeAssistantError):
        await handler(service_call(inputs, service="transcribe_audio"))
    spawn.assert_awaited_once()


@pytest.mark.asyncio
async def test_recording_failure_and_cleanup(monkeypatch):
    process = SimpleNamespace(returncode=1)
    spawn = AsyncMock(return_value=process)
    stop = AsyncMock()
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(long_recording, "async_stop_audio_process", stop)
    communicate = AsyncMock(return_value=(b"pcm", b""))
    monkeypatch.setattr(long_recording, "async_communicate_audio", communicate)
    with pytest.raises(HomeAssistantError, match="Cannot decode"):
        await long_recording._decode(b"bad")
    process.returncode = 0
    monkeypatch.setattr(long_recording, "_MAX_SECONDS", 0)
    with pytest.raises(HomeAssistantError, match="30 minutes"):
        await long_recording._decode(b"large")
    communicate.side_effect = TimeoutError
    with pytest.raises(HomeAssistantError, match="Cannot decode"):
        await long_recording._decode(b"slow")
    stop.assert_awaited_once_with(process)
    communicate.side_effect = asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        await long_recording._decode(b"cancelled")
    assert stop.await_count == 2
    spawn.side_effect = FileNotFoundError
    with pytest.raises(HomeAssistantError, match="Cannot start"):
        await long_recording._decode(b"missing")


@pytest.mark.asyncio
async def test_recording_admission_and_limits(monkeypatch):
    from custom_components.groq import audio_files
    from custom_components.groq.errors import GroqApiError

    assert services._audio_size_error(
        services.MAX_RECORDING_BYTES
    ).translation_placeholders == {"limit": "64 MiB"}
    assert services._audio_size_error(
        services.MAX_AUDIO_BYTES
    ).translation_placeholders == {"limit": "25 MB"}
    monkeypatch.setattr(audio_files, "MAX_FFMPEG_QUEUED", 0)
    budget = AudioResourceBudget()
    async with budget.recording_slot():
        with pytest.raises(GroqApiError, match="recording queue") as err:
            async with budget.recording_slot():
                pytest.fail("full recording queue admitted another job")
        assert err.value.translation_key == "audio_busy"
    async with budget.recording_slot():
        assert budget.used == 0
