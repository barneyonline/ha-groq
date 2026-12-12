"""Offline checks for native and unexpected Orpheus audio formats."""

import struct
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from homeassistant.components.tts import SpeechManager

from custom_components.groq import tts
from custom_components.groq.const import ORPHEUS_ARABIC_MODEL, ORPHEUS_ENGLISH_MODEL
from custom_components.groq.usage import GroqUsage

from .test_foundation import DummyEntry
from .test_groq import PCM_WAV_BYTES


@pytest.fixture(
    params=[(ORPHEUS_ENGLISH_MODEL, "troy"), (ORPHEUS_ARABIC_MODEL, "aisha")]
)
def speech_entity(hass, request):
    model, voice = request.param
    client = SimpleNamespace(
        usage=GroqUsage(),
        async_synthesize_speech=AsyncMock(return_value=PCM_WAV_BYTES),
    )
    return tts.GroqTTSEntity(
        hass, DummyEntry(), client, {"model": model, "voice": voice}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("output", "rate", "audio"),
    [
        ("mp3", 44100, PCM_WAV_BYTES),
        ("flac", 24000, PCM_WAV_BYTES),
        ("ogg", 8000, PCM_WAV_BYTES),
        ("ogg", 16000, PCM_WAV_BYTES),
        ("ogg", 24000, PCM_WAV_BYTES),
        ("ogg", 48000, PCM_WAV_BYTES),
        ("wav", 16000, PCM_WAV_BYTES),
        ("mp3", 44100, b"fLaC"),
        ("flac", 24000, b"OggS"),
        ("ogg", 48000, b"ID3"),
    ],
)
async def test_unexpected_audio_converted_once(
    speech_entity, monkeypatch, output, rate, audio
):
    """Use the returned bytes for conversion without another Groq request."""
    entity = speech_entity
    entity._client.async_synthesize_speech.return_value = audio
    run = AsyncMock(return_value=b"converted")
    monkeypatch.setattr(entity, "_async_run_ffmpeg", run)
    options = {"response_format": output, "sample_rate": rate}
    assert await entity.async_get_tts_audio("Hi", entity.default_language, options) == (
        output,
        b"converted",
    )
    synthesize = entity._client.async_synthesize_speech
    synthesize.assert_awaited_once()
    assert synthesize.await_args.args[0].response_format == output
    cmd, source = run.await_args.args
    assert source == audio
    assert cmd[cmd.index("-ar") + 1] == str(rate)
    assert cmd[cmd.index("-f") + 1] == output


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("output", "audio"),
    [
        ("wav", PCM_WAV_BYTES),
        ("flac", b"fLaC"),
        ("ogg", b"OggS"),
        ("mp3", b"ID3"),
        ("mp3", b"\xff\xfb\x90\x00"),
    ],
)
async def test_native_format_passes_through(speech_entity, monkeypatch, output, audio):
    entity = speech_entity
    entity._client.async_synthesize_speech.return_value = audio
    run = AsyncMock()
    monkeypatch.setattr(entity, "_async_run_ffmpeg", run)
    options = {"response_format": output, "sample_rate": 24000}
    assert await entity.async_get_tts_audio("Hi", entity.default_language, options) == (
        output,
        audio,
    )
    run.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("rate", [None, 16000])
@pytest.mark.parametrize("native", [True, False])
async def test_mulaw_preserves_samples_and_rate(
    speech_entity, monkeypatch, rate, native
):
    """Native and converted data must carry the correct sample rate into HA."""
    raw = b"\xff\xff\xff\xff\xff"
    synthesize = speech_entity._client.async_synthesize_speech
    synthesize.return_value = raw if native else PCM_WAV_BYTES
    run = AsyncMock(return_value=raw)
    monkeypatch.setattr(speech_entity, "_async_run_ffmpeg", run)
    extension, payload = await speech_entity.async_get_tts_audio(
        "Hi",
        speech_entity.default_language,
        {"response_format": "mulaw", "sample_rate": rate},
    )
    request = synthesize.await_args.args[0]
    assert request.response_format == "mulaw"
    assert request.sample_rate == (rate or 8000)
    assert extension == "wav"
    assert payload[:4] == b"RIFF"
    assert struct.unpack_from("<I", payload, 4)[0] == len(payload) - 8
    assert struct.unpack_from("<HHI", payload, 20) == (7, 1, request.sample_rate)
    assert payload[38:42] == b"fact"
    assert struct.unpack_from("<I", payload, 46)[0] == len(raw)
    assert payload[50:] == b"data" + struct.pack("<I", len(raw)) + raw + b"\0"
    if native:
        run.assert_not_awaited()
    else:
        command, source = run.await_args.args
        assert source == PCM_WAV_BYTES
        assert command[command.index("-ar") + 1] == str(request.sample_rate)
        assert command[command.index("-c:a") + 1] == "pcm_mulaw"
        assert command[command.index("-f") + 1] == "mulaw"


@pytest.mark.asyncio
async def test_ogg_override_uses_the_same_rate_as_home_assistant(
    hass, speech_entity, caplog
):
    speech_entity._service_data.update(response_format="wav", sample_rate=44100)
    manager = SpeechManager(hass, False, "", 60)
    override = {"response_format": "ogg"}
    language, merged = manager.process_options(speech_entity, None, override)
    assert merged["sample_rate"] == 44100
    synthesize = speech_entity._client.async_synthesize_speech
    synthesize.return_value = b"OggS"
    for options in (merged, override):
        assert await speech_entity.async_get_tts_audio("Hi", language, options) == (
            None,
            None,
        )
    assert (
        caplog.messages.count(
            "Invalid TTS request: Unsupported TTS sample rate for ogg: 44100"
        )
        == 2
    )
    synthesize.assert_not_awaited()
    language, valid = manager.process_options(
        speech_entity, None, {**override, "sample_rate": 48000}
    )
    assert await speech_entity.async_get_tts_audio("Hi", language, valid) == (
        "ogg",
        b"OggS",
    )
    assert synthesize.await_args.args[0].sample_rate == 48000


@pytest.mark.asyncio
@pytest.mark.parametrize("rate", [22050, 32000, 44100])
async def test_ogg_rejects_incompatible_overrides_but_recovers_saved_rates(
    speech_entity, monkeypatch, rate, caplog
):
    options = {"response_format": "ogg", "sample_rate": rate}
    synthesize = speech_entity._client.async_synthesize_speech
    synthesize.return_value = b"OggS"
    run = AsyncMock()
    monkeypatch.setattr(speech_entity, "_async_run_ffmpeg", run)
    speak = speech_entity.async_get_tts_audio
    language = speech_entity.default_language
    assert await speak("Hi", language, options) == (None, None)
    assert f"Unsupported TTS sample rate for ogg: {rate}" in caplog.text
    synthesize.assert_not_awaited()
    speech_entity._service_data.update(options)
    assert speech_entity.default_options["sample_rate"] is None
    assert await speak("Hi", language) == ("ogg", b"OggS")
    assert synthesize.await_args.args[0].sample_rate is None
    run.assert_not_awaited()


@pytest.mark.asyncio
async def test_unexpected_wav_missing_ffmpeg(speech_entity, monkeypatch, caplog):
    """Report missing conversion support instead of mislabelling WAV bytes."""
    entity = speech_entity
    repair = Mock()
    monkeypatch.setattr(tts, "async_create_ffmpeg_missing_issue", repair)
    monkeypatch.setattr(
        tts.asyncio, "create_subprocess_exec", AsyncMock(side_effect=FileNotFoundError)
    )
    assert await entity.async_get_tts_audio(
        "Hi", entity.default_language, {"response_format": "mp3"}
    ) == (None, None)
    assert "ffmpeg executable not found" in caplog.text
    repair.assert_called_once()
    entity._client.async_synthesize_speech.assert_awaited_once()
