"""Offline checks for native and unexpected Orpheus audio formats."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from custom_components.groq import tts
from custom_components.groq.const import ORPHEUS_ARABIC_MODEL, ORPHEUS_ENGLISH_MODEL

from .test_foundation import DummyEntry
from .test_groq import PCM_WAV_BYTES


@pytest.fixture(
    params=[(ORPHEUS_ENGLISH_MODEL, "troy"), (ORPHEUS_ARABIC_MODEL, "aisha")]
)
def speech_entity(hass, request):
    model, voice = request.param
    client = SimpleNamespace(
        async_synthesize_speech=AsyncMock(return_value=PCM_WAV_BYTES)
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
        ("ogg", 48000, PCM_WAV_BYTES),
        ("mulaw", 8000, PCM_WAV_BYTES),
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
        ("mulaw", b"\xff\xff\xff\xff"),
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
