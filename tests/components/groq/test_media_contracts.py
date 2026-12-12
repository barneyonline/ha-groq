"""Validate audio processing contracts at the STT and TTS boundaries."""

import asyncio
import io
import json
import math
import os
import struct
import wave
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from homeassistant.components import stt
from homeassistant.components import tts as ha_tts
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from pytest_homeassistant.common import MockConfigEntry

from custom_components.groq import audio_files, runtime, tts
from custom_components.groq.const import TTS_SAMPLE_RATES, tts_sample_rates
from custom_components.groq.errors import GroqApiError

from custom_components.groq.stt import GroqSTTEntity
from custom_components.groq.tts import GroqTTSEntity
from custom_components.groq.usage import GroqUsage

from .test_foundation import DummyEntry

pytestmark = pytest.mark.asyncio

# Run against installed FFmpeg and FFprobe with
# GROQ_TEST_CODECS=1 python -m pytest tests/components/groq/test_media_contracts.py
real_codecs = pytest.mark.skipif(
    os.environ.get("GROQ_TEST_CODECS") != "1",
    reason="Set GROQ_TEST_CODECS=1 to check the installed audio codecs",
)


@pytest.mark.parametrize(
    "rate,channels,bits",
    [(8000, 1, 8), (16000, 1, 16), (22000, 2, 24), (48000, 2, 32)],
)
async def test_stt_wav_preserves_stream_frames_and_metadata(
    rate, channels, bits, monkeypatch, caplog
):
    frames = bytes(range(24)) * 4
    client = Mock(
        usage=GroqUsage(), async_transcribe_audio=AsyncMock(return_value="Recognized")
    )
    entity = GroqSTTEntity(DummyEntry(), {"model": "whisper-large-v3"}, client)

    async def stream():
        # Transport chunks need not align with PCM frames.
        yield frames[:5]
        yield frames[5:37]
        yield frames[37:]

    limit = len(frames) + 44
    monkeypatch.setattr("custom_components.groq.stt.MAX_STT_AUDIO_BYTES", limit)
    metadata = stt.SpeechMetadata(
        language="en-US",
        format=stt.AudioFormats.WAV,
        codec=stt.AudioCodecs.PCM,
        bit_rate=stt.AudioBitRates(bits),
        sample_rate=stt.AudioSampleRates(rate),
        channel=stt.AudioChannels(channels),
    )
    result = await entity.async_process_audio_stream(metadata, stream())
    assert result.result is stt.SpeechResultState.SUCCESS
    uploaded = client.async_transcribe_audio.call_args.kwargs
    assert uploaded["filename"] == "audio.wav"
    assert uploaded["language"] == "en-US"
    with wave.open(io.BytesIO(uploaded["audio"]), "rb") as audio:
        assert audio.getframerate() == rate
        assert audio.getnchannels() == channels
        assert audio.getsampwidth() == bits // 8
        assert audio.getnframes() == len(frames) // (channels * bits // 8)
        assert audio.readframes(audio.getnframes()) == frames

    monkeypatch.setattr("custom_components.groq.stt.MAX_STT_AUDIO_BYTES", limit - 1)
    rejected = await entity.async_process_audio_stream(metadata, stream())
    assert rejected.result is stt.SpeechResultState.ERROR
    assert "Groq speech transcription audio exceeded" in caplog.text
    client.async_transcribe_audio.assert_awaited_once()


async def test_stt_ogg_passes_container_through_unchanged():
    container = b"OggS\x00\x02opaque-opus-container"
    client = Mock(
        usage=GroqUsage(), async_transcribe_audio=AsyncMock(return_value="Recognized")
    )
    entity = GroqSTTEntity(DummyEntry(), {"language": "fr"}, client)

    async def stream():
        yield container[:3]
        yield container[3:]

    await entity.async_process_audio_stream(
        stt.SpeechMetadata(
            language="en-US",
            format=stt.AudioFormats.OGG,
            codec=stt.AudioCodecs.OPUS,
            bit_rate=stt.AudioBitRates.BITRATE_16,
            sample_rate=stt.AudioSampleRates.SAMPLERATE_48000,
            channel=stt.AudioChannels.CHANNEL_STEREO,
        ),
        stream(),
    )
    uploaded = client.async_transcribe_audio.call_args.kwargs
    assert uploaded["audio"] == container
    assert uploaded["filename"] == "audio.ogg"
    assert uploaded["language"] == "fr"


def tone_wav():
    """Generate one second of stereo PCM without a network/media dependency."""
    samples = (
        int(4000 * math.sin(2 * math.pi * 440 * index / 24000))
        for index in range(24000)
    )
    frames = b"".join(struct.pack("<hh", sample, sample) for sample in samples)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(2)
        audio.setsampwidth(2)
        audio.setframerate(24000)
        audio.writeframes(frames)
    return buffer.getvalue()


@pytest.mark.parametrize(
    "output_format,codec,rate,long_text,normalize",
    [
        ("wav", "pcm_s16le", 16000, False, True),
        ("mp3", "mp3", 44100, False, True),
        ("flac", "flac", 24000, False, True),
        ("ogg", "opus", 48000, False, True),
        ("mulaw", "pcm_mulaw", 8000, False, True),
        ("wav", "pcm_s16le", 16000, True, True),
        ("wav", "pcm_s16le", 16000, True, False),
    ],
)
async def test_real_ffmpeg_conversion_and_stitching(
    hass, tmp_path, output_format, codec, rate, long_text, normalize
):
    """Exercise the bundled ffmpeg and inspect its output with ffprobe."""
    client = Mock(
        usage=GroqUsage(),
        async_synthesize_speech=AsyncMock(return_value=tone_wav()),
        check_tts_batch=Mock(),
    )
    entity = GroqTTSEntity(
        hass,
        DummyEntry(),
        client,
        service_data={
            "unique_id": "audio-test",
            "model": "canopylabs/orpheus-v1-english",
            "voice": "troy",
            "enable_long_tts": long_text,
            "protect_free_tier": False,
        },
    )
    message = "Hello world. " * 30 if long_text else "Hello world."
    extension, payload = await entity.async_get_tts_audio(
        message,
        "en",
        options={
            "normalize_audio": normalize,
            "response_format": output_format,
            "sample_rate": rate,
        },
    )
    assert extension == ("wav" if output_format == "mulaw" else output_format)
    assert payload
    chunks = client.async_synthesize_speech.await_count
    assert chunks > 1 if long_text else chunks == 1
    if long_text:
        client.check_tts_batch.assert_called_once()
    audio, duration = await _probe_playback(hass, tmp_path, extension, payload)
    assert audio["codec_name"] == codec
    assert int(audio["sample_rate"]) == rate
    assert audio["channels"] == 1
    assert duration == pytest.approx(chunks, abs=0.1)


async def _probe_playback(hass, tmp_path, extension, payload):
    """Measure the decoded duration without supplying out-of-band format hints."""
    output = tmp_path / f"speech.{extension}"
    await hass.async_add_executor_job(output.write_bytes, payload)
    process = await asyncio.create_subprocess_exec(
        "ffprobe",
        "-v",
        "error",
        "-show_streams",
        "-show_frames",
        "-of",
        "json",
        str(output),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=15)
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    assert process.returncode == 0, stderr.decode()
    probe = json.loads(stdout)
    audio = probe["streams"][0]
    # Piped FLAC has no duration header; decoded samples work for every codec.
    samples = sum(frame["nb_samples"] for frame in probe["frames"])
    return audio, samples / int(audio["sample_rate"])


@real_codecs
@pytest.mark.parametrize("rate", [None, 16000])
@pytest.mark.parametrize("native", [True, False])
async def test_mulaw_duration_after_ha_mp3_conversion(
    hass, tmp_path, monkeypatch, rate, native
):
    """Preserve one second of native or transcoded mu-law through HA playback."""
    source = b"\xff" * (rate or 8000) if native else tone_wav()
    client = Mock(
        usage=GroqUsage(), async_synthesize_speech=AsyncMock(return_value=source)
    )
    entity = GroqTTSEntity(
        hass,
        DummyEntry(),
        client,
        {"model": "canopylabs/orpheus-v1-english", "voice": "troy"},
    )
    options = {"response_format": "mulaw"}
    if rate is not None:
        options["sample_rate"] = rate
    extension, payload = await entity.async_get_tts_audio("Hello", "en", options)
    assert extension == "wav"

    async def stream():
        yield payload

    monkeypatch.setattr(
        ha_tts.ffmpeg, "get_ffmpeg_manager", lambda _: SimpleNamespace(binary="ffmpeg")
    )
    mp3 = b"".join(
        [
            chunk
            async for chunk in ha_tts._async_convert_audio(
                hass, extension, stream(), "mp3"
            )
        ]
    )
    audio, duration = await _probe_playback(hass, tmp_path, "mp3", mp3)
    assert audio["codec_name"] == "mp3"
    # MP3 encoder delay and frame padding can add 152 ms at 8 kHz.
    assert duration == pytest.approx(1, abs=0.2)


@real_codecs
@pytest.mark.parametrize("rate", TTS_SAMPLE_RATES)
async def test_ogg_sample_rates_match_installed_encoder(hass, rate, caplog):
    """Check every advertised rate against the same libopus options used for TTS."""
    entity = GroqTTSEntity(hass, DummyEntry(), Mock())
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        "pipe:0",
        *tts._ffmpeg_output_args("ogg", rate),
        "pipe:1",
    ]
    encode = entity._async_run_ffmpeg(command, tone_wav(), create_repair=False)
    if rate in tts_sample_rates("ogg"):
        assert (await encode).startswith(b"OggS")
        assert tts._normalize_sample_rate(rate, "ogg") == rate
    else:
        with pytest.raises(HomeAssistantError, match="ffmpeg failed"):
            await encode
        assert "ffmpeg error:" in caplog.text
        assert str(rate) in caplog.text
        with pytest.raises(ValueError, match="Unsupported TTS sample rate"):
            tts._normalize_sample_rate(rate, "ogg")


async def test_large_wav_drops_input_storage_before_transcription():
    import tracemalloc

    chunk = bytes(64 * 1024)
    size = 4 * 1024 * 1024

    async def stream():
        for _ in range(size // len(chunk)):
            yield chunk

    async def transcribe(**kwargs):
        assert len(kwargs["audio"]) == size + 44
        current, peak = tracemalloc.get_traced_memory()
        assert current < size + size // 2
        assert peak < size * 2
        return "ok"

    entity = GroqSTTEntity(
        DummyEntry(),
        {"model": "whisper-large-v3"},
        Mock(usage=GroqUsage(), async_transcribe_audio=transcribe),
    )
    metadata = stt.SpeechMetadata(
        language="en-US",
        format=stt.AudioFormats.WAV,
        codec=stt.AudioCodecs.PCM,
        bit_rate=stt.AudioBitRates.BITRATE_16,
        sample_rate=stt.AudioSampleRates.SAMPLERATE_16000,
        channel=stt.AudioChannels.CHANNEL_MONO,
    )
    tracemalloc.start()
    try:
        result = await entity.async_process_audio_stream(metadata, stream())
    finally:
        tracemalloc.stop()
    assert result.text == "ok"


async def test_ffmpeg_slots_span_reloads_and_drain_before_reuse(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry = MockConfigEntry(domain="groq", data={"api_key": "fixture"})
    entry.add_to_hass(hass)
    old = runtime.build_runtime(hass, entry).client
    new = runtime.build_runtime(hass, entry).client
    voices = [GroqTTSEntity(hass, entry, client) for client in (old, new)]
    launched = []
    cleaning = asyncio.Event()
    finish_cleanup = asyncio.Event()
    release = asyncio.Event()

    async def spawn(*cmd: str, **kwargs: Any) -> SimpleNamespace:
        launched.append(cmd[-1])
        return SimpleNamespace(returncode=0)

    async def communicate(
        process: SimpleNamespace, data: bytes | None
    ) -> tuple[bytes, bytes]:
        await release.wait()
        return b"audio", b""

    async def stop(process: SimpleNamespace) -> None:
        cleaning.set()
        await finish_cleanup.wait()

    monkeypatch.setattr(tts.asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(tts, "async_communicate_audio", communicate)
    monkeypatch.setattr(tts, "async_stop_audio_process", stop)
    tasks = []

    async def start(voice: GroqTTSEntity, label: str) -> asyncio.Task[bytes]:
        task = asyncio.create_task(voice._async_run_ffmpeg(["ffmpeg", label]))
        tasks.append(task)
        await asyncio.sleep(0)
        return task

    try:
        async with asyncio.timeout(3):
            first = await start(voices[0], "convert")
            second = await start(voices[1], "stitch")
            queued = await start(voices[0], "cancelled")
            next_call = await start(voices[1], "next")
            assert launched == ["convert", "stitch"]
            with monkeypatch.context() as limits:
                limits.setattr(audio_files, "MAX_FFMPEG_QUEUED", 2)
                with pytest.raises(GroqApiError, match="queue is full"):
                    await voices[0]._async_run_ffmpeg(["ffmpeg", "overflow"])
            queued.cancel()
            with pytest.raises(asyncio.CancelledError):
                await queued
            first.cancel()
            await cleaning.wait()
            assert launched == ["convert", "stitch"]
            finish_cleanup.set()
            with pytest.raises(asyncio.CancelledError):
                await first
            release.set()
            assert await asyncio.gather(second, next_call) == [b"audio", b"audio"]
            assert launched == ["convert", "stitch", "next"]
            await old.async_shutdown()
            with pytest.raises(GroqApiError, match="unloaded"):
                await voices[0]._async_run_ffmpeg(["ffmpeg", "retired"])
            assert len(launched) == 3
    finally:
        finish_cleanup.set()
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)
        await new.async_shutdown()


async def test_full_audio_queue_does_not_invalidate_ffmpeg(
    hass: HomeAssistant,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    entry = MockConfigEntry(domain="groq", data={"api_key": "fixture"})
    entry.add_to_hass(hass)
    client = runtime.build_runtime(hass, entry).client
    voice = GroqTTSEntity(
        hass,
        entry,
        client,
        {"model": "fixture", "voice": "fixture", "normalize_audio": True},
    )
    voice._ffmpeg_capabilities.add(("wav", True, None))
    monkeypatch.setattr(
        client, "async_synthesize_speech", AsyncMock(return_value=b"audio")
    )
    monkeypatch.setattr(audio_files, "MAX_FFMPEG_QUEUED", 0)
    budget = client.audio_resource_budget
    async with budget.ffmpeg_slot(), budget.ffmpeg_slot():
        assert await voice.async_get_tts_audio(
            "Hello", "en", {"response_format": "wav"}
        ) == (None, None)
    assert "Groq audio processing queue is full" in caplog.text
    assert ("wav", True, None) in voice._ffmpeg_capabilities
    await client.async_shutdown()
