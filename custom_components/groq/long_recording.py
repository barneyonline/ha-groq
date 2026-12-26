"""Bounded, opt-in transcription of local recordings."""

from __future__ import annotations

import asyncio
import io
import wave
from typing import NotRequired, TypedDict

from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError

from .api import GroqApiClient, transcription_guard_key
from .audio_files import async_communicate_audio, async_stop_audio_process
from .errors import translated_error, translated_service_error

MAX_RECORDING_BYTES = 64 * 1024 * 1024
_SAMPLE_RATE = 16000
_BYTES_PER_SECOND = _SAMPLE_RATE * 2
_MAX_SECONDS = 30 * 60
_CHUNK_BYTES = 10 * 60 * _BYTES_PER_SECOND
_OVERLAP_BYTES = 2 * _BYTES_PER_SECOND


async def _decode(audio: bytes) -> bytes:
    """Decode only the first audio stream, stopping just beyond the duration cap."""
    try:
        process = await asyncio.create_subprocess_exec(
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-protocol_whitelist",
            "cache,pipe",
            "-format_whitelist",
            "wav,mp3,flac,ogg,mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,aac",
            # M4A may keep its index at EOF. Let ffmpeg seek in the bounded
            # stdin stream without granting access to local paths or URLs.
            "-read_ahead_limit",
            "-1",
            "-i",
            "cache:pipe:0",
            "-map",
            "0:a:0",
            "-t",
            str(_MAX_SECONDS + 1),
            "-ac",
            "1",
            "-ar",
            str(_SAMPLE_RATE),
            "-f",
            "s16le",
            "pipe:1",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except OSError as err:
        raise translated_error("Cannot start ffmpeg", "ffmpeg_start_failed") from err
    try:
        async with asyncio.timeout(60):
            pcm, _ = await async_communicate_audio(process, audio)
    except (asyncio.CancelledError, TimeoutError, HomeAssistantError, OSError) as err:
        await async_stop_audio_process(process)
        if isinstance(err, (TimeoutError, OSError)):
            raise translated_error("Cannot decode recording", "ffmpeg_failed") from err
        raise
    if process.returncode or not pcm:
        raise translated_error("Cannot decode recording", "ffmpeg_failed")
    if len(pcm) > _MAX_SECONDS * _BYTES_PER_SECOND:
        message = "Long recordings are limited to 30 minutes"
        raise translated_service_error(message, "long_recording_duration")
    return pcm


def _wav_chunk(pcm: bytes, start: int) -> bytes:
    """Build one self-contained WAV upload off the event loop."""
    with io.BytesIO() as buffer:
        with wave.open(buffer, "wb") as output:
            output.setparams((1, 2, _SAMPLE_RATE, 0, "NONE", "not compressed"))
            output.writeframes(memoryview(pcm)[start : start + _CHUNK_BYTES])
        return buffer.getvalue()


def _merge(previous: str, current: str) -> str:
    """Remove a matching suffix/prefix within a short spoken overlap."""
    left = previous.rsplit(None, 16)[-16:]
    right = current.split(None, 16)
    for count in range(min(len(left), len(right)), 0, -1):
        if [word.casefold().strip(".,!?،؟") for word in left[-count:]] == [
            word.casefold().strip(".,!?،؟") for word in right[:count]
        ]:
            # The first transcript may end with an artificial full stop
            # when a chunk boundary cuts a sentence in half.
            if count < len(right) and not right[count - 1].endswith(
                (".", "!", "?", "؟")
            ):
                previous = previous.rstrip(".")
            current = " ".join(right[count:])
            break
    return f"{previous} {current}".strip()


class TranscriptionOptions(TypedDict):
    """Upload arguments shared by direct and chunked transcriptions."""

    model: str
    service_id: str | None
    protect_free_tier: bool
    language: NotRequired[str | None]
    prompt: NotRequired[str | None]
    config_subentry_id: NotRequired[str | None]


def ensure_recording_allowed(
    client: GroqApiClient, options: TranscriptionOptions
) -> None:
    """Apply the upload's service policy before each recording preparation step."""
    client.ensure_request_allowed(
        transcription_guard_key(options["service_id"], options["protect_free_tier"])
    )


async def async_transcribe_recording(
    hass: HomeAssistant,
    audio: bytes,
    client: GroqApiClient,
    options: TranscriptionOptions,
) -> str:
    """Send overlapping chunks sequentially using the service's normal API guard."""
    budget = client.audio_resource_budget
    async with budget.ffmpeg_slot():
        ensure_recording_allowed(client, options)
        # cache:pipe may spool the complete source while seeking in M4A.
        budget.reserve(len(audio))
        try:
            pcm = await _decode(audio)
        finally:
            budget.release(len(audio))
    text = ""
    start = 0
    while True:
        # Decoding or the previous upload may have outlasted another request.
        ensure_recording_allowed(client, options)
        chunk = await hass.async_add_executor_job(_wav_chunk, pcm, start)
        result = await client.async_transcribe_audio(
            audio=chunk, filename="recording.wav", **options
        )
        text = _merge(text, result)
        if start + _CHUNK_BYTES >= len(pcm):
            return text
        start += _CHUNK_BYTES - _OVERLAP_BYTES
