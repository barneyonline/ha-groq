"""Cancellation-safe temporary files for ffmpeg audio stitching."""

from __future__ import annotations

import asyncio
import io
import logging
import shutil
import tempfile
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing, asynccontextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path

from homeassistant.core import HomeAssistant

from .async_utils import async_await_owned, async_finish
from .errors import GroqApiError, translated_error

_LOGGER = logging.getLogger(__name__)

MAX_FFMPEG_PROCESSES = 2
MAX_FFMPEG_QUEUED = 32
MAX_FFMPEG_OUTPUT_BYTES = 64 * 1024 * 1024
MAX_FFMPEG_STDERR_BYTES = 64 * 1024
FFMPEG_INPUT_CHUNK_BYTES = 64 * 1024
FFMPEG_PIPE_CLEANUP_TIMEOUT_SECONDS = 0.5
MAX_AUDIO_SPOOL_BYTES = 250 * 1024 * 1024


@dataclass(slots=True)
class _AudioSlots:
    """Bound active and queued jobs, releasing admission on cancellation."""

    capacity: int
    label: str
    _slots: asyncio.BoundedSemaphore = field(init=False)
    _jobs: int = 0

    def __post_init__(self) -> None:
        self._slots = asyncio.BoundedSemaphore(self.capacity)

    @asynccontextmanager
    async def __call__(self) -> AsyncIterator[None]:
        if self._jobs >= self.capacity + MAX_FFMPEG_QUEUED:
            raise GroqApiError(
                f"Groq {self.label} queue is full", translation_key="audio_busy"
            )
        self._jobs += 1
        try:
            async with self._slots:
                yield
        finally:
            self._jobs -= 1


@dataclass(slots=True)
class AudioResourceBudget:
    """Share FFmpeg capacity and temporary storage across one account."""

    used: int = 0
    failed_removals: dict[str, int] = field(default_factory=dict)
    ffmpeg_slot: _AudioSlots = field(
        default_factory=lambda: _AudioSlots(MAX_FFMPEG_PROCESSES, "audio processing")
    )
    recording_slot: _AudioSlots = field(
        default_factory=lambda: _AudioSlots(1, "recording")
    )

    def reserve(self, size: int) -> None:
        if self.used + size > MAX_AUDIO_SPOOL_BYTES:
            raise GroqApiError(
                "Groq temporary audio storage limit reached",
                translation_key="audio_busy",
            )
        self.used += size

    def release(self, size: int) -> None:
        """Return temporary storage after its owner has finished cleanup."""
        self.used -= size


async def _async_remove_audio_directory(
    hass: HomeAssistant,
    directory: str,
    budget: AudioResourceBudget | None,
    reserved: int,
) -> None:
    """Release charged bytes after the directory has been removed."""
    try:
        await hass.async_add_executor_job(shutil.rmtree, directory, False)
    except FileNotFoundError:
        pass
    except OSError as err:
        _LOGGER.warning("Could not remove temporary Groq audio files: %s", err)
        if budget is not None:
            budget.failed_removals[directory] = reserved
        return
    if budget is not None:
        budget.release(reserved)


async def _read_output(
    stream: asyncio.StreamReader, limit: int, truncate: bool
) -> bytes:
    """Bound decoded audio, and retain only a prefix while draining stderr."""
    with io.BytesIO() as content:
        while chunk := await stream.read(64 * 1024):
            remaining = limit - content.tell()
            if len(chunk) > remaining and not truncate:
                raise translated_error(
                    "ffmpeg output exceeded its byte limit", "ffmpeg_failed"
                )
            content.write(chunk[:remaining])
        return content.getvalue()


async def _feed_input(writer: asyncio.StreamWriter, content: bytes | None) -> None:
    """Feed input concurrently with output reads, closing stdin on every path."""
    try:
        if content:
            view = memoryview(content)
            with suppress(BrokenPipeError, ConnectionResetError):
                for start in range(0, len(view), FFMPEG_INPUT_CHUNK_BYTES):
                    writer.write(view[start : start + FFMPEG_INPUT_CHUNK_BYTES])
                    await writer.drain()
    finally:
        writer.close()


async def async_communicate_audio(
    process: asyncio.subprocess.Process, content: bytes | None
) -> tuple[bytes, bytes]:
    """Communicate without unbounded decoded output or abandoned pipe readers."""
    assert (
        process.stdin is not None
        and process.stdout is not None
        and process.stderr is not None
    )
    output = asyncio.create_task(
        _read_output(process.stdout, MAX_FFMPEG_OUTPUT_BYTES, False)
    )
    errors = asyncio.create_task(
        _read_output(process.stderr, MAX_FFMPEG_STDERR_BYTES, True)
    )
    feed = asyncio.create_task(_feed_input(process.stdin, content))
    tasks = (output, errors, feed)
    try:
        await asyncio.gather(*tasks)
        await process.wait()
        return output.result(), errors.result()
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await async_await_owned(asyncio.gather(*tasks, return_exceptions=True))


async def _discard_output(stream: asyncio.StreamReader) -> None:
    """Resume paused pipes and discard their remaining output in bounded reads."""
    while await stream.read(64 * 1024):
        pass


async def async_stop_audio_process(process: asyncio.subprocess.Process) -> None:
    """Stop the child and release both output pipes, including after child exit."""
    if process.returncode is None:
        with suppress(ProcessLookupError):
            process.kill()
    assert (
        process.stdin is not None
        and process.stdout is not None
        and process.stderr is not None
    )
    process.stdin.close()
    await async_await_owned(
        asyncio.create_task(
            _drain_audio_process(process, process.stdout, process.stderr)
        )
    )


async def _drain_audio_process(
    process: asyncio.subprocess.Process,
    stdout: asyncio.StreamReader,
    stderr: asyncio.StreamReader,
) -> None:
    """Allow paused pipes to drain without waiting indefinitely for descendants."""
    try:
        async with asyncio.timeout(FFMPEG_PIPE_CLEANUP_TIMEOUT_SECONDS):
            await asyncio.gather(
                _discard_output(stdout),
                _discard_output(stderr),
                process.wait(),
                return_exceptions=True,
            )
    except TimeoutError:
        # The high-level Process exposes no method to close its output pipes.
        # Closing its transport releases our ends even if a descendant writes.
        process._transport.close()  # type: ignore[attr-defined]


@asynccontextmanager
async def async_audio_chunk_paths(
    hass: HomeAssistant,
    chunks: AsyncGenerator[bytes],
    budget: AudioResourceBudget | None = None,
) -> AsyncIterator[list[str]]:
    """Spool chunks in order and own every write until the directory is removed."""
    if budget is not None and budget.failed_removals:
        # Move the retry batch out before awaiting so concurrent calls cannot
        # remove the same directory or release its charge twice.
        pending = budget.failed_removals
        budget.failed_removals = {}

        async def retry_removals() -> None:
            for path, size in pending.items():
                await _async_remove_audio_directory(hass, path, budget, size)

        await async_await_owned(asyncio.create_task(retry_removals()))

    creation = asyncio.ensure_future(
        hass.async_add_executor_job(tempfile.mkdtemp, "", "groq-audio-")
    )

    async def cleanup(directory: str, reserved: int) -> None:
        await async_await_owned(
            asyncio.create_task(
                _async_remove_audio_directory(hass, directory, budget, reserved)
            )
        )

    try:
        directory = await asyncio.shield(creation)
    except asyncio.CancelledError:
        # Creation may finish after cancellation. Remove the empty directory
        # before propagating cancellation to the caller.
        await cleanup(await async_finish(creation), 0)
        raise

    reserved = 0
    try:
        paths: list[str] = []
        async with aclosing(chunks):
            async for chunk in chunks:
                path = Path(directory) / f"chunk-{len(paths)}.wav"
                if budget is not None:
                    budget.reserve(len(chunk))
                    reserved += len(chunk)
                await async_await_owned(
                    asyncio.ensure_future(
                        hass.async_add_executor_job(path.write_bytes, chunk)
                    )
                )
                del chunk
                paths.append(str(path))
        yield paths
    finally:
        await cleanup(directory, reserved)
