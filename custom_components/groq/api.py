"""Shared OpenAI-compatible Groq API client."""

from __future__ import annotations

import asyncio
import hmac
import io
import json
import logging
import math
import random
import time
from asyncio import CancelledError
from collections import OrderedDict, deque
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import aclosing, suppress
from contextvars import copy_context
from dataclasses import dataclass, field, replace
from functools import partial
from hashlib import sha256
from secrets import token_bytes
from typing import Any, cast
from urllib.parse import quote, urljoin

import aiohttp
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ConfigEntryAuthFailed

from .async_utils import RequestFlight, async_await_owned
from .attachments import MAX_IMAGE_REQUEST_BYTES, image_count
from .audio_files import AudioResourceBudget
from .citations import citation_metadata, extract_citations, large_citation_metadata
from .compound_tools import (
    compound_builtin_tools_payload_value,
    compound_builtin_tools_require_latest,
)
from .const import (
    GROQ_FREE_TIER_LIMITS,
    MAX_TOOL_ARGUMENT_CHARS,
    MAX_TOOL_CALLS_PER_ROUND,
    RESPONSE_CHUNKS_PER_YIELD,
    stt_language_hint,
)
from .errors import (
    GroqApiError,
    GroqResponseError,
    safe_error_payload,
    translated_error,
    translated_service_error,
)
from .json_utils import (
    JSON_EXECUTOR_THRESHOLD,
    estimated_json_size_exceeds,
    minimum_json_size_exceeds,
)
from .model_registry import GroqModel, model_from_api, supports_reasoning_effort
from .rate_limit import GroqRateLimiter
from .repairs import async_create_model_access_issue, async_delete_model_access_issue
from .streaming import ChatStream
from .structured import (
    requests_structured_output,
    invalid_response_format,
    validate_json_schema_data,
    validate_structured_options,
)
from .tool_admission import ToolCallSlots
from .usage import GroqUsage

_LOGGER = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
CHAT_COMPLETIONS_PATH = "/chat/completions"
MODELS_PATH = "/models"
AUDIO_TRANSCRIPTIONS_PATH = "/audio/transcriptions"
AUDIO_SPEECH_PATH = "/audio/speech"
JSON_REQUEST_TIMEOUT = aiohttp.ClientTimeout(total=60)
STREAM_REQUEST_TIMEOUT = aiohttp.ClientTimeout(total=60)
TTS_REQUEST_TIMEOUT = aiohttp.ClientTimeout(total=30)
AUDIO_REQUEST_RETRIES = 1
AUDIO_RETRY_DELAY_SECONDS = 1
AUDIO_RETRY_JITTER_SECONDS = 0.5
MODEL_DETAIL_CONCURRENCY = 5
MAX_SPEECH_CACHE_BYTES = 64 * 1024 * 1024
MAX_SPEECH_INFLIGHT = 8
MAX_SPEECH_QUEUED = 32
MAX_JSON_RESPONSE_BYTES = 10 * 1024 * 1024
MAX_STREAM_RESPONSE_BYTES = 10 * 1024 * 1024
MAX_AUDIO_RESPONSE_BYTES = 25 * 1024 * 1024
RESPONSE_READ_CHUNK_BYTES = 64 * 1024
STREAM_LINES_PER_YIELD = 256
GROQ_MODEL_VERSION_HEADER = "Groq-Model-Version"
GROQ_LATEST_MODEL_VERSION = "latest"
RATE_LIMIT_WINDOW_SECONDS = 60
RATE_LIMIT_DAY_SECONDS = 24 * 60 * 60
BROWSER_SEARCH_MODELS = frozenset({"openai/gpt-oss-20b", "openai/gpt-oss-120b"})
RESERVED_CHAT_BODY_OPTIONS = frozenset(
    {"messages", "model", "stream", "tool_choice", "tools"}
)

_CLIENTSESSION_FACTORY: Callable[[HomeAssistant], aiohttp.ClientSession] | None = None


def _load_clientsession_factory() -> Callable[[HomeAssistant], aiohttp.ClientSession]:
    """Import and return Home Assistant's shared session helper."""
    from homeassistant.helpers.aiohttp_client import async_get_clientsession as _get

    return cast(Callable[[HomeAssistant], aiohttp.ClientSession], _get)


async def async_preload_clientsession_helper(hass: HomeAssistant) -> None:
    """Load the session helper before request handling reaches latency-sensitive code."""
    global _CLIENTSESSION_FACTORY
    if _CLIENTSESSION_FACTORY is not None:
        return
    _CLIENTSESSION_FACTORY = await hass.async_add_executor_job(
        _load_clientsession_factory
    )


def async_get_clientsession(hass: HomeAssistant) -> aiohttp.ClientSession:
    """Return Home Assistant's shared aiohttp session."""
    global _CLIENTSESSION_FACTORY
    if _CLIENTSESSION_FACTORY is None:
        _CLIENTSESSION_FACTORY = _load_clientsession_factory()
    return _CLIENTSESSION_FACTORY(hass)


@dataclass(frozen=True, slots=True)
class TextGenerationRequest:
    """Request data for text generation."""

    prompt: str
    model: str
    messages: list[dict[str, Any]] | None = None
    system_prompt: str | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    top_p: float | None = None
    stop: str | list[str] | None = None
    seed: int | None = None
    service_tier: str | None = None
    reasoning_effort: str | None = None
    reasoning_format: str | None = None
    include_reasoning: bool | None = None
    stream: bool = False
    browser_search: bool = False
    compound_builtin_tools: str | list[str] | tuple[str, ...] | set[str] | None = None
    extra_body: dict[str, Any] | None = None
    api_key: str | None = None
    service_id: str | None = None
    protect_free_tier: bool = True
    config_subentry_id: str | None = None


@dataclass(frozen=True, slots=True)
class StructuredGenerationRequest(TextGenerationRequest):
    """Request data for structured JSON generation."""

    schema: dict[str, Any] | None = None
    schema_name: str = "response"
    strict: bool = False

    def __post_init__(self) -> None:
        """Native structured output owns the format before validation and caching."""
        if self.extra_body and "response_format" in self.extra_body:
            body = self.extra_body.copy()
            del body["response_format"]
            object.__setattr__(self, "extra_body", body or None)


@dataclass(frozen=True, slots=True)
class VisionRequest(TextGenerationRequest):
    """Request data for vision analysis."""

    image_url: str = ""


@dataclass(frozen=True, slots=True)
class SpeechRequest:
    """Request data for text-to-speech generation."""

    text: str
    model: str
    voice: str
    response_format: str = "wav"
    sample_rate: int | None = None
    speed: float | None = None
    api_key: str | None = None
    service_id: str | None = None
    protect_free_tier: bool = True
    cache_max: int = 256
    config_subentry_id: str | None = None


@dataclass(slots=True)
class _TTSUsageState:
    """Local text-to-speech usage counters for known free-tier limits."""

    request_timestamps: deque[float] = field(default_factory=deque)
    token_timestamps: deque[tuple[float, int]] = field(default_factory=deque)
    minute_request_timestamps: deque[float] = field(default_factory=deque)
    minute_token_timestamps: deque[tuple[float, int]] = field(default_factory=deque)
    daily_token_total: int = 0
    minute_token_total: int = 0


SpeechCacheKey = tuple[str, str, str, int | None, float | None, str]


@dataclass(frozen=True, slots=True)
class ChatCompletionResult:
    """Normalized chat completion response."""

    text: str
    model: str | None
    usage: dict[str, Any]
    raw: dict[str, Any]
    reasoning: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    executed_tools: list[dict[str, Any]] | None = None
    usage_breakdown: dict[str, Any] | None = None
    citations: list[dict[str, str]] | None = None

    @property
    def content(self) -> str:
        """Return generated text content."""
        return self.text


def normalize_base_url(url: str | None) -> str:
    """Normalize configured Groq URL to the OpenAI-compatible base URL."""
    if not url:
        return DEFAULT_BASE_URL
    cleaned = url.rstrip("/")
    if cleaned.endswith("/audio/speech"):
        cleaned = cleaned.removesuffix("/audio/speech")
    return cleaned


def _ensure_response_content_length(
    response: aiohttp.ClientResponse,
    limit: int,
    response_type: str,
) -> None:
    """Reject a response whose declared body exceeds its byte ceiling."""
    raw_length = response.headers.get("content-length")
    if raw_length is None:
        return
    try:
        content_length = int(raw_length)
    except ValueError:
        return
    if content_length > limit:
        raise GroqResponseError(
            f"Groq {response_type} response exceeded the {limit} byte limit"
        )


async def _read_limited_response(
    response: aiohttp.ClientResponse,
    limit: int,
    response_type: str,
) -> bytes:
    """Read a provider response without buffering more than the byte ceiling."""
    _ensure_response_content_length(response, limit, response_type)
    with io.BytesIO() as buffer:
        chunks_since_yield = 0
        async for chunk in response.content.iter_chunked(RESPONSE_READ_CHUNK_BYTES):
            if buffer.tell() + len(chunk) > limit:
                raise GroqResponseError(
                    f"Groq {response_type} response exceeded the {limit} byte limit"
                )
            buffer.write(chunk)
            # Buffered reads can complete without suspending the caller.
            chunks_since_yield += 1
            if chunks_since_yield >= RESPONSE_CHUNKS_PER_YIELD:
                await asyncio.sleep(0)
                chunks_since_yield = 0
        return buffer.getvalue()


def _finite_number(token: str) -> float:
    """Check each number before duplicate JSON keys can hide invalid values."""
    number = float(token)
    if not math.isfinite(number):
        raise ValueError("Groq returned a non-finite number")
    return number


def decode_finite_json(value: bytes | str) -> Any:
    """Require finite numbers in provider responses and nested tool arguments."""
    return json.loads(value, parse_float=_finite_number, parse_constant=_finite_number)


async def async_decode_json_body[BodyT: bytes | str, T](
    hass: HomeAssistant,
    decode: Callable[[BodyT], T],
    body: BodyT,
) -> T:
    """Keep normal responses inline and offload large JSON parsing."""
    if len(body) >= JSON_EXECUTOR_THRESHOLD:
        return await hass.async_add_executor_job(decode, body)
    return decode(body)


async def _iter_limited_response_lines(
    response: aiohttp.ClientResponse,
    limit: int,
    response_type: str,
) -> AsyncGenerator[bytes]:
    """Yield response lines while bounding chunked and single-line streams."""
    _ensure_response_content_length(response, limit, response_type)
    total_bytes = 0
    pending = bytearray()
    scanned = 0
    checkpoint_bytes = RESPONSE_READ_CHUNK_BYTES
    chunks_since_yield = 0
    async for chunk in response.content.iter_chunked(RESPONSE_READ_CHUNK_BYTES):
        total_bytes += len(chunk)
        if total_bytes > limit:
            raise GroqResponseError(
                f"Groq {response_type} exceeded the response byte limit"
            )
        pending.extend(chunk)
        chunks_since_yield += 1
        extended_size = len(pending)
        while (newline := pending.find(b"\n", scanned)) >= 0:
            yield bytes(pending[: newline + 1])
            del pending[: newline + 1]
            scanned = 0
        scanned = len(pending)
        if scanned < extended_size:
            # Complete lines reach the SSE consumer's own checkpoints.
            checkpoint_bytes = RESPONSE_READ_CHUNK_BYTES
        # Tiny ready fragments can span many short lines without reaching the
        # consumer's byte or line checkpoints. Count them across line boundaries.
        if (
            scanned >= checkpoint_bytes
            or chunks_since_yield >= RESPONSE_CHUNKS_PER_YIELD
        ):
            await asyncio.sleep(0)
            checkpoint_bytes = scanned + RESPONSE_READ_CHUNK_BYTES
            chunks_since_yield = 0
    if pending:
        yield bytes(pending)


def transcription_guard_key(
    service_id: str | None, protect_free_tier: bool
) -> str | None:
    """Use the same service cooldown for recording preparation and upload."""
    return service_id if protect_free_tier else None


def browser_search_error(
    model: str, *, structured: bool, response_format: object
) -> tuple[str, str] | None:
    """Return a translation key and fallback for incompatible search options."""
    if model not in BROWSER_SEARCH_MODELS:
        return (
            "unsupported_browser_search_model",
            "Browser search requires a supported GPT-OSS model.",
        )
    if structured or requests_structured_output(response_format):
        return (
            "browser_search_structured_output",
            "Browser search cannot be combined with structured output.",
        )
    return None


def validate_chat_format(request: TextGenerationRequest) -> None:
    """Validate the effective chat format before dispatch or cache lookup."""
    response_format = (request.extra_body or {}).get("response_format")
    if invalid_response_format(response_format):
        raise translated_service_error(
            "Set response_format to a string or an object with a non-empty type field.",
            "invalid_chat_response_format",
        )
    if request.browser_search and (
        error := browser_search_error(
            request.model,
            structured=isinstance(request, StructuredGenerationRequest),
            response_format=response_format,
        )
    ):
        key, message = error
        raise translated_service_error(message, key)


def build_text_generation_payload(request: TextGenerationRequest) -> dict[str, Any]:
    """Build an OpenAI-compatible chat completion payload."""
    messages: list[dict[str, Any]] = (
        list(request.messages)
        if request.messages is not None
        else [{"role": "user", "content": request.prompt}]
    )
    if request.system_prompt:
        messages.insert(0, {"role": "system", "content": request.system_prompt})

    payload: dict[str, Any] = {
        "model": request.model,
        "messages": messages,
    }
    if request.temperature is not None:
        payload["temperature"] = request.temperature
    if request.max_tokens is not None:
        payload["max_completion_tokens"] = request.max_tokens
    if request.top_p is not None:
        payload["top_p"] = request.top_p
    if request.stop:
        payload["stop"] = request.stop
    if request.seed is not None:
        payload["seed"] = request.seed
    if request.service_tier:
        payload["service_tier"] = request.service_tier
    if request.reasoning_effort:
        payload["reasoning_effort"] = request.reasoning_effort
    if request.reasoning_format:
        payload["reasoning_format"] = request.reasoning_format
    elif request.include_reasoning is not None:
        payload["include_reasoning"] = request.include_reasoning
    if request.stream:
        payload["stream"] = True
    if request.extra_body:
        # Merge last so the advanced passthrough can cover newly added Groq
        # chat-create options without changing the integration schema first.
        # Keep integration-managed fields out of the passthrough so a raw body
        # option cannot bypass model, prompt, or streaming validation.
        payload.update(
            {
                key: value
                for key, value in request.extra_body.items()
                if value is not None and key not in RESERVED_CHAT_BODY_OPTIONS
            }
        )
    # Validate the effective effort after inherited settings and body overrides.
    if not supports_reasoning_effort(request.model, payload.get("reasoning_effort")):
        raise translated_service_error(
            "Choose a reasoning effort supported by the selected model or remove "
            "reasoning_effort from advanced request options.",
            "invalid_reasoning_effort",
        )
    if payload.get("reasoning_effort") == "":
        del payload["reasoning_effort"]
    if request.compound_builtin_tools is not None:
        compound_custom = payload.get("compound_custom")
        if isinstance(compound_custom, dict):
            compound_custom = dict(compound_custom)
        else:
            compound_custom = {}
        tools = compound_custom.get("tools")
        if isinstance(tools, dict):
            tools = dict(tools)
        else:
            tools = {}
        tools["enabled_tools"] = compound_builtin_tools_payload_value(
            request.compound_builtin_tools
        )
        compound_custom["tools"] = tools
        payload["compound_custom"] = compound_custom
    if request.tools is not None:
        payload["tools"] = request.tools
    if request.tool_choice is not None:
        payload["tool_choice"] = request.tool_choice
    validate_chat_format(request)
    if request.browser_search:
        payload["tools"] = [*(request.tools or []), {"type": "browser_search"}]
    return payload


def build_structured_generation_payload(
    request: StructuredGenerationRequest,
) -> dict[str, Any]:
    """Build a chat completion payload for structured JSON output."""
    payload = build_text_generation_payload(request)
    if request.schema:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": request.schema_name,
                "schema": request.schema,
                "strict": request.strict,
            },
        }
    else:
        payload["response_format"] = {"type": "json_object"}
    return payload


def vision_messages(request: VisionRequest) -> list[dict[str, Any]]:
    """Share image and prompt content across text and structured vision requests."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": request.prompt},
                {"type": "image_url", "image_url": {"url": request.image_url}},
            ],
        }
    ]


def build_vision_payload(request: VisionRequest) -> dict[str, Any]:
    """Build an OpenAI-compatible multimodal chat completion payload."""
    payload = build_text_generation_payload(request)
    payload["messages"] = vision_messages(request)
    if request.system_prompt:
        payload["messages"].insert(
            0,
            {"role": "system", "content": request.system_prompt},
        )
    return payload


def _compound_builtin_tools_from_payload(payload: dict[str, Any] | None) -> Any:
    """Return enabled Compound built-in tools from a chat payload."""
    if not isinstance(payload, dict):
        return None
    compound_custom = payload.get("compound_custom")
    if not isinstance(compound_custom, dict):
        return None
    tools = compound_custom.get("tools")
    if not isinstance(tools, dict):
        return None
    return tools.get("enabled_tools")


def _compound_model_version_for_payload(payload: dict[str, Any] | None) -> str | None:
    """Return the Compound system version header needed by a chat payload."""
    if compound_builtin_tools_require_latest(
        _compound_builtin_tools_from_payload(payload)
    ):
        return GROQ_LATEST_MODEL_VERSION
    return None


def extract_chat_text(payload: dict[str, Any]) -> str:
    """Extract assistant text from an OpenAI-compatible chat response."""
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise GroqResponseError("Groq response did not include choices")
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(message, dict):
        raise GroqResponseError("Groq response did not include a message")
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        if parts:
            return "\n".join(parts)
    calls = message.get("tool_calls")
    if isinstance(calls, list) and any(isinstance(call, dict) for call in calls):
        return ""
    raise GroqResponseError("Groq response did not include text content")


def extract_chat_reasoning(payload: dict[str, Any]) -> str | None:
    """Extract reasoning text from a Groq chat response when present."""
    message = _extract_chat_message(payload)
    if message is None:
        return None
    reasoning = message.get("reasoning") or message.get("reasoning_content")
    return reasoning if isinstance(reasoning, str) else None


def extract_tool_calls(
    payload: dict[str, Any],
    *,
    parsed_arguments: Mapping[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]] | None:
    """Extract assistant tool calls from an OpenAI-compatible chat response."""
    message = _extract_chat_message(payload)
    if message is None:
        return None
    tool_calls = message.get("tool_calls")
    if tool_calls is None:
        return None
    if not isinstance(tool_calls, list):
        raise GroqResponseError("Groq returned an invalid tool call list")
    # Some compatible providers omit the finish reason. An explicit reason
    # must confirm completion of the entire batch before any local tools run.
    if (
        tool_calls
        and payload["choices"][0].get("finish_reason", "tool_calls") != "tool_calls"
    ):
        raise GroqResponseError("Groq did not finish the tool calls")
    if len(tool_calls) > MAX_TOOL_CALLS_PER_ROUND:
        raise GroqResponseError("Groq returned too many tool calls in one round")
    if parsed_arguments is None and _tool_arguments_exceed_limit(tool_calls):
        raise GroqResponseError("Groq tool arguments exceeded the size limit")

    parsed_calls: list[dict[str, Any]] = []
    for tool_call in tool_calls:
        if not isinstance(tool_call, dict):
            raise GroqResponseError("Groq returned an invalid tool call")
        parsed_call = dict(tool_call)
        function = parsed_call.get("function")
        if isinstance(function, dict):
            parsed_function = dict(function)
            parsed_function.pop("parsed_arguments", None)
            arguments = parsed_function.get("arguments")
            if parsed_arguments is not None:
                parsed_function["parsed_arguments"] = parsed_arguments[tool_call["id"]]
            elif isinstance(arguments, str):
                with suppress(ValueError, RecursionError):
                    parsed_function["parsed_arguments"] = decode_finite_json(arguments)
            parsed_call["function"] = parsed_function
        parsed_calls.append(parsed_call)
    return parsed_calls or None


def _tool_argument_sizes(tool_calls: list[Any]) -> tuple[int, list[dict[str, Any]]]:
    string_chars = 0
    object_arguments: list[dict[str, Any]] = []
    for call in tool_calls:
        function = call.get("function") if isinstance(call, dict) else None
        if isinstance(function, dict):
            value = function.get("arguments")
            if isinstance(value, str):
                string_chars += len(value)
            elif isinstance(value, dict):
                object_arguments.append(value)
    return string_chars, object_arguments


def _tool_arguments_exceed_limit(tool_calls: list[Any]) -> bool:
    string_chars, object_arguments = _tool_argument_sizes(tool_calls)
    remaining = MAX_TOOL_ARGUMENT_CHARS - string_chars
    if remaining < 0:
        return True
    if not object_arguments or not estimated_json_size_exceeds(
        {"arguments": object_arguments}, remaining + 1, use_encoded_upper_bound=True
    ):
        return False
    # Object arguments have no wire string. Measure compact JSON only when the
    # upper bound cannot establish admission.
    for argument in object_arguments:
        if minimum_json_size_exceeds(argument, remaining):
            return True
        remaining -= len(
            json.dumps(argument, separators=(",", ":"), ensure_ascii=False)
        )
        if remaining < 0:
            return True
    return False


def large_tool_arguments(tool_calls: Any) -> bool:
    """Estimate whether a round's arguments require executor preparation."""
    if not isinstance(tool_calls, list) or len(tool_calls) > MAX_TOOL_CALLS_PER_ROUND:
        return False
    string_chars, object_arguments = _tool_argument_sizes(tool_calls)
    return string_chars >= JSON_EXECUTOR_THRESHOLD or (
        bool(object_arguments)
        and estimated_json_size_exceeds(
            {"arguments": object_arguments},
            JSON_EXECUTOR_THRESHOLD - string_chars,
            use_encoded_upper_bound=True,
        )
    )


def extract_executed_tools(payload: dict[str, Any]) -> list[dict[str, Any]] | None:
    """Extract Compound executed tool metadata when present."""
    message = _extract_chat_message(payload)
    if message is None:
        return None
    executed_tools = message.get("executed_tools")
    if not isinstance(executed_tools, list):
        return None
    return [tool for tool in executed_tools if isinstance(tool, dict)]


def _extract_chat_message(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Return the first assistant message from a chat response."""
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(message, dict):
        return None
    return message


class GroqApiClient:
    """Async Groq API client for OpenAI-compatible endpoints."""

    def __init__(
        self,
        hass: HomeAssistant,
        *,
        api_key: str | None,
        base_url: str | None = None,
        session: aiohttp.ClientSession | None = None,
        rate_limiter: GroqRateLimiter | None = None,
        request_timeout: aiohttp.ClientTimeout | None = None,
        stream_timeout: aiohttp.ClientTimeout | None = None,
        auth_failure_callback: Callable[[], None] | None = None,
        entry_id: str | None = None,
        audio_resource_budget: AudioResourceBudget | None = None,
        tool_slots: ToolCallSlots | None = None,
        repair_context_is_current: Callable[[], bool] | None = None,
    ) -> None:
        self._hass = hass
        self.usage = GroqUsage()
        self.tool_slots = tool_slots or ToolCallSlots()
        self.audio_resource_budget = audio_resource_budget or AudioResourceBudget()
        self._entry_id = entry_id
        self._closed = False
        self._api_key = api_key
        self._base_url = normalize_base_url(base_url)
        self._session = session
        self._rate_limiter = rate_limiter or GroqRateLimiter()
        self._request_timeout = request_timeout or JSON_REQUEST_TIMEOUT
        self._stream_timeout = stream_timeout or STREAM_REQUEST_TIMEOUT
        self._auth_failure_callback = auth_failure_callback
        self._repair_context_is_current = repair_context_is_current
        self._available = True
        self._unavailable_reason: str | None = None
        self._speech_caches: dict[
            str,
            OrderedDict[
                tuple[str, str, str, int | None, float | None, str],
                bytes,
            ],
        ] = {}
        self._tts_usage: dict[str, _TTSUsageState] = {}
        self._speech_cache_order: OrderedDict[tuple[str, SpeechCacheKey], int] = (
            OrderedDict()
        )
        self._speech_cache_bytes = 0
        self._speech_namespace_context = token_bytes(32)
        self._speech_inflight: dict[SpeechRequest, RequestFlight[bytes]] = {}
        self._speech_slots = asyncio.Semaphore(MAX_SPEECH_INFLIGHT)
        self._speech_active: set[SpeechRequest] = set()
        self._model_refresh: RequestFlight[list[GroqModel]] | None = None

    async def async_shutdown(self) -> None:
        """Cancel owned requests and release caches when the entry unloads."""
        self._closed = True
        self.usage.close()
        tasks: list[asyncio.Task[Any]] = []
        for request, flight in self._speech_inflight.items():
            tasks.append(flight.task)
            # Queued workers wake on slot release and report the closed entry.
            if request in self._speech_active and not flight.task.cancelling():
                flight.task.cancel()
        if self._model_refresh is not None:
            task = self._model_refresh.task
            tasks.append(task)
            if not task.cancelling():
                task.cancel()
        try:
            if tasks:
                await async_await_owned(asyncio.gather(*tasks, return_exceptions=True))
        finally:
            self._speech_caches.clear()
            self._speech_cache_order.clear()
            self._speech_cache_bytes = 0
            self._tts_usage.clear()

    def _speech_finished(
        self, request: SpeechRequest, task: asyncio.Task[bytes]
    ) -> None:
        """Retrieve the worker outcome and remove the completed flight."""
        if not task.cancelled():
            task.exception()
        self._speech_inflight.pop(request, None)

    def _authentication_failed(self) -> ConfigEntryAuthFailed:
        """Notify the config entry and return an authentication failure."""
        if self._auth_failure_callback is not None and self.can_update_repairs:
            self._auth_failure_callback()
        return ConfigEntryAuthFailed("Authentication failed for Groq API")

    def ensure_open(self) -> None:
        """Reject new work after the entry has unloaded."""
        if self._closed:
            raise GroqApiError("Groq config entry has been unloaded")

    def ensure_request_allowed(self, guard_key: str | None) -> None:
        """Reject retired clients and active local cooldowns before request work."""
        self.ensure_open()
        self._rate_limiter.raise_if_blocked(guard_key)

    @property
    def base_url(self) -> str:
        """Return the normalized API base URL."""
        return self._base_url

    @property
    def available(self) -> bool:
        """Return whether the last Groq API interaction succeeded."""
        return self._available

    @property
    def can_update_repairs(self) -> bool:
        """Allow repair updates only for the client's current configuration."""
        return not self._closed and (
            self._repair_context_is_current is None or self._repair_context_is_current()
        )

    async def async_list_models(self, *, hydrate: bool = True) -> list[GroqModel]:
        """Return available models, sharing overlapping detail refreshes."""
        if not hydrate:
            return await self._async_list_models(hydrate=False)
        while True:
            if self._closed:
                raise GroqApiError("Groq config entry has been unloaded")
            flight = self._model_refresh
            if flight is None or flight.task.done():
                flight = RequestFlight(
                    asyncio.create_task(self._async_list_models(hydrate=True))
                )
                self._model_refresh = flight
                flight.task.add_done_callback(self._model_refresh_finished)
                break
            if not flight.task.cancelling():
                break
            await flight.async_wait_for_cleanup()
        try:
            models = await flight.async_wait()
            self.ensure_open()
            return list(models)
        except CancelledError:
            caller = asyncio.current_task()
            if (
                self._closed
                and flight.task.cancelled()
                and not (caller and caller.cancelling())
            ):
                raise GroqApiError("Groq config entry has been unloaded") from None
            raise

    def _model_refresh_finished(self, task: asyncio.Task[list[GroqModel]]) -> None:
        """Drop the completed refresh without retaining catalog data or exceptions."""
        if not task.cancelled():
            # The last shielded waiter may have cancelled as the worker failed.
            task.exception()
        if self._model_refresh is not None and self._model_refresh.task is task:
            self._model_refresh = None

    async def _async_list_models(self, *, hydrate: bool) -> list[GroqModel]:
        """Fetch the catalog and fill in missing token limits when requested."""
        payload = await self._request_json("GET", MODELS_PATH)
        data = payload.get("data")
        if not isinstance(data, list):
            raise GroqResponseError("Groq models response did not include a data list")
        model_items = [item for item in data if isinstance(item, dict)]
        models = [model_from_api(item) for item in model_items]
        if not hydrate:
            return models
        return await self._async_hydrate_models(models, model_items)

    async def async_retrieve_model(
        self,
        model_id: str,
        *,
        stop_admission: Callable[[], None] | None = None,
        catalogue_row: dict[str, Any] | None = None,
    ) -> GroqModel:
        """Return detailed metadata for one Groq model."""
        payload = await self._request_json(
            "GET",
            f"{MODELS_PATH}/{quote(model_id, safe='')}",
            stop_admission=stop_admission,
        )
        return model_from_api(payload, catalogue_row=catalogue_row)

    async def _async_hydrate_models(
        self,
        models: list[GroqModel],
        raw_models: list[dict[str, Any]] | None = None,
    ) -> list[GroqModel]:
        """Fetch missing limits in list order with a bounded worker pool."""
        pending = deque(
            index
            for index, model in enumerate(models)
            # A sparse detail response defaults to active. Never let it undo
            # an explicit account-level exclusion from the catalogue.
            if model.active
            and (
                model.context_window is None
                or model.max_completion_tokens is None
                or (
                    raw_models is not None
                    and (
                        "context_window" not in raw_models[index]
                        or "max_completion_tokens" not in raw_models[index]
                    )
                )
            )
        )
        if not pending:
            return models
        hydrated = models.copy()

        async def hydrate() -> None:
            while pending:
                index = pending.popleft()
                model_id = models[index].model_id
                raw = raw_models[index] if raw_models is not None else {}
                try:
                    detail = await self.async_retrieve_model(
                        model_id,
                        stop_admission=pending.clear,
                        catalogue_row=raw,
                    )
                except ConfigEntryAuthFailed:
                    # Keep list metadata for this row and any skipped rows.
                    return
                except GroqApiError as err:
                    _LOGGER.debug(
                        "Could not fetch Groq model detail for %s: %s", model_id, err
                    )
                    continue
                if detail.model_id == model_id:
                    listed = models[index]
                    # A detail response can contain just the missing limits.
                    # Preserve account-specific evidence from the catalogue.
                    hydrated[index] = replace(
                        detail,
                        owned_by=detail.owned_by or listed.owned_by,
                        context_window=raw.get("context_window")
                        or detail.context_window
                        or listed.context_window,
                        max_completion_tokens=raw.get("max_completion_tokens")
                        or detail.max_completion_tokens
                        or listed.max_completion_tokens,
                    )

        tasks = [
            asyncio.create_task(hydrate())
            for _ in range(min(MODEL_DETAIL_CONCURRENCY, len(pending)))
        ]
        try:
            await asyncio.gather(*tasks)
            return hydrated
        except BaseException:
            for task in tasks:
                if not task.done() and not task.cancelling():
                    task.cancel()
            await async_await_owned(asyncio.gather(*tasks, return_exceptions=True))
            raise

    async def async_generate_text(
        self,
        request: TextGenerationRequest,
    ) -> ChatCompletionResult:
        """Generate text with the chat completions API."""
        payload = await self._request_json(
            "POST",
            CHAT_COMPLETIONS_PATH,
            json_payload=build_text_generation_payload(request),
            api_key=request.api_key,
            guard_key=self._guard_key(request),
            repair_service_id=request.service_id,
            repair_subentry_id=request.config_subentry_id,
        )
        return await self._async_chat_result(payload, request.service_id)

    async def async_stream_text(
        self,
        request: TextGenerationRequest,
    ) -> AsyncGenerator[str]:
        """Stream generated text chunks from the chat completions API."""
        async with aclosing(
            self._async_stream_completion(request, collect_text=False)
        ) as chunks:
            async for chunk in chunks:
                if isinstance(chunk, str):
                    yield chunk

    async def async_stream_chat(
        self, request: TextGenerationRequest
    ) -> AsyncGenerator[str | ChatCompletionResult]:
        """Stream text followed by one fully assembled result with metadata."""
        async with aclosing(
            self._async_stream_completion(request, collect_text=True)
        ) as chunks:
            async for chunk in chunks:
                yield chunk

    async def _async_stream_completion(
        self, request: TextGenerationRequest, *, collect_text: bool
    ) -> AsyncGenerator[str | ChatCompletionResult]:
        """Drive and validate the response for both public streaming adapters."""
        payload = build_text_generation_payload(request)
        payload["stream"] = True
        stream = ChatStream(request.model, collect_text=collect_text)
        async with aclosing(
            self._request_stream(
                "POST",
                CHAT_COMPLETIONS_PATH,
                json_payload=payload,
                api_key=request.api_key,
                guard_key=self._guard_key(request),
                repair_service_id=request.service_id,
                repair_subentry_id=request.config_subentry_id,
            )
        ) as events:
            async for event in events:
                if content := stream.add(event):
                    yield content
        parsed_arguments: dict[str, dict[str, Any]] | None = (
            {} if collect_text else None
        )
        assemble = partial(stream.result, parsed_arguments=parsed_arguments)
        result = (
            await self._hass.async_add_executor_job(assemble)
            if stream.tool_argument_chars >= JSON_EXECUTOR_THRESHOLD
            else assemble()
        )
        if collect_text:
            yield await self._async_chat_result(
                result, request.service_id, parsed_arguments=parsed_arguments
            )
        else:
            self.usage.record(request.service_id, stream.usage)

    async def async_generate_structured(
        self,
        request: StructuredGenerationRequest,
    ) -> dict[str, Any]:
        """Generate structured JSON with the chat completions API."""
        payload = await self._request_json(
            "POST",
            CHAT_COMPLETIONS_PATH,
            json_payload=build_structured_generation_payload(request),
            api_key=request.api_key,
            guard_key=self._guard_key(request),
            repair_service_id=request.service_id,
            repair_subentry_id=request.config_subentry_id,
        )
        result = await self._async_chat_result(payload, request.service_id)
        try:
            parsed = await async_decode_json_body(self._hass, json.loads, result.text)
        except json.JSONDecodeError as err:
            raise GroqResponseError(
                "Groq structured response was not valid JSON"
            ) from err
        if request.schema is not None:
            await self._hass.async_add_executor_job(
                validate_json_schema_data, parsed, request.schema
            )
        return {
            "text": result.text,
            "data": parsed,
            "model": result.model,
            "usage": result.usage,
            "cached": False,
        }

    async def async_analyze_image(
        self,
        request: VisionRequest,
    ) -> ChatCompletionResult:
        """Analyze an image with an OpenAI-compatible vision payload."""
        payload = await self._request_json(
            "POST",
            CHAT_COMPLETIONS_PATH,
            json_payload=build_vision_payload(request),
            api_key=request.api_key,
            guard_key=self._guard_key(request),
            repair_service_id=request.service_id,
            repair_subentry_id=request.config_subentry_id,
        )
        return await self._async_chat_result(payload, request.service_id)

    async def async_transcribe_audio(
        self,
        *,
        audio: bytes,
        filename: str,
        model: str,
        language: str | None = None,
        prompt: str | None = None,
        api_key: str | None = None,
        service_id: str | None = None,
        config_subentry_id: str | None = None,
        protect_free_tier: bool = True,
    ) -> str:
        """Transcribe audio with Groq's OpenAI-compatible audio endpoint."""
        result = await self.async_transcribe_audio_result(
            audio=audio,
            filename=filename,
            model=model,
            language=language,
            prompt=prompt,
            api_key=api_key,
            service_id=service_id,
            config_subentry_id=config_subentry_id,
            protect_free_tier=protect_free_tier,
        )
        return str(result["text"])

    async def async_transcribe_audio_result(
        self,
        *,
        audio: bytes,
        filename: str,
        model: str,
        language: str | None = None,
        prompt: str | None = None,
        api_key: str | None = None,
        service_id: str | None = None,
        config_subentry_id: str | None = None,
        protect_free_tier: bool = True,
        response_format: str = "json",
        timestamp_granularities: list[str] | None = None,
        translate: bool = False,
    ) -> dict[str, Any]:
        """Return transcription metadata or translate speech into English."""
        if response_format not in {"json", "verbose_json"}:
            raise GroqResponseError("Unsupported transcription response format")
        if timestamp_granularities and (
            response_format != "verbose_json"
            or any(
                value not in {"word", "segment"} for value in timestamp_granularities
            )
        ):
            raise GroqResponseError(
                "Timestamps require verbose_json and word or segment granularity"
            )
        if translate and (
            model != "whisper-large-v3"
            or response_format != "json"
            or timestamp_granularities
        ):
            raise GroqResponseError(
                "Translation requires whisper-large-v3 and JSON output"
            )
        form = aiohttp.FormData()
        form.add_field("model", model)
        form.add_field("file", audio, filename=filename)
        form.add_field("response_format", response_format)
        if language and not translate:
            form.add_field("language", stt_language_hint(language))
        if prompt:
            form.add_field("prompt", prompt)
        for granularity in dict.fromkeys(timestamp_granularities or []):
            form.add_field("timestamp_granularities[]", granularity)
        payload = await self._request_json(
            "POST",
            "/audio/translations" if translate else AUDIO_TRANSCRIPTIONS_PATH,
            data=form,
            api_key=api_key,
            content_type=None,
            guard_key=transcription_guard_key(service_id, protect_free_tier),
            repair_service_id=service_id,
            repair_subentry_id=config_subentry_id,
            repair_model=model,
        )
        if not isinstance(payload.get("text"), str):
            raise GroqResponseError("Groq transcription response did not include text")
        return {
            key: payload[key]
            for key in ("text", "language", "duration", "segments", "words")
            if key in payload
        }

    async def async_synthesize_speech(self, request: SpeechRequest) -> bytes:
        """Coalesce identical synthesis while each caller retains cancellation."""
        cache_key = self._speech_cache_key(request)
        while True:
            if self._closed:
                raise GroqApiError("Groq config entry has been unloaded")
            if (cached := self._cached_speech(request, cache_key)) is not None:
                return cached
            flight = self._speech_inflight.get(request)
            if flight is not None:
                if flight.task.cancelling():
                    # A previous caller cancelled the last waiter. Keep owning
                    # its cleanup, but never attach a new caller to cancelled work.
                    await flight.async_wait_for_cleanup()
                    continue
                break
            if len(self._speech_inflight) >= MAX_SPEECH_INFLIGHT + MAX_SPEECH_QUEUED:
                raise GroqApiError("Groq speech synthesis queue is full")
            task = asyncio.create_task(self._async_run_speech(request, cache_key))
            flight = RequestFlight(task)
            self._speech_inflight[request] = flight
            task.add_done_callback(lambda task: self._speech_finished(request, task))
            break
        return await flight.async_wait()

    async def _async_run_speech(
        self, request: SpeechRequest, cache_key: SpeechCacheKey
    ) -> bytes:
        """Wait for a worker slot once for all callers of this request."""
        async with self._speech_slots:
            if self._closed:
                raise GroqApiError("Groq config entry has been unloaded")
            if (cached := self._cached_speech(request, cache_key)) is not None:
                return cached
            self._speech_active.add(request)
            try:
                return await self._async_synthesize_speech(request)
            finally:
                self._speech_active.remove(request)

    async def _async_synthesize_speech(self, request: SpeechRequest) -> bytes:
        """Generate speech audio with Groq's OpenAI-compatible speech endpoint."""
        guard_key = self._tts_guard_key(request)

        def record_attempt() -> None:
            """Reserve local quota atomically before each transport attempt."""
            token_estimate = self._check_local_tts_free_tier_limit(request)
            self._record_local_tts_usage(request, token_estimate)

        payload: dict[str, Any] = {
            "model": request.model,
            "input": request.text,
            "voice": request.voice,
            "response_format": request.response_format,
        }
        if request.sample_rate is not None:
            payload["sample_rate"] = request.sample_rate
        if request.speed is not None:
            payload["speed"] = request.speed
        api_start = time.monotonic()
        audio = await self._request_audio(
            "POST",
            AUDIO_SPEECH_PATH,
            json_payload=payload,
            api_key=request.api_key,
            guard_key=guard_key,
            repair_service_id=request.service_id,
            repair_subentry_id=request.config_subentry_id,
            before_attempt=record_attempt,
        )
        api_duration = (time.monotonic() - api_start) * 1000
        _LOGGER.debug(
            "Groq TTS API request completed in %.2f ms",
            api_duration,
        )
        if request.cache_max > 0:
            self._store_speech(request, self._speech_cache_key(request), audio)
        return audio

    @staticmethod
    def _speech_cache_key(request: SpeechRequest) -> SpeechCacheKey:
        """Identify the rendered speech within one namespace."""
        return (
            request.model,
            request.voice,
            request.response_format,
            request.sample_rate,
            request.speed,
            request.text,
        )

    def _speech_namespace(self, request: SpeechRequest) -> str:
        """Keep service and explicit credential overrides in separate caches."""
        namespace = request.service_id or f"{request.model}:{request.voice}"
        if request.api_key:
            # Cache identity is private to this client, not a password verifier
            # or a reusable fingerprint of the bearer credential. Hex encoding
            # prevents HMAC key padding from aliasing keys with trailing NULs.
            credential_key = request.api_key.encode().hex().encode("ascii")
            namespace += (
                ":"
                + hmac.digest(
                    credential_key, self._speech_namespace_context, "sha256"
                ).hex()
            )
        return namespace

    def _evict_speech(self, namespace: str, key: SpeechCacheKey) -> None:
        """Remove one audio item from namespace and account-wide accounting."""
        if (cache := self._speech_caches.get(namespace)) is not None:
            cache.pop(key, None)
            if not cache:
                self._speech_caches.pop(namespace)
        self._speech_cache_bytes -= self._speech_cache_order.pop((namespace, key), 0)

    def _store_speech(
        self, request: SpeechRequest, key: SpeechCacheKey, audio: bytes
    ) -> None:
        """Apply both per-service item and account-wide retained byte limits."""
        namespace = self._speech_namespace(request)
        self._evict_speech(namespace, key)
        size = (
            len(audio)
            + len(namespace.encode())
            + sum(len(str(part).encode()) for part in key if part is not None)
        )
        if size > MAX_SPEECH_CACHE_BYTES:
            return
        cache = self._speech_caches.setdefault(namespace, OrderedDict())
        cache[key] = audio
        self._speech_cache_order[(namespace, key)] = size
        self._speech_cache_bytes += size
        while len(cache) > request.cache_max:
            self._evict_speech(namespace, next(iter(cache)))
        while self._speech_cache_bytes > MAX_SPEECH_CACHE_BYTES:
            self._evict_speech(*next(iter(self._speech_cache_order)))

    async def _async_chat_result(
        self,
        payload: dict[str, Any],
        service_id: str | None,
        *,
        parsed_arguments: Mapping[str, dict[str, Any]] | None = None,
    ) -> ChatCompletionResult:
        """Normalize large tool traces and citations off-loop before recording usage."""
        message = _extract_chat_message(payload) or {}
        sources = citation_metadata(payload, message)
        normalize = partial(
            self._chat_result,
            payload,
            sources=sources,
            parsed_arguments=parsed_arguments,
        )
        if large_citation_metadata(sources) or (
            parsed_arguments is None and large_tool_arguments(message.get("tool_calls"))
        ):
            result = await self._hass.async_add_executor_job(normalize)
        else:
            result = normalize()
        self.usage.record(service_id, result.usage)
        return result

    @staticmethod
    def _chat_result(
        payload: dict[str, Any],
        *,
        sources: dict[str, Any],
        parsed_arguments: Mapping[str, dict[str, Any]] | None = None,
    ) -> ChatCompletionResult:
        """Normalize a chat completion response."""
        usage = payload.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        tool_calls = extract_tool_calls(payload, parsed_arguments=parsed_arguments)
        return ChatCompletionResult(
            text=extract_chat_text(payload),
            model=payload.get("model"),
            usage=usage,
            raw=payload,
            reasoning=extract_chat_reasoning(payload),
            citations=extract_citations(sources),
            tool_calls=tool_calls,
            executed_tools=extract_executed_tools(payload),
            usage_breakdown=(
                payload.get("usage_breakdown")
                if isinstance(payload.get("usage_breakdown"), dict)
                else None
            ),
        )

    async def _request_json(
        self,
        method: str,
        path: str,
        *,
        json_payload: dict[str, Any] | None = None,
        data: Any = None,
        api_key: str | None = None,
        content_type: str | None = "application/json",
        guard_key: str | None = None,
        repair_service_id: str | None = None,
        repair_subentry_id: str | None = None,
        repair_model: str | None = None,
        stop_admission: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        """Perform a JSON request and return a JSON object."""
        self.ensure_open()
        session = self._session or async_get_clientsession(self._hass)
        headers = self._headers(
            api_key,
            content_type=content_type,
            compound_model_version=_compound_model_version_for_payload(json_payload),
        )
        self._rate_limiter.raise_if_blocked(guard_key)
        request_kwargs: dict[str, Any] = {
            "headers": headers,
            "timeout": self._request_timeout,
            "allow_redirects": False,
        }
        if json_payload is not None and data is None:
            request_kwargs.update(
                await self._async_json_request_body(session, json_payload, guard_key)
            )
        if data is not None:
            request_kwargs["data"] = data
        repair_payload = json_payload
        if repair_payload is None and repair_model is not None:
            repair_payload = {"model": repair_model}

        try:
            async with session.request(
                method,
                self._url(path),
                **request_kwargs,
            ) as response:
                if not self._closed:
                    self._rate_limiter.update_from_headers(guard_key, response.headers)
                try:
                    if response.status == 401:
                        raise self._authentication_failed()
                    if response.status == 429 and stop_admission is not None:
                        # Stop admission before reading the throttled response body.
                        stop_admission()
                    body = await _read_limited_response(
                        response, MAX_JSON_RESPONSE_BYTES, "API"
                    )
                    await self._async_raise_http_error(
                        response.status,
                        response.headers,
                        body,
                        repair_payload,
                        repair_service_id,
                        repair_subentry_id,
                    )
                except ConfigEntryAuthFailed:
                    # Stop sibling workers before response cleanup can yield.
                    if stop_admission is not None:
                        stop_admission()
                    raise
                payload = await async_decode_json_body(
                    self._hass, self._decode_json, body
                )
                if not isinstance(payload, dict):
                    self._mark_unavailable("Groq API returned non-object JSON")
                    raise GroqResponseError("Groq API returned non-object JSON")
                self._mark_available()
                self._clear_model_access_issue(
                    repair_payload, repair_service_id, repair_subentry_id
                )
                return payload
        except CancelledError:
            raise
        except (GroqApiError, ConfigEntryAuthFailed):
            raise
        except (aiohttp.ClientError, TimeoutError) as err:
            self._mark_unavailable("Network error calling Groq API")
            raise GroqApiError("Network error calling Groq API") from err

    async def _request_stream(
        self,
        method: str,
        path: str,
        *,
        json_payload: dict[str, Any],
        api_key: str | None = None,
        guard_key: str | None = None,
        repair_service_id: str | None = None,
        repair_subentry_id: str | None = None,
    ) -> AsyncGenerator[dict[str, Any]]:
        """Perform an SSE request and yield decoded JSON events."""
        self.ensure_open()
        session = self._session or async_get_clientsession(self._hass)
        self._rate_limiter.raise_if_blocked(guard_key)
        try:
            request_body = await self._async_json_request_body(
                session, json_payload, guard_key
            )
            async with session.request(
                method,
                self._url(path),
                headers=self._headers(
                    api_key,
                    compound_model_version=_compound_model_version_for_payload(
                        json_payload
                    ),
                ),
                timeout=self._stream_timeout,
                allow_redirects=False,
                **request_body,
            ) as response:
                if not self._closed:
                    self._rate_limiter.update_from_headers(guard_key, response.headers)
                if response.status == 401:
                    raise self._authentication_failed()
                if response.status < 200 or response.status >= 300:
                    body = await _read_limited_response(
                        response, MAX_JSON_RESPONSE_BYTES, "API"
                    )
                    await self._async_raise_http_error(
                        response.status,
                        response.headers,
                        body,
                        json_payload,
                        repair_service_id,
                        repair_subentry_id,
                    )

                self._mark_available()
                completed = False
                buffered_bytes = 0
                buffered_lines = 0
                async with aclosing(
                    _iter_limited_response_lines(
                        response, MAX_STREAM_RESPONSE_BYTES, "stream"
                    )
                ) as lines:
                    async for raw_line in lines:
                        buffered_bytes += len(raw_line)
                        buffered_lines += 1
                        # Both the HTTP reader and consumer can run synchronously
                        # while data is buffered. Bound work between checkpoints.
                        if (
                            buffered_bytes >= RESPONSE_READ_CHUNK_BYTES
                            or buffered_lines >= STREAM_LINES_PER_YIELD
                        ):
                            await asyncio.sleep(0)
                            buffered_bytes = buffered_lines = 0
                        try:
                            line = raw_line.decode("utf-8").strip()
                        except UnicodeDecodeError as err:
                            raise GroqResponseError(
                                "Groq stream returned invalid UTF-8"
                            ) from err
                        if not line or not line.startswith("data:"):
                            continue
                        data = line.removeprefix("data:").strip()
                        if data == "[DONE]":
                            completed = True
                            break
                        # Each data line is a standalone JSON event; do not buffer
                        # across lines because SSE framing has already done that.
                        try:
                            event = await async_decode_json_body(
                                self._hass, json.loads, data
                            )
                        except json.JSONDecodeError as err:
                            raise GroqResponseError(
                                "Groq stream returned invalid JSON"
                            ) from err
                        if isinstance(event, dict):
                            if "error" in event:
                                raise self._api_error(200, event)
                            choices = event.get("choices")
                            if isinstance(choices, list) and any(
                                isinstance(choice, dict)
                                and choice.get("finish_reason") is not None
                                for choice in choices
                            ):
                                completed = True
                            yield event
                if not completed:
                    raise GroqResponseError("Groq stream ended before completion")
                self._clear_model_access_issue(
                    json_payload, repair_service_id, repair_subentry_id
                )
        except CancelledError:
            raise
        except (GroqApiError, ConfigEntryAuthFailed):
            raise
        except (aiohttp.ClientError, TimeoutError) as err:
            self._mark_unavailable("Network error calling Groq API")
            raise GroqApiError("Network error calling Groq API") from err

    async def _request_audio(
        self,
        method: str,
        path: str,
        *,
        json_payload: dict[str, Any],
        api_key: str | None = None,
        guard_key: str | None = None,
        repair_service_id: str | None = None,
        repair_subentry_id: str | None = None,
        before_attempt: Callable[[], None] | None = None,
    ) -> bytes:
        """Perform an audio request and return audio bytes."""
        session = self._session or async_get_clientsession(self._hass)
        attempt = 0
        while True:
            self.ensure_open()
            response_started = False
            self._rate_limiter.raise_if_blocked(guard_key)
            if before_attempt is not None:
                before_attempt()
            try:
                async with session.request(
                    method,
                    self._url(path),
                    json=json_payload,
                    headers=self._headers(api_key),
                    timeout=TTS_REQUEST_TIMEOUT,
                    allow_redirects=False,
                ) as response:
                    response_started = True
                    content_type = response.headers.get("content-type", "").lower()
                    self._rate_limiter.update_from_headers(guard_key, response.headers)
                    if response.status == 401:
                        raise self._authentication_failed()
                    body = await _read_limited_response(
                        response, MAX_AUDIO_RESPONSE_BYTES, "audio"
                    )
                    await self._async_raise_http_error(
                        response.status,
                        response.headers,
                        body,
                        json_payload,
                        repair_service_id,
                        repair_subentry_id,
                    )

                    if content_type.startswith("application/json"):
                        payload = await async_decode_json_body(
                            self._hass, self._try_decode_json, body
                        )
                        if isinstance(payload, dict) and "error" in payload:
                            raise self._api_error(response.status, payload)
                        raise GroqResponseError(
                            "Groq API returned JSON but no audio content"
                        )
                    if not (
                        content_type.startswith(("audio/", "application/octet-stream"))
                    ):
                        raise GroqResponseError(
                            f"Unexpected content-type from Groq API: {content_type}"
                        )
                    if not body:
                        raise GroqResponseError("Groq API returned empty speech audio")
                    self._mark_available()
                    self._clear_model_access_issue(
                        json_payload, repair_service_id, repair_subentry_id
                    )
                    return body
            except CancelledError:
                raise
            except (GroqApiError, ConfigEntryAuthFailed):
                raise
            except (aiohttp.ClientError, TimeoutError) as err:
                if not response_started and attempt < AUDIO_REQUEST_RETRIES:
                    attempt += 1
                    await asyncio.sleep(
                        AUDIO_RETRY_DELAY_SECONDS
                        + random.uniform(0, AUDIO_RETRY_JITTER_SECONDS)
                    )
                    _LOGGER.debug("Retrying audio HTTP call (attempt %d)", attempt + 1)
                    continue
                reason = (
                    "Timed out calling Groq API"
                    if isinstance(err, TimeoutError)
                    else "Network error calling Groq API"
                )
                self._mark_unavailable(reason)
                raise GroqApiError(reason) from err

    async def _async_json_request_body(
        self,
        session: aiohttp.ClientSession,
        payload: dict[str, Any],
        guard_key: str | None,
    ) -> dict[str, Any]:
        """Serialize large request bodies off the loop using the session's encoder."""
        if not estimated_json_size_exceeds(payload, JSON_EXECUTOR_THRESHOLD) or (
            not isinstance(session, aiohttp.ClientSession) and not image_count(payload)
        ):
            validate_structured_options(payload)
            return {"json": payload}

        # aiohttp gives the byte serializer precedence over the string serializer.
        encode_bytes: Callable[[Any], bytes] | None = getattr(
            session, "_json_serialize_bytes", None
        )

        def encode() -> bytes:
            validate_structured_options(payload)
            if encode_bytes is not None:
                return encode_bytes(payload)
            serialize: Callable[[Any], str] = getattr(
                session, "json_serialize", json.dumps
            )
            return serialize(payload).encode("utf-8")

        body = await self._hass.async_add_executor_job(copy_context().run, encode)
        self.ensure_request_allowed(guard_key)
        if len(body) > MAX_IMAGE_REQUEST_BYTES and image_count(payload):
            message = "Groq image requests must fit in 20 MB including base64, prompts, and history. Use smaller images or start a new conversation."
            raise translated_error(message, "image_request_too_large")
        return {"data": body}

    async def _async_raise_http_error(
        self,
        status: int,
        headers: Mapping[str, str],
        body: bytes,
        json_payload: dict[str, Any] | None,
        service_id: str | None,
        subentry_id: str | None,
    ) -> None:
        """Classify bounded error responses consistently across transports."""
        if 200 <= status < 300:
            return
        payload = (
            await async_decode_json_body(self._hass, self._try_decode_json, body) or {}
        )
        if status == 429:
            if not self._closed:
                self._rate_limiter.record_rejection(payload)
            GroqRateLimiter.raise_for_headers(
                headers, payload if isinstance(payload, dict) else None
            )
        if status == 403 and not _payload_mentions_model_access(payload):
            raise self._authentication_failed()
        self._handle_http_unavailable(status, payload)
        self._create_model_access_issue(
            status, payload, json_payload, service_id, subentry_id
        )
        raise self._api_error(status, payload)

    def _clear_model_access_issue(
        self,
        json_payload: dict[str, Any] | None,
        service_id: str | None,
        subentry_id: str | None,
    ) -> None:
        """Clear only the issue associated with a successful inference model."""
        model = json_payload.get("model") if json_payload else None
        if isinstance(model, str) and self.can_update_repairs:
            async_delete_model_access_issue(
                self._hass,
                model,
                service_id,
                entry_id=self._entry_id,
                subentry_id=subentry_id,
            )

    def _handle_http_unavailable(
        self,
        status: int,
        payload: dict[str, Any] | list[Any],
    ) -> None:
        """Track Groq API availability for transient service-side failures."""
        if status >= 500:
            self._mark_unavailable(f"Groq API returned HTTP {status}")
        elif isinstance(payload, dict) and status == 408:
            self._mark_unavailable("Groq API request timed out")

    def _mark_unavailable(self, reason: str) -> None:
        """Log the transition to unavailable once per outage."""
        if self._closed or (not self._available and self._unavailable_reason == reason):
            return
        self._available = False
        self._unavailable_reason = reason
        _LOGGER.warning("%s; the next request will check connectivity again", reason)

    def _mark_available(self) -> None:
        """Log recovery once after an outage."""
        if self._closed or self._available:
            return
        self._available = True
        self._unavailable_reason = None
        _LOGGER.info("Groq API is reachable again")

    def _create_model_access_issue(
        self,
        status: int,
        payload: dict[str, Any] | list[Any],
        json_payload: dict[str, Any] | None,
        service_id: str | None = None,
        subentry_id: str | None = None,
    ) -> None:
        """Create a repair for model errors that require user action."""
        if status not in (400, 403, 404) or not self.can_update_repairs:
            return
        model = json_payload.get("model") if isinstance(json_payload, dict) else None
        if not isinstance(model, str) or not _payload_mentions_model_access(payload):
            return
        async_create_model_access_issue(
            self._hass,
            model,
            service_id,
            entry_id=self._entry_id,
            subentry_id=subentry_id,
            reason=_MODEL_ERROR_REASONS.get(
                safe_error_payload(payload).get("error", {}).get("code", ""),
                "permissions" if status == 403 else None,
            ),
        )

    def _headers(
        self,
        api_key: str | None = None,
        *,
        content_type: str | None = "application/json",
        compound_model_version: str | None = None,
    ) -> dict[str, str]:
        """Return request headers, optionally overriding the entry API key."""
        headers = {
            "User-Agent": "homeassistant-groq",
        }
        if content_type:
            headers["Content-Type"] = content_type
        if compound_model_version:
            headers[GROQ_MODEL_VERSION_HEADER] = compound_model_version
        effective_api_key = api_key or self._api_key
        if effective_api_key:
            headers["Authorization"] = f"Bearer {effective_api_key}"
        return headers

    def _url(self, path: str) -> str:
        """Return an absolute endpoint URL for a path."""
        return urljoin(f"{self._base_url.rstrip('/')}/", path.lstrip("/"))

    @staticmethod
    def _guard_key(request: TextGenerationRequest) -> str | None:
        """Return the per-service guard key for a request when protection is enabled."""
        return request.service_id if request.protect_free_tier else None

    def _cached_speech(
        self, request: SpeechRequest, key: SpeechCacheKey
    ) -> bytes | None:
        """Return cached audio and refresh its per-service and global LRU positions."""
        if request.cache_max <= 0:
            return None
        namespace = self._speech_namespace(request)
        cache = self._speech_caches.get(namespace)
        if cache is None or key not in cache:
            return None
        text_hash = sha256(request.text.encode("utf-8")).hexdigest()[:12]
        _LOGGER.debug(
            "Returning cached speech for model=%s voice=%s format=%s text_hash=%s",
            request.model,
            request.voice,
            request.response_format,
            text_hash,
        )
        cache.move_to_end(key)
        global_key = (namespace, key)
        if global_key in self._speech_cache_order:
            self._speech_cache_order.move_to_end(global_key)
        return cache[key]

    @staticmethod
    def _estimate_tts_token_usage(text: str) -> int:
        """Return a conservative local estimate for Groq TTS text usage."""
        return max(1, len(text))

    @staticmethod
    def _free_tier_limits(model: str) -> dict[str, int] | None:
        """Return known free-tier limits for a TTS model."""
        return GROQ_FREE_TIER_LIMITS.get(model)

    @staticmethod
    def _tts_guard_key(request: SpeechRequest) -> str | None:
        """Return the per-service guard key for TTS rate-limit protection."""
        if not request.protect_free_tier:
            return None
        return request.service_id or f"tts:{request.model}:{request.voice}"

    def _tts_usage_state(self, request: SpeechRequest) -> _TTSUsageState:
        """Return local TTS usage state for a protected service/model."""
        key = self._tts_guard_key(request) or f"tts:{request.model}:{request.voice}"
        return self._tts_usage.setdefault(key, _TTSUsageState())

    def _prune_local_tts_usage(self, state: _TTSUsageState, now: float) -> None:
        """Drop local TTS usage records outside active rolling windows."""
        oldest_daily = now - RATE_LIMIT_DAY_SECONDS
        while state.request_timestamps and state.request_timestamps[0] <= oldest_daily:
            state.request_timestamps.popleft()
        while state.token_timestamps and state.token_timestamps[0][0] <= oldest_daily:
            _timestamp, tokens = state.token_timestamps.popleft()
            state.daily_token_total = max(0, state.daily_token_total - tokens)

        oldest_minute = now - RATE_LIMIT_WINDOW_SECONDS
        while (
            state.minute_request_timestamps
            and state.minute_request_timestamps[0] <= oldest_minute
        ):
            state.minute_request_timestamps.popleft()
        while (
            state.minute_token_timestamps
            and state.minute_token_timestamps[0][0] <= oldest_minute
        ):
            _timestamp, tokens = state.minute_token_timestamps.popleft()
            state.minute_token_total = max(0, state.minute_token_total - tokens)

    def _check_local_tts_free_tier_limit(
        self,
        request: SpeechRequest,
        *,
        now: float | None = None,
    ) -> int:
        """Raise before sending a TTS request that exceeds known free-tier limits."""
        token_estimate = self._estimate_tts_token_usage(request.text)
        if not request.protect_free_tier:
            return token_estimate
        limits = self._free_tier_limits(request.model)
        if limits is None:
            return token_estimate

        now = now if now is not None else asyncio.get_running_loop().time()
        state = self._tts_usage_state(request)
        self._prune_local_tts_usage(state, now)
        minute_requests = len(state.minute_request_timestamps)
        daily_requests = len(state.request_timestamps)
        if minute_requests >= limits["requests_per_minute"]:
            raise GroqApiError(
                "Groq free tier guard blocked this TTS request before sending it: "
                f"local usage reached {limits['requests_per_minute']} requests per minute.",
                status=429,
                error_type="rate_limit_exceeded",
            )
        if daily_requests >= limits["requests_per_day"]:
            raise GroqApiError(
                "Groq free tier guard blocked this TTS request before sending it: "
                f"local usage reached {limits['requests_per_day']} requests per day.",
                status=429,
                error_type="rate_limit_exceeded",
            )
        if state.minute_token_total + token_estimate > limits["tokens_per_minute"]:
            raise GroqApiError(
                "Groq free tier guard blocked this TTS request before sending it: "
                f"estimated text usage would exceed {limits['tokens_per_minute']} tokens per minute.",
                status=429,
                error_type="rate_limit_exceeded",
            )
        if state.daily_token_total + token_estimate > limits["tokens_per_day"]:
            raise GroqApiError(
                "Groq free tier guard blocked this TTS request before sending it: "
                f"estimated text usage would exceed {limits['tokens_per_day']} tokens per day.",
                status=429,
                error_type="rate_limit_exceeded",
            )
        return token_estimate

    def check_tts_batch(
        self,
        requests: list[SpeechRequest],
        *,
        now: float | None = None,
    ) -> list[int]:
        """Raise before sending a TTS batch that exceeds known free-tier limits."""
        self.ensure_open()
        token_estimates = [
            self._estimate_tts_token_usage(request.text) for request in requests
        ]
        now = now if now is not None else asyncio.get_running_loop().time()
        simulated_caches: dict[
            str,
            OrderedDict[
                tuple[str, str, str, int | None, float | None, str],
                None,
            ],
        ] = {}
        simulated_usage: dict[str, list[int]] = {}

        for request, token_estimate in zip(requests, token_estimates, strict=True):
            if request.cache_max > 0:
                namespace = self._speech_namespace(request)
                cache = simulated_caches.get(namespace)
                if cache is None:
                    cache = OrderedDict.fromkeys(
                        self._speech_caches.get(namespace, OrderedDict())
                    )
                    simulated_caches[namespace] = cache
                cache_key = self._speech_cache_key(request)
                if cache_key in cache:
                    cache.move_to_end(cache_key)
                    continue
                cache[cache_key] = None
                while len(cache) > request.cache_max:
                    cache.popitem(last=False)

            if not request.protect_free_tier:
                continue
            limits = self._free_tier_limits(request.model)
            if limits is None:
                continue

            state = self._tts_usage_state(request)
            self._prune_local_tts_usage(state, now)
            usage_key = self._tts_guard_key(request) or (
                f"tts:{request.model}:{request.voice}"
            )
            usage = simulated_usage.get(usage_key)
            if usage is None:
                usage = [
                    len(state.minute_request_timestamps),
                    len(state.request_timestamps),
                    state.minute_token_total,
                    state.daily_token_total,
                ]
                simulated_usage[usage_key] = usage
            usage[0] += 1
            usage[1] += 1
            usage[2] += token_estimate
            usage[3] += token_estimate
            if usage[0] > limits["requests_per_minute"]:
                raise GroqApiError(
                    "Groq free tier guard blocked this TTS request before sending it: "
                    f"estimated batch usage would exceed {limits['requests_per_minute']} requests per minute.",
                    status=429,
                    error_type="rate_limit_exceeded",
                )
            if usage[1] > limits["requests_per_day"]:
                raise GroqApiError(
                    "Groq free tier guard blocked this TTS request before sending it: "
                    f"estimated batch usage would exceed {limits['requests_per_day']} requests per day.",
                    status=429,
                    error_type="rate_limit_exceeded",
                )
            if usage[2] > limits["tokens_per_minute"]:
                raise GroqApiError(
                    "Groq free tier guard blocked this TTS request before sending it: "
                    f"estimated batch text usage would exceed {limits['tokens_per_minute']} tokens per minute.",
                    status=429,
                    error_type="rate_limit_exceeded",
                )
            if usage[3] > limits["tokens_per_day"]:
                raise GroqApiError(
                    "Groq free tier guard blocked this TTS request before sending it: "
                    f"estimated batch text usage would exceed {limits['tokens_per_day']} tokens per day.",
                    status=429,
                    error_type="rate_limit_exceeded",
                )
        return token_estimates

    def _record_local_tts_usage(
        self,
        request: SpeechRequest,
        token_estimate: int,
        *,
        now: float | None = None,
    ) -> None:
        """Record an uncached TTS API attempt for local free-tier accounting."""
        if (
            not request.protect_free_tier
            or self._free_tier_limits(request.model) is None
        ):
            return
        now = now if now is not None else asyncio.get_running_loop().time()
        state = self._tts_usage_state(request)
        state.request_timestamps.append(now)
        state.token_timestamps.append((now, token_estimate))
        state.minute_request_timestamps.append(now)
        state.minute_token_timestamps.append((now, token_estimate))
        state.daily_token_total += token_estimate
        state.minute_token_total += token_estimate
        self._prune_local_tts_usage(state, now)

    @staticmethod
    def _decode_json(body: bytes) -> dict[str, Any] | list[Any]:
        """Decode a JSON response body."""
        try:
            decoded = decode_finite_json(body)
        except (ValueError, RecursionError) as err:
            raise GroqResponseError("Groq API returned invalid JSON") from err
        if not isinstance(decoded, (dict, list)):
            raise GroqResponseError("Groq API returned unexpected JSON data")
        return decoded

    @staticmethod
    def _try_decode_json(body: bytes) -> dict[str, Any] | list[Any] | None:
        """Decode JSON when available without hiding HTTP error classification."""
        try:
            decoded = json.loads(body)
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        return decoded if isinstance(decoded, (dict, list)) else None

    @staticmethod
    def _api_error(status: int, payload: dict[str, Any] | list[Any]) -> GroqApiError:
        """Build a sanitized API error from a Groq error response."""
        safe_payload = safe_error_payload(payload)
        metadata = safe_payload.get("error", {})
        return GroqApiError(
            f"Groq API error (HTTP {status})",
            status=status,
            error_type=metadata.get("type"),
            payload=safe_payload,
        )


_MODEL_ERROR_REASONS: dict[str, str] = {
    "model_permission_blocked_org": "permissions",
    "model_permission_blocked_project": "permissions",
    "model_terms_required": "terms",
    "model_decommissioned": "retired",
    "model_not_found": "missing",
}


def _payload_mentions_model_access(payload: dict[str, Any] | list[Any]) -> bool:
    """Return whether an API error looks like an unavailable model problem."""
    if not isinstance(payload, dict):
        return False
    error = payload.get("error")
    if isinstance(error, dict):
        if isinstance(code := error.get("code"), str) and code in _MODEL_ERROR_REASONS:
            return True
        message = str(error.get("message", ""))
        error_type = str(error.get("type", ""))
    else:
        message = str(error or payload)
        error_type = ""
    text = f"{message} {error_type}".lower()
    return "model" in text and any(
        phrase in text
        for phrase in (
            "blocked",
            "not found",
            "does not exist",
            "not available",
            "not accessible",
            "not enabled",
            "access",
        )
    )
