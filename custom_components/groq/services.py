"""Response services for optional Groq features."""

from __future__ import annotations

import json
import mimetypes
from base64 import b64decode, b64encode
from binascii import Error as BinasciiError
from collections import Counter
from collections.abc import Awaitable, Callable, Coroutine, Iterable
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from operator import itemgetter
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlparse

import probatio
from homeassistant.auth.permissions.const import POLICY_READ
from homeassistant.config_entries import ConfigEntryState
from homeassistant.core import (
    HomeAssistant,
    ServiceCall,
    SupportsResponse,
)
from homeassistant.exceptions import ServiceValidationError, Unauthorized
from homeassistant.helpers import config_validation as cv
from homeassistant.helpers import service as service_helper
from homeassistant.helpers.selector import MediaSelector
from homeassistant.util.yaml.loader import load_yaml

from .api import (
    StructuredGenerationRequest,
    TextGenerationRequest,
    VisionRequest,
    transcription_guard_key,
)
from .attachments import read_bounded_file
from .compound_tools import compound_builtin_tools_request_value
from .const import (
    CONF_COMPOUND_BUILTIN_TOOLS,
    CONF_LANGUAGE,
    CONF_MODEL,
    CONF_NAME,
    CONF_PROTECT_FREE_TIER,
    CONF_REQUEST_BODY_OPTIONS,
    RESETTABLE_TEXT_OPTIONS,
    CONF_SCHEMA,
    CONF_SCHEMA_NAME,
    CONF_STRUCTURED_OUTPUTS,
    DEFAULT_PROTECT_FREE_TIER,
    DEFAULT_STT_LANGUAGE,
    DEFAULT_STT_MODEL,
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_TEXT_MODEL,
    DOMAIN,
    FEATURE_IMAGE_RECOGNITION,
    FEATURE_SPEECH_TO_TEXT,
    FEATURE_TEXT_GENERATION,
    MAX_AUDIO_UPLOAD_BYTES,
    STT_LANGUAGE_OPTIONS,
    UNIQUE_ID,
    CONF_SUBENTRY_ID,
)
from .errors import translated_service_error
from .feature_registry import GroqFeature
from .json_utils import JSON_EXECUTOR_THRESHOLD, estimated_json_size_exceeds
from .long_recording import MAX_RECORDING_BYTES, async_transcribe_recording
from .model_registry import DEFAULT_VISION_MODEL, GroqCapability, GroqModelRegistry
from .prompt_cache import GroqPromptCache
from .repairs import (
    async_create_model_configuration_issue,
    async_delete_model_configuration_issue,
    async_reconcile_entry_issues,
)
from .runtime import GroqRuntimeData, async_get_runtime
from .subentries import LEGACY_SERVICE_ID, service_data_for_type
from .text_generation import (
    GenerationOptions,
    completion_token_requests,
    validate_generation_options,
    generation_options,
    body_keys_for_option,
    service_sampling_options,
    service_request_body_options,
    resolve_request_body,
    request_body_compound_builtin_tools,
    async_request_context_window_error,
    structured_generation_request,
    service_prompt_caching,
)
from .types import GroqConfigEntry

ATTR_CONFIG_ENTRY_ID = "config_entry_id"
ATTR_SERVICE_ID = "service_id"
ATTR_PROMPT = "prompt"
ATTR_MODEL = "model"
ATTR_SYSTEM_PROMPT = "system_prompt"
ATTR_TEMPERATURE = "temperature"
ATTR_MAX_TOKENS = "max_tokens"
ATTR_TOP_P = "top_p"
ATTR_STOP = "stop"
ATTR_SEED = "seed"
ATTR_SERVICE_TIER = "service_tier"
ATTR_REASONING_EFFORT = "reasoning_effort"
ATTR_REASONING_FORMAT = "reasoning_format"
ATTR_INCLUDE_REASONING = "include_reasoning"
ATTR_REQUEST_BODY_OPTIONS = "request_body_options"
ATTR_SCHEMA = "schema"
ATTR_SCHEMA_NAME = "schema_name"
ATTR_STRICT = "strict"
ATTR_CAMERA_ENTITY_ID = "camera_entity_id"
ATTR_IMAGE_URL = "image_url"
ATTR_IMAGE_FILE = "image_file"
ATTR_IMAGE_PATH = "image_path"
ATTR_AUDIO_FILE = "audio_file"
ATTR_AUDIO_PATH = "audio_path"
ATTR_LANGUAGE = "language"
ATTR_REFRESH = "refresh"

SERVICE_GENERATE_TEXT = "generate_text"
SERVICE_GENERATE_STRUCTURED = "generate_structured"
SERVICE_ANALYZE_IMAGE = "analyze_image"
SERVICE_EXTRACT_TEXT_FROM_IMAGE = "extract_text_from_image"
SERVICE_TRANSCRIBE_AUDIO = "transcribe_audio"
SERVICE_TRANSLATE_AUDIO = "translate_audio"
SERVICE_CLEAR_CACHE = "clear_cache"
SERVICE_LIST_MODELS = "list_models"
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_AUDIO_BYTES = MAX_AUDIO_UPLOAD_BYTES

_REGISTERED = "services_registered"
_SERVICE_DESCRIPTIONS = "service_descriptions"
_SERVICES_YAML = Path(__file__).with_name("services.yaml")


class _LazyCameraModule:
    """Import Home Assistant camera helpers only when a camera image is used."""

    def __getattr__(self, name: str) -> Any:
        from homeassistant.components import camera as camera_module

        return getattr(camera_module, name)


camera = _LazyCameraModule()


async def async_resolve_media(*args: Any, **kwargs: Any) -> Any:
    """Resolve media-source ids without importing media_source during setup."""
    from homeassistant.components.media_source import async_resolve_media as resolve

    return await resolve(*args, **kwargs)


def is_media_source_id(value: str) -> bool:
    """Return whether a value is a media-source id."""
    from homeassistant.components.media_source import is_media_source_id as check

    return bool(check(value))


_ENTRY_SELECTOR = probatio.Optional(ATTR_CONFIG_ENTRY_ID)
_REQUIRED_ENTRY_SELECTOR = probatio.Required(ATTR_CONFIG_ENTRY_ID)
_SERVICE_SELECTOR = probatio.Required(ATTR_SERVICE_ID)
_MODEL_SELECTOR = probatio.Optional(ATTR_MODEL)
# Keep raw paths and media IDs for YAML. Only the ID from a picker selection
# enters the normal permission checks and media resolution path.
_MEDIA_FILE = probatio.Any(
    cv.string,
    probatio.All(MediaSelector.DATA_SCHEMA, itemgetter("media_content_id")),
)
_TEXT_OPTIONS = {
    _ENTRY_SELECTOR: cv.string,
    _SERVICE_SELECTOR: cv.string,
    _MODEL_SELECTOR: cv.string,
    probatio.Required(ATTR_PROMPT): cv.string,
    probatio.Optional(ATTR_SYSTEM_PROMPT): cv.string,
    probatio.Optional(ATTR_TEMPERATURE): probatio.All(
        probatio.Coerce(float), probatio.Range(min=0, max=2)
    ),
    probatio.Optional(ATTR_MAX_TOKENS): probatio.All(
        probatio.Coerce(int), probatio.Range(min=1)
    ),
    probatio.Optional(ATTR_TOP_P): probatio.All(
        probatio.Coerce(float), probatio.Range(min=0, max=1)
    ),
    probatio.Optional(ATTR_STOP): probatio.Any(cv.string, [cv.string]),
    probatio.Optional(ATTR_SEED): probatio.All(
        probatio.Coerce(int), probatio.Range(min=0)
    ),
    probatio.Optional(ATTR_SERVICE_TIER): cv.string,
    probatio.Optional(ATTR_REASONING_EFFORT): cv.string,
    probatio.Optional(ATTR_REASONING_FORMAT): cv.string,
    probatio.Optional(ATTR_INCLUDE_REASONING): cv.boolean,
    probatio.Optional(ATTR_REQUEST_BODY_OPTIONS): dict,
    probatio.Optional("browser_search"): cv.boolean,
}

GENERATE_TEXT_SCHEMA = probatio.Schema(
    {
        **_TEXT_OPTIONS,
        probatio.Optional(ATTR_SCHEMA): dict,
        probatio.Optional(ATTR_SCHEMA_NAME): cv.string,
        probatio.Optional(ATTR_STRICT): cv.boolean,
    }
)
GENERATE_STRUCTURED_SCHEMA = GENERATE_TEXT_SCHEMA
VISION_SCHEMA = probatio.Schema(
    {
        **cv.TARGET_SERVICE_FIELDS,
        _ENTRY_SELECTOR: cv.string,
        _SERVICE_SELECTOR: cv.string,
        _MODEL_SELECTOR: cv.string,
        probatio.Required(ATTR_PROMPT): cv.string,
        probatio.Optional(ATTR_SYSTEM_PROMPT): cv.string,
        probatio.Optional(ATTR_SCHEMA): probatio.All(dict, probatio.Length(min=1)),
        probatio.Optional(ATTR_SCHEMA_NAME): cv.string,
        probatio.Optional(ATTR_STRICT): cv.boolean,
        probatio.Optional(ATTR_CAMERA_ENTITY_ID): cv.entity_id,
        probatio.Optional(ATTR_IMAGE_FILE): _MEDIA_FILE,
        probatio.Optional(ATTR_IMAGE_PATH): cv.string,
        probatio.Optional(ATTR_IMAGE_URL): cv.string,
    }
)
OCR_SCHEMA = probatio.Schema(
    {
        **cv.TARGET_SERVICE_FIELDS,
        _ENTRY_SELECTOR: cv.string,
        _SERVICE_SELECTOR: cv.string,
        _MODEL_SELECTOR: cv.string,
        probatio.Optional(
            ATTR_PROMPT,
            default="Extract all visible text from this image. Return only the text.",
        ): cv.string,
        probatio.Optional(ATTR_SYSTEM_PROMPT): cv.string,
        probatio.Optional(ATTR_CAMERA_ENTITY_ID): cv.entity_id,
        probatio.Optional(ATTR_IMAGE_FILE): _MEDIA_FILE,
        probatio.Optional(ATTR_IMAGE_PATH): cv.string,
        probatio.Optional(ATTR_IMAGE_URL): cv.string,
    }
)
_AUDIO_SCHEMA = probatio.Schema(
    {
        _ENTRY_SELECTOR: cv.string,
        _SERVICE_SELECTOR: cv.string,
        _MODEL_SELECTOR: cv.string,
        probatio.Optional(ATTR_AUDIO_FILE): _MEDIA_FILE,
        probatio.Optional(ATTR_AUDIO_PATH): cv.string,
        probatio.Optional(ATTR_LANGUAGE): cv.string,
        probatio.Optional(ATTR_PROMPT): cv.string,
    }
)
TRANSCRIBE_AUDIO_SCHEMA = _AUDIO_SCHEMA.extend(
    {
        probatio.Optional("long_recording"): cv.boolean,
        probatio.Optional("response_format"): probatio.In({"json", "verbose_json"}),
        probatio.Optional("timestamp_granularities"): [
            probatio.In({"word", "segment"})
        ],
    }
)
TRANSLATE_AUDIO_SCHEMA = probatio.Schema(
    {key: value for key, value in _AUDIO_SCHEMA.schema.items() if key != ATTR_LANGUAGE}
)
CLEAR_CACHE_SCHEMA = probatio.Schema({_REQUIRED_ENTRY_SELECTOR: cv.string})
LIST_MODELS_SCHEMA = probatio.Schema(
    {
        _REQUIRED_ENTRY_SELECTOR: cv.string,
        probatio.Optional(ATTR_REFRESH, default=False): cv.boolean,
    }
)

_SERVICE_FIELD_TYPES = {
    SERVICE_GENERATE_TEXT: FEATURE_TEXT_GENERATION,
    SERVICE_GENERATE_STRUCTURED: FEATURE_TEXT_GENERATION,
    SERVICE_ANALYZE_IMAGE: FEATURE_IMAGE_RECOGNITION,
    SERVICE_EXTRACT_TEXT_FROM_IMAGE: FEATURE_IMAGE_RECOGNITION,
    SERVICE_TRANSCRIBE_AUDIO: FEATURE_SPEECH_TO_TEXT,
    SERVICE_TRANSLATE_AUDIO: FEATURE_SPEECH_TO_TEXT,
}

GroqServiceResponse = dict[str, Any]
ServiceHandler = Callable[[ServiceCall], Coroutine[Any, Any, GroqServiceResponse]]


def _cache_key(namespace: str, data: dict[str, Any]) -> str:
    """Return a stable cache key without exposing raw prompt text."""
    if image_url := data.get("image_url"):
        # Avoid a second full data URL in both JSON text and encoded bytes.
        digest = sha256()
        for start in range(0, len(image_url), JSON_EXECUTOR_THRESHOLD):
            chunk = image_url[start : start + JSON_EXECUTOR_THRESHOLD]
            digest.update(chunk.encode("utf-8", errors="surrogatepass"))
        data = {**data, "image_url": digest.hexdigest()}
    encoded = json.dumps(data, sort_keys=True, default=str, separators=(",", ":"))
    return f"{namespace}:{sha256(encoded.encode('utf-8')).hexdigest()}"


async def _async_cache_key(
    hass: HomeAssistant, cache: GroqPromptCache, namespace: str, data: dict[str, Any]
) -> str:
    """Hash large cache keys within the account's executor budget."""
    if estimated_json_size_exceeds(
        data, JSON_EXECUTOR_THRESHOLD, use_encoded_upper_bound=True
    ):
        return await cache.async_run_job(hass, partial(_cache_key, namespace), data)
    return _cache_key(namespace, data)


def _domain_data(hass: HomeAssistant) -> dict[str, Any]:
    """Return integration domain data."""
    return cast(dict[str, Any], hass.data.setdefault(DOMAIN, {}))


def _service_error(
    translation_key: str,
    fallback_message: str,
    **placeholders: object,
) -> ServiceValidationError:
    """Return a translated service validation error."""
    return translated_service_error(
        fallback_message,
        translation_key,
        **placeholders,
    )


def _entry_state_matches(
    entry: GroqConfigEntry,
    *,
    include_setup: bool = False,
) -> bool:
    """Return whether an entry should be considered for runtime or UI use."""
    state = getattr(entry, "state", ConfigEntryState.LOADED)
    if state == ConfigEntryState.LOADED:
        return True
    # Runtime data is published only after discovery and registry reservations.
    # Another account may refresh the dropdown while this one is still loading.
    return (
        include_setup
        and state == ConfigEntryState.SETUP_IN_PROGRESS
        and getattr(entry, "runtime_data", None) is not None
    )


def _loaded_entries(
    hass: HomeAssistant,
    *,
    exclude_entry_id: str | None = None,
    include_setup: bool = False,
) -> list[GroqConfigEntry]:
    """Return Groq entries usable for service calls or UI selectors."""
    return [
        entry
        for entry in hass.config_entries.async_entries(DOMAIN)
        if entry.entry_id != exclude_entry_id
        if _entry_state_matches(entry, include_setup=include_setup)
    ]


def _select_service(
    candidates: Iterable[tuple[GroqConfigEntry, dict[str, Any]]],
    requested: str,
) -> tuple[GroqConfigEntry, dict[str, Any]] | None:
    """Prefer stable IDs over display names across the entire requested scope."""
    id_matches = []
    alias_matches = []
    name_matches = []
    for entry, service in candidates:
        if service.get(UNIQUE_ID) == requested:
            id_matches.append((entry, service))
        elif service.get(LEGACY_SERVICE_ID) == requested:
            alias_matches.append((entry, service))
        elif service.get(CONF_NAME) == requested:
            name_matches.append((entry, service))
    matches = id_matches or alias_matches or name_matches
    if len(matches) > 1:
        raise _service_error(
            "multiple_services_match",
            f"Multiple Groq services match service_id: {requested}",
            service_id=requested,
        )
    return matches[0] if matches else None


def _entry_from_service_id(
    hass: HomeAssistant,
    service_type: str,
    requested: str,
) -> GroqConfigEntry | None:
    """Return the loaded config entry that owns a selected Groq service."""
    match = _select_service(
        (
            (entry, service)
            for entry in _loaded_entries(hass)
            for service in _service_subentries(
                entry, getattr(entry, "runtime_data", None), service_type
            )
        ),
        requested,
    )
    return match[0] if match else None


def _entry_from_call(
    hass: HomeAssistant,
    call: ServiceCall,
    service_type: str | None = None,
) -> GroqConfigEntry:
    """Resolve a Groq config entry from a service call."""
    entry_id = call.data.get(ATTR_CONFIG_ENTRY_ID)
    if entry_id:
        entry = hass.config_entries.async_get_entry(entry_id)
        if entry is None or getattr(entry, "domain", DOMAIN) not in (DOMAIN, None):
            raise _service_error(
                "config_entry_not_found",
                f"Groq config entry not found: {entry_id}",
                entry_id=entry_id,
            )
        if not _entry_state_matches(entry):
            raise _service_error(
                "no_loaded_config_entry", "No loaded Groq config entry found"
            )
        return entry

    entries = _loaded_entries(hass)
    if not entries:
        raise _service_error(
            "no_loaded_config_entry",
            "No loaded Groq config entry found",
        )
    if (
        service_type
        and (requested := call.data.get(ATTR_SERVICE_ID))
        and (entry := _entry_from_service_id(hass, service_type, requested))
    ):
        return entry
    if len(entries) > 1:
        raise _service_error(
            "multiple_config_entries",
            "Multiple Groq config entries are loaded; provide config_entry_id or service_id",
        )
    return entries[0]


async def _runtime_from_call(
    hass: HomeAssistant,
    call: ServiceCall,
    service_type: str | None = None,
) -> tuple[GroqConfigEntry, GroqRuntimeData]:
    """Return entry and runtime for a service call."""
    entry = _entry_from_call(hass, call, service_type)
    return entry, await async_get_runtime(hass, entry)


def _service_subentries(
    entry: GroqConfigEntry,
    runtime: GroqRuntimeData | None,
    service_type: str,
) -> list[dict[str, Any]]:
    """Return service subentry data for a service type."""
    if runtime is not None:
        return [dict(data) for data in runtime.services_by_type.get(service_type, ())]

    return service_data_for_type(entry, service_type)


def _service_from_call(
    entry: GroqConfigEntry,
    runtime: GroqRuntimeData,
    call: ServiceCall,
    service_type: str,
) -> dict[str, Any]:
    """Resolve a service subentry within the account selected for this action."""
    services = _service_subentries(entry, runtime, service_type)
    requested = call.data.get(ATTR_SERVICE_ID)
    if requested:
        if match := _select_service(
            ((entry, service) for service in services), requested
        ):
            return match[1]
        raise _service_error(
            "service_not_found",
            f"Groq {service_type} service not found: {requested}",
            service_type=service_type,
            service_id=requested,
        )
    raise _service_error(
        "service_id_required",
        f"Select a Groq {service_type} service with service_id",
        service_type=service_type,
    )


def _ensure_config_entry_id(call: ServiceCall) -> None:
    """Raise if an account-level service action has no explicit account."""
    if call.data.get(ATTR_CONFIG_ENTRY_ID):
        return
    raise _service_error(
        "config_entry_required",
        "Select a Groq account with config_entry_id",
    )


def _service_value(
    call: ServiceCall,
    service_data: dict[str, Any],
    key: str,
    default: Any = None,
) -> Any:
    """Return a service call value, falling back to selected subentry defaults."""
    if key in call.data:
        return call.data[key]
    return service_data.get(key, default)


def _service_protect_free_tier(service_data: dict[str, Any]) -> bool:
    """Return whether local free-tier protection is enabled for this service."""
    return bool(service_data.get(CONF_PROTECT_FREE_TIER, DEFAULT_PROTECT_FREE_TIER))


def _ensure_feature(runtime: GroqRuntimeData, feature: GroqFeature) -> None:
    """Raise if a feature is disabled."""
    runtime.feature_registry.ensure_enabled(feature)


def _ensure_model(
    runtime: GroqRuntimeData,
    model: str,
    feature: GroqFeature,
    *,
    hass: HomeAssistant | None = None,
    entry: GroqConfigEntry | None = None,
    service_data: dict[str, Any] | None = None,
) -> None:
    """Raise if a model is not known to support a feature."""
    if not runtime.model_registry.supports(model, feature):
        if (
            hass is not None
            and entry is not None
            and service_data is not None
            and service_data.get(ATTR_MODEL) == model
            and runtime.client.can_update_repairs
            # Retirement already has a service-specific access repair.
            and not runtime.model_registry.is_retired(model)
        ):
            async_create_model_configuration_issue(
                hass,
                entry,
                service_data,
                model,
                feature.value,
            )
        raise _service_error(
            "unsupported_model",
            f"Groq model {model} is not known to support {feature.value}",
            model=model,
            feature=feature.value,
        )

    if (
        hass is not None
        and entry is not None
        and service_data is not None
        and service_data.get(ATTR_MODEL) == model
        and runtime.client.can_update_repairs
    ):
        async_delete_model_configuration_issue(
            hass, entry, service_data, model, feature.value
        )


def _reasoning_requested(
    data: dict[str, Any],
    service_data: dict[str, Any] | None = None,
) -> bool:
    """Use the outgoing request's precedence for reasoning checks."""
    resolved = {**(service_data or {}), **data}
    return bool(
        resolved.get(ATTR_REASONING_EFFORT)
        or resolved.get(ATTR_REASONING_FORMAT)
        or resolved.get(ATTR_INCLUDE_REASONING)
    )


def _request_options(
    entry: GroqConfigEntry,
    data: dict[str, Any],
    service_data: dict[str, Any] | None = None,
    model_registry: GroqModelRegistry | None = None,
) -> GenerationOptions:
    """Resolve action, service and account options before normalizing defaults."""
    service_data = service_data or {}
    saved_body = service_data.get(CONF_REQUEST_BODY_OPTIONS)
    if CONF_REQUEST_BODY_OPTIONS not in service_data:
        # Inherit only resettable settings from a legacy account. Do not
        # forward unrelated account passthrough options to automations.
        inherited = service_request_body_options(entry, service_data) or {}
        saved_body = {
            field: inherited[field]
            for key in RESETTABLE_TEXT_OPTIONS
            for field in body_keys_for_option(key)
            if field in inherited
        }
    body = resolve_request_body(data, saved_body)
    sampling = service_sampling_options(entry, service_data, body, overrides=data)
    return generation_options(
        {**service_data, **sampling, **data},
        compound_tools=_compound_builtin_tools_option(
            data, service_data, model_registry
        ),
        extra_body=body,
    )


def _compound_builtin_tools_option(
    data: dict[str, Any],
    service_data: dict[str, Any],
    model_registry: GroqModelRegistry | None = None,
) -> list[str] | None:
    """Return Compound built-in tool allow-list for service actions."""
    model = str(data.get(ATTR_MODEL, service_data.get(CONF_MODEL, DEFAULT_TEXT_MODEL)))
    if CONF_COMPOUND_BUILTIN_TOOLS in service_data:
        return compound_builtin_tools_request_value(
            service_data[CONF_COMPOUND_BUILTIN_TOOLS]
        )
    is_compound = (
        model_registry.supports(model, GroqCapability.COMPOUND)
        if model_registry is not None
        else model.lower().startswith("groq/compound")
    )
    if not is_compound:
        return None
    raw_tools = request_body_compound_builtin_tools(
        data.get(ATTR_REQUEST_BODY_OPTIONS, service_data.get(CONF_REQUEST_BODY_OPTIONS))
    )
    if raw_tools is not None:
        return raw_tools
    return []


def _ensure_completion_token_limit(
    runtime: GroqRuntimeData,
    request: TextGenerationRequest,
) -> None:
    """Raise when a request exceeds the selected model's completion limit."""
    limit = runtime.model_registry.completion_token_limit(request.model)
    if limit is None:
        return
    if any(value > limit for value in completion_token_requests(request)):
        limit_text = f"{limit:,}"
        raise _service_error(
            "completion_token_limit",
            f"Groq model {request.model} supports at most "
            f"{limit_text} completion tokens",
            model=request.model,
            limit=limit_text,
        )


def _request_cache_fields(request: TextGenerationRequest) -> dict[str, Any]:
    """Return request values that influence a generated response."""
    return {
        "temperature": request.temperature,
        "max_tokens": request.max_tokens,
        "top_p": request.top_p,
        "stop": request.stop,
        "seed": request.seed,
        "service_tier": request.service_tier,
        "reasoning_effort": request.reasoning_effort,
        "reasoning_format": request.reasoning_format,
        "include_reasoning": request.include_reasoning,
        "compound_builtin_tools": request.compound_builtin_tools,
        "extra_body": request.extra_body,
        "browser_search": request.browser_search,
    }


def _prompt_cache_allowed(
    runtime: GroqRuntimeData,
    model: str,
    capability: GroqFeature = GroqFeature.PROMPT_CACHING,
) -> bool:
    """Return whether local response caching should apply for this model."""
    return runtime.feature_registry.is_enabled(
        GroqFeature.PROMPT_CACHING
    ) and runtime.model_registry.supports(model, capability)


async def _cached_response(
    hass: HomeAssistant,
    runtime: GroqRuntimeData,
    model: str,
    key: str | None,
    generate: Callable[[], Awaitable[GroqServiceResponse]],
    capability: GroqFeature = GroqFeature.PROMPT_CACHING,
) -> GroqServiceResponse:
    """Reuse a response only when the caller selected a cache key."""
    if key is None or not _prompt_cache_allowed(runtime, model, capability):
        return await generate()
    response, cached = await runtime.prompt_cache.async_get_or_create(
        hass,
        key,
        generate,
        can_store=lambda: _prompt_cache_allowed(runtime, model, capability),
    )
    if cached:
        response["cached"] = True
    return response


def _image_data_url(content: bytes, content_type: str | None) -> str:
    """Return an image data URL from binary content."""
    media_type = content_type or "image/jpeg"
    return f"data:{media_type};base64,{b64encode(content).decode('ascii')}"


def _audio_size_error(limit: int) -> ServiceValidationError:
    """Report the provider limit in MB or the local recording cap in MiB."""
    size = (
        f"{limit // 1024**2} MiB"
        if limit == MAX_RECORDING_BYTES
        else f"{limit // 1_000_000} MB"
    )
    return _service_error(
        "audio_too_large", f"Selected audio is too large (maximum {size})", limit=size
    )


def _ensure_size_limit(
    size: int,
    limit: int,
    translation_key: str,
    media_type: str,
) -> None:
    """Raise when a local media payload is too large to buffer safely."""
    if size <= limit:
        return
    raise _service_error(
        translation_key,
        f"Selected {media_type} is too large; maximum size is "
        f"{limit // 1024 // 1024} MB",
        limit_mb=limit // 1024 // 1024,
    )


async def _ensure_media_access(
    hass: HomeAssistant,
    call: ServiceCall,
    *,
    entity_id: str | None = None,
    admin_only: bool = False,
) -> None:
    """Authorize user-originated access to media read with process privileges."""
    context = getattr(call, "context", None)
    user_id = getattr(context, "user_id", None)
    if user_id is None:
        # Internal Home Assistant calls have no user and retain existing behavior.
        return
    user = await hass.auth.async_get_user(user_id)
    allowed = user is not None
    if user is not None and admin_only:
        allowed = user.is_admin
    elif user is not None and entity_id is not None:
        allowed = user.is_admin or user.permissions.check_entity(entity_id, POLICY_READ)
    if allowed:
        return
    raise Unauthorized(
        context=context,
        entity_id=entity_id,
        permission="admin" if admin_only else POLICY_READ,
    )


def _is_inline_image(image_url: str) -> bool:
    """Check the scheme and media prefix without copying the payload."""
    return image_url[: len("data:image/")].lower() == "data:image/"


def _validate_image_url(image_url: str) -> str:
    """Return a supported image URL or raise a service validation error."""
    parsed = urlparse(image_url)
    if parsed.scheme in {"http", "https"} and parsed.netloc:
        return image_url
    if parsed.scheme == "data" and _is_inline_image(image_url):
        _validate_data_image_size(image_url)
        return image_url
    raise _service_error(
        "invalid_image_url",
        "Image URL must be an http, https, or image data URL",
        url=image_url,
    )


def _base64_decoded_size_upper_bound(payload: str) -> int:
    """Return the largest decoded byte size a base64 payload can produce."""
    padding = len(payload) - len(payload.rstrip("="))
    return ((len(payload) + 3) // 4) * 3 - min(padding, 2)


def _validate_data_image_size(image_url: str) -> None:
    """Raise when an inline image data URL is too large to process safely."""
    try:
        metadata, payload = image_url.split(",", 1)
    except (BinasciiError, ValueError) as err:
        raise _service_error(
            "invalid_image_url",
            "Image URL must be an http, https, or image data URL",
            url=image_url,
        ) from err
    if ";base64" not in metadata.lower():
        # Percent-encoded data URLs are not worth decoding here; cap the raw
        # payload size so callers cannot bypass the same guard.
        _ensure_size_limit(
            len(payload.encode("utf-8")),
            MAX_IMAGE_BYTES,
            "image_too_large",
            "image",
        )
        return
    _ensure_size_limit(
        _base64_decoded_size_upper_bound(payload),
        MAX_IMAGE_BYTES,
        "image_too_large",
        "image",
    )
    try:
        decoded_size = len(b64decode(payload, validate=True))
    except ValueError as err:
        raise _service_error(
            "invalid_image_url",
            "Image URL must be an http, https, or image data URL",
            url=image_url,
        ) from err
    _ensure_size_limit(decoded_size, MAX_IMAGE_BYTES, "image_too_large", "image")


async def _image_from_camera_target(
    hass: HomeAssistant,
    call: ServiceCall,
) -> str | None:
    """Return a data URL from the targeted camera entity, if one was selected."""
    if camera_entity_id := call.data.get(ATTR_CAMERA_ENTITY_ID):
        entity_ids = cv.ensure_list(camera_entity_id)
    elif any(call.data.get(target_key) for target_key in cv.TARGET_ID_KEYS):
        entity_ids = list(await service_helper.async_extract_entity_ids(call))
    else:
        return None
    camera_entities = sorted(
        entity_id for entity_id in entity_ids if entity_id.startswith("camera.")
    )
    if not camera_entities:
        return None
    if len(camera_entities) > 1:
        raise _service_error("select_one_camera", "Select only one camera entity")
    await _ensure_media_access(hass, call, entity_id=camera_entities[0])
    try:
        image = await camera.async_get_image(hass, camera_entities[0])
    except Exception as err:  # pylint: disable=broad-except
        raise _service_error(
            "camera_capture_failed",
            f"Could not capture image from camera entity {camera_entities[0]}",
            entity_id=camera_entities[0],
        ) from err
    _ensure_size_limit(
        len(image.content),
        MAX_IMAGE_BYTES,
        "image_too_large",
        "image",
    )
    return cast(
        str,
        await hass.async_add_executor_job(
            _image_data_url, image.content, image.content_type
        ),
    )


async def _image_from_local_path(hass: HomeAssistant, image_path: str) -> str:
    """Return a data URL from an allowlisted local image path."""
    allowed = await hass.async_add_executor_job(
        hass.config.is_allowed_path,
        image_path,
    )
    if not allowed:
        raise _service_error(
            "local_image_path_not_allowed",
            "Local image path is not in Home Assistant's allowlist_external_dirs",
        )
    path = Path(image_path)
    if not await hass.async_add_executor_job(path.is_file):
        raise _service_error(
            "local_image_not_found",
            f"Local image file not found: {image_path}",
            path=image_path,
        )
    content_type = mimetypes.guess_type(image_path)[0] or "image/jpeg"
    if not content_type.startswith("image/"):
        raise _service_error(
            "local_file_not_image",
            f"Local file is not an image: {image_path}",
            path=image_path,
        )
    size = await hass.async_add_executor_job(lambda: path.stat().st_size)
    _ensure_size_limit(size, MAX_IMAGE_BYTES, "image_too_large", "image")
    try:
        content = await hass.async_add_executor_job(
            read_bounded_file, path, MAX_IMAGE_BYTES
        )
    except ValueError as err:
        raise _service_error(
            "image_too_large",
            "Selected image is too large",
            limit_mb=MAX_IMAGE_BYTES // 1024 // 1024,
        ) from err
    return cast(
        str, await hass.async_add_executor_job(_image_data_url, content, content_type)
    )


async def _image_from_media_source(hass: HomeAssistant, image_file: str) -> str:
    """Return a data URL or URL from a Home Assistant media-source image."""
    if not is_media_source_id(image_file):
        return await _image_from_local_path(hass, image_file)
    from homeassistant.components.media_source import Unresolvable

    try:
        media = await async_resolve_media(hass, image_file, None)
    except Unresolvable as err:
        raise _service_error(
            "image_media_unresolvable",
            f"Could not resolve image file: {image_file}",
            path=image_file,
        ) from err
    if media.path is not None:
        return await _image_from_local_path(hass, str(media.path))
    if media.mime_type and media.mime_type.startswith("image/"):
        return await hass.async_add_executor_job(_validate_image_url, media.url)
    raise _service_error(
        "selected_media_not_image",
        f"Selected media is not an image: {image_file}",
        path=image_file,
    )


@dataclass(frozen=True, slots=True)
class _DeferredInlineImage:
    """A direct inline URL that requires validation before generation."""

    url: str


async def _image_url_from_call(
    hass: HomeAssistant, call: ServiceCall, *, defer_inline_validation: bool = False
) -> str | _DeferredInlineImage:
    """Resolve the selected source and preserve any pending validation."""
    if camera_image := await _image_from_camera_target(hass, call):
        return camera_image
    if image_file := call.data.get(ATTR_IMAGE_FILE):
        await _ensure_media_access(hass, call, admin_only=True)
        return await _image_from_media_source(hass, image_file)
    if image_path := call.data.get(ATTR_IMAGE_PATH):
        await _ensure_media_access(hass, call, admin_only=True)
        return await _image_from_local_path(hass, image_path)
    if image_url := call.data.get(ATTR_IMAGE_URL):
        if defer_inline_validation and _is_inline_image(image_url):
            return _DeferredInlineImage(image_url)
        return await hass.async_add_executor_job(_validate_image_url, image_url)
    raise _service_error(
        "image_source_required",
        "Select a camera entity, image file, local image path, or image URL",
    )


async def _audio_from_local_path(
    hass: HomeAssistant, audio_path: str, limit: int | None = None
) -> tuple[bytes, str]:
    """Return audio bytes and filename from an allowlisted local path."""
    allowed = await hass.async_add_executor_job(
        hass.config.is_allowed_path,
        audio_path,
    )
    if not allowed:
        raise _service_error(
            "local_audio_path_not_allowed",
            "Local audio path is not in Home Assistant's allowlist_external_dirs",
        )
    path = Path(audio_path)
    if not await hass.async_add_executor_job(path.is_file):
        raise _service_error(
            "local_audio_not_found",
            f"Local audio file not found: {audio_path}",
            path=audio_path,
        )
    content_type = mimetypes.guess_type(audio_path)[0] or "audio/wav"
    if not content_type.startswith("audio/"):
        raise _service_error(
            "local_file_not_audio",
            f"Local file is not audio: {audio_path}",
            path=audio_path,
        )
    limit = limit or MAX_AUDIO_BYTES
    size = await hass.async_add_executor_job(lambda: path.stat().st_size)
    if size > limit:
        raise _audio_size_error(limit)
    try:
        content = await hass.async_add_executor_job(read_bounded_file, path, limit)
    except ValueError as err:
        raise _audio_size_error(limit) from err
    return content, path.name


async def _audio_from_media_source(
    hass: HomeAssistant,
    audio_file: str,
    limit: int | None = None,
) -> tuple[bytes, str]:
    """Return audio bytes and filename from Home Assistant media or local path."""
    if not is_media_source_id(audio_file):
        return await _audio_from_local_path(hass, audio_file, limit)
    from homeassistant.components.media_source import Unresolvable

    try:
        media = await async_resolve_media(hass, audio_file, None)
    except Unresolvable as err:
        raise _service_error(
            "audio_media_unresolvable",
            f"Could not resolve audio file: {audio_file}",
            path=audio_file,
        ) from err
    if media.path is None:
        raise _service_error(
            "audio_media_local_required",
            "Selected audio must resolve to a local file",
        )
    if media.mime_type and not media.mime_type.startswith("audio/"):
        raise _service_error(
            "selected_media_not_audio",
            f"Selected media is not audio: {audio_file}",
            path=audio_file,
        )
    return await _audio_from_local_path(hass, str(media.path), limit)


async def _audio_from_call(hass: HomeAssistant, call: ServiceCall) -> tuple[bytes, str]:
    """Resolve the audio source selected for a speech-to-text action."""
    limit = MAX_RECORDING_BYTES if call.data.get("long_recording") else MAX_AUDIO_BYTES
    if audio_file := call.data.get(ATTR_AUDIO_FILE):
        await _ensure_media_access(hass, call, admin_only=True)
        return await _audio_from_media_source(hass, audio_file, limit)
    if audio_path := call.data.get(ATTR_AUDIO_PATH):
        await _ensure_media_access(hass, call, admin_only=True)
        return await _audio_from_local_path(hass, audio_path, limit)
    raise _service_error(
        "audio_source_required",
        "Select an audio file or local audio path",
    )


def _timed_action(
    hass: HomeAssistant,
    execute: Callable[
        [ServiceCall, GroqConfigEntry, GroqRuntimeData, dict[str, Any]],
        Awaitable[GroqServiceResponse],
    ],
) -> ServiceHandler:
    """Route a configured action and measure all work on its account."""

    async def handler(call: ServiceCall) -> GroqServiceResponse:
        service_type = _SERVICE_FIELD_TYPES[call.service]
        entry, runtime = await _runtime_from_call(hass, call, service_type)
        with runtime.client.usage.measure(call.service):
            _ensure_feature(runtime, GroqFeature(service_type))
            service_data = _service_from_call(entry, runtime, call, service_type)
            return await execute(call, entry, runtime, service_data)

    return handler


def _handle_generate_text(
    hass: HomeAssistant, *, use_service_schema: bool = True
) -> ServiceHandler:
    """Build the generate_text service handler."""

    async def execute(
        call: ServiceCall,
        entry: GroqConfigEntry,
        runtime: GroqRuntimeData,
        service_data: dict[str, Any],
    ) -> GroqServiceResponse:
        model = _service_value(call, service_data, ATTR_MODEL, DEFAULT_TEXT_MODEL)
        _ensure_model(
            runtime,
            model,
            GroqFeature.TEXT_GENERATION,
            hass=hass,
            entry=entry,
            service_data=service_data,
        )
        if _reasoning_requested(call.data, service_data):
            _ensure_model(
                runtime,
                model,
                GroqFeature.REASONING,
                hass=hass,
                entry=entry,
                service_data=service_data,
            )

        schema = call.data.get(ATTR_SCHEMA)
        if (
            use_service_schema
            and schema is None
            and service_data.get(CONF_STRUCTURED_OUTPUTS)
        ):
            schema = service_data.get(CONF_SCHEMA)
        options = _request_options(
            entry, call.data, service_data, runtime.model_registry
        )
        request = TextGenerationRequest(
            prompt=call.data[ATTR_PROMPT],
            model=model,
            system_prompt=_service_value(
                call,
                service_data,
                ATTR_SYSTEM_PROMPT,
                DEFAULT_SYSTEM_PROMPT,
            ),
            **options,
            service_id=service_data.get(UNIQUE_ID),
            config_subentry_id=service_data.get(CONF_SUBENTRY_ID),
            protect_free_tier=_service_protect_free_tier(service_data),
        )
        if schema:
            # generate_text doubles as the ergonomic entry point for structured
            # outputs when the selected service has a schema configured.
            _ensure_model(
                runtime,
                model,
                GroqFeature.STRUCTURED_OUTPUTS,
                hass=hass,
                entry=entry,
                service_data=service_data,
            )
            request = structured_generation_request(
                request,
                schema=schema,
                schema_name=_service_value(
                    call,
                    service_data,
                    ATTR_SCHEMA_NAME,
                    service_data.get(CONF_SCHEMA_NAME, "response"),
                ),
                strict=_service_value(call, service_data, ATTR_STRICT, False),
            )
        _ensure_completion_token_limit(runtime, request)
        validate_generation_options(
            runtime.model_registry, request, service_action=True
        )
        if error := await async_request_context_window_error(
            hass, runtime.model_registry, request
        ):
            raise _service_error("request_invalid", error, message=error)
        key = (
            await _async_cache_key(
                hass,
                runtime.prompt_cache,
                "text_generation",
                {
                    "service_id": service_data.get(UNIQUE_ID),
                    "model": request.model,
                    "prompt": request.prompt,
                    "system_prompt": request.system_prompt,
                    **_request_cache_fields(request),
                    "schema": schema,
                    "schema_name": getattr(request, "schema_name", "response"),
                    "strict": getattr(request, "strict", False),
                },
            )
            if not request.browser_search
            and service_prompt_caching(entry, service_data)
            and _prompt_cache_allowed(runtime, request.model)
            else None
        )

        async def generate() -> GroqServiceResponse:
            if isinstance(request, StructuredGenerationRequest):
                return await runtime.client.async_generate_structured(request)
            result = await runtime.client.async_generate_text(request)
            return {
                "text": result.text,
                "reasoning": result.reasoning,
                "executed_tools": result.executed_tools or [],
                "citations": getattr(result, "citations", None) or [],
                "usage_breakdown": result.usage_breakdown or {},
                "model": result.model,
                "usage": result.usage,
                "cached": False,
            }

        return await _cached_response(hass, runtime, request.model, key, generate)

    return _timed_action(hass, execute)


def _handle_generate_structured(hass: HomeAssistant) -> ServiceHandler:
    """Build a generic text-output handler kept for service compatibility."""
    return _handle_generate_text(hass, use_service_schema=False)


def _handle_vision(
    hass: HomeAssistant, feature: GroqFeature, namespace: str
) -> ServiceHandler:
    """Build a vision response action with its capability and cache namespace."""

    async def execute(
        call: ServiceCall,
        entry: GroqConfigEntry,
        runtime: GroqRuntimeData,
        service_data: dict[str, Any],
    ) -> GroqServiceResponse:
        model = _service_value(call, service_data, ATTR_MODEL, DEFAULT_VISION_MODEL)
        _ensure_model(
            runtime,
            model,
            feature,
            hass=hass,
            entry=entry,
            service_data=service_data,
        )
        schema = call.data.get(ATTR_SCHEMA)
        if schema is None and (
            call.data.get(ATTR_STRICT) or ATTR_SCHEMA_NAME in call.data
        ):
            raise _service_error(
                "schema_required", "Provide a schema or remove strict and schema_name"
            )
        if schema is not None:
            _ensure_model(runtime, model, GroqFeature.STRUCTURED_OUTPUTS)
        # Vision caches store the local response for an image and prompt.
        # They do not require provider-side text prompt caching.
        cacheable = service_prompt_caching(
            entry, service_data
        ) and _prompt_cache_allowed(runtime, model, feature)
        source = await _image_url_from_call(
            hass, call, defer_inline_validation=cacheable
        )
        request = VisionRequest(
            prompt=call.data[ATTR_PROMPT],
            model=model,
            system_prompt=_service_value(call, service_data, ATTR_SYSTEM_PROMPT),
            image_url=(
                source.url if isinstance(source, _DeferredInlineImage) else source
            ),
            service_id=service_data.get(UNIQUE_ID),
            config_subentry_id=service_data.get(CONF_SUBENTRY_ID),
            protect_free_tier=_service_protect_free_tier(service_data),
        )
        structured = None
        if schema is not None:
            structured = structured_generation_request(
                request,
                schema,
                call.data.get(ATTR_SCHEMA_NAME, "response"),
                strict=call.data.get(ATTR_STRICT, False),
            )
        if error := await async_request_context_window_error(
            hass, runtime.model_registry, structured or request
        ):
            raise _service_error("request_invalid", error, message=error)
        key = (
            await _async_cache_key(
                hass,
                runtime.prompt_cache,
                namespace,
                {
                    "service_id": service_data.get(UNIQUE_ID),
                    "model": request.model,
                    "prompt": request.prompt,
                    "system_prompt": request.system_prompt,
                    "image_url": request.image_url,
                    "schema": schema,
                    "schema_name": call.data.get(ATTR_SCHEMA_NAME),
                    "strict": call.data.get(ATTR_STRICT),
                },
            )
            if cacheable
            else None
        )

        async def generate() -> GroqServiceResponse:
            # Only a successful generation can populate this exact input key.
            # The shared worker validates once even for overlapping misses.
            if isinstance(source, _DeferredInlineImage):
                await hass.async_add_executor_job(_validate_image_url, source.url)
            if structured is not None:
                return await runtime.client.async_generate_structured(structured)
            result = await runtime.client.async_analyze_image(request)
            return {
                "text": result.text,
                "model": result.model,
                "usage": result.usage,
                "cached": False,
            }

        return await _cached_response(
            hass, runtime, request.model, key, generate, feature
        )

    return _timed_action(hass, execute)


def _handle_analyze_image(hass: HomeAssistant) -> ServiceHandler:
    """Build the image analysis action."""
    return _handle_vision(hass, GroqFeature.VISION, "vision")


def _handle_extract_text_from_image(hass: HomeAssistant) -> ServiceHandler:
    """Build the OCR action, retaining its capability and cache namespace."""
    return _handle_vision(hass, GroqFeature.OCR, "ocr")


def _handle_transcribe_audio(
    hass: HomeAssistant, *, translate: bool = False
) -> ServiceHandler:
    """Build the transcribe_audio service handler."""

    async def execute(
        call: ServiceCall,
        entry: GroqConfigEntry,
        runtime: GroqRuntimeData,
        service_data: dict[str, Any],
    ) -> GroqServiceResponse:
        model = (
            call.data.get(ATTR_MODEL, "whisper-large-v3")
            if translate
            else _service_value(call, service_data, ATTR_MODEL, DEFAULT_STT_MODEL)
        )
        if translate and model != "whisper-large-v3":
            raise _service_error(
                "request_invalid",
                "Translation requires whisper-large-v3",
                message="Translation requires whisper-large-v3",
            )
        response_format = call.data.get("response_format", "json")
        granularities = call.data.get("timestamp_granularities")
        if granularities and response_format != "verbose_json":
            raise _service_error(
                "request_invalid",
                "Timestamps require verbose_json",
                message="Timestamps require verbose_json",
            )
        _ensure_model(
            runtime,
            model,
            GroqFeature.SPEECH_TO_TEXT,
            hass=hass,
            entry=entry,
            service_data=service_data,
        )
        long_recording = call.data.get("long_recording", False)
        if long_recording and response_format != "json":
            message = "Long recordings require JSON without timestamps"
            raise _service_error("long_recording_format", message)
        language = (
            "en"
            if translate
            else _service_value(
                call,
                service_data,
                ATTR_LANGUAGE,
                service_data.get(CONF_LANGUAGE, DEFAULT_STT_LANGUAGE),
            )
        )
        service_id = service_data.get(UNIQUE_ID)
        protect_free_tier = _service_protect_free_tier(service_data)
        kwargs: dict[str, Any] = dict(
            model=model,
            language=language,
            # Translation prompts must be in English, unlike the saved prompt,
            # which matches the audio language.
            prompt=(
                call.data.get(ATTR_PROMPT)
                if translate
                else _service_value(call, service_data, ATTR_PROMPT)
            ),
            service_id=service_id,
            config_subentry_id=service_data.get(CONF_SUBENTRY_ID),
            protect_free_tier=protect_free_tier,
        )
        guard_key = transcription_guard_key(service_id, protect_free_tier)
        if long_recording:
            runtime.client.ensure_request_allowed(guard_key)
        # Limit concurrent decoded buffers before reading any large files.
        async with (
            runtime.client.audio_resource_budget.recording_slot()
            if long_recording
            else nullcontext()
        ):
            if long_recording:
                runtime.client.ensure_request_allowed(guard_key)
            audio, filename = await _audio_from_call(hass, call)
            if long_recording:
                result = {
                    "text": await async_transcribe_recording(
                        hass,
                        audio,
                        runtime.client,
                        kwargs,
                    )
                }
            elif translate or response_format == "verbose_json":
                result = await runtime.client.async_transcribe_audio_result(
                    audio=audio,
                    filename=filename,
                    **kwargs,
                    response_format=response_format,
                    timestamp_granularities=granularities,
                    translate=translate,
                )
            else:
                result = {
                    "text": await runtime.client.async_transcribe_audio(
                        audio=audio, filename=filename, **kwargs
                    )
                }
        return {"model": model, "language": language, "filename": filename, **result}

    return _timed_action(hass, execute)


def _entry_label(entry: GroqConfigEntry) -> str:
    """Return a stable user-facing label for a Groq account."""
    return (
        getattr(entry, "title", None)
        or entry.data.get(CONF_NAME)
        or entry.entry_id
        or "Groq"
    )


def _service_label(entry: GroqConfigEntry, service_data: dict[str, Any]) -> str:
    """Return a user-facing option label for a configured Groq service."""
    service_name = service_data.get(CONF_NAME) or service_data.get(UNIQUE_ID)
    model = service_data.get(ATTR_MODEL)
    label = f"{_entry_label(entry)} - {service_name}"
    return f"{label} ({model})" if model else label


def _service_options(
    hass: HomeAssistant,
    service_type: str,
    *,
    exclude_entry_id: str | None = None,
) -> list[dict[str, str]]:
    """Return select options for Groq service subentries of a feature type."""
    options: list[dict[str, str]] = []
    for entry in _loaded_entries(
        hass,
        exclude_entry_id=exclude_entry_id,
        include_setup=True,
    ):
        runtime = getattr(entry, "runtime_data", None)
        for service_data in _service_subentries(entry, runtime, service_type):
            if service_id := service_data.get(UNIQUE_ID):
                options.append(
                    {
                        "label": _service_label(entry, service_data),
                        "value": service_id,
                    }
                )
    counts = Counter(option["label"] for option in options)
    for option in options:
        if counts[option["label"]] > 1:
            option["label"] += f" [{option['value']}]"
    return sorted(options, key=lambda option: option["label"])


def _select_with_custom_value(options: list[dict[str, str]]) -> dict[str, Any]:
    """Build a dropdown that also accepts manually entered values."""
    return {"select": {"custom_value": True, "options": options}}


def _apply_service_options(
    description: dict[str, Any],
    options: list[dict[str, str]],
) -> dict[str, Any]:
    """Return a service description with a populated Groq Service dropdown."""
    updated = deepcopy(description)
    field = updated.get("fields", {}).get(ATTR_SERVICE_ID)
    if not field:
        return updated
    field["selector"] = _select_with_custom_value(options)
    return updated


async def async_update_service_descriptions(
    hass: HomeAssistant,
    *,
    exclude_entry_id: str | None = None,
) -> None:
    """Populate Groq action descriptions with currently configured services."""
    data = _domain_data(hass)
    if _SERVICE_DESCRIPTIONS not in data:
        data[_SERVICE_DESCRIPTIONS] = await hass.async_add_executor_job(
            load_yaml, _SERVICES_YAML
        )
    descriptions = cast(dict[str, Any], data[_SERVICE_DESCRIPTIONS])
    options_by_type = {
        service_type: _service_options(
            hass, service_type, exclude_entry_id=exclude_entry_id
        )
        for service_type in set(_SERVICE_FIELD_TYPES.values())
    }
    for service_name, service_type in _SERVICE_FIELD_TYPES.items():
        description = _apply_service_options(
            descriptions[service_name], options_by_type[service_type]
        )
        if service_name == SERVICE_TRANSCRIBE_AUDIO:
            language = description["fields"][ATTR_LANGUAGE]
            language["selector"] = _select_with_custom_value(STT_LANGUAGE_OPTIONS)
        service_helper.async_set_service_schema(hass, DOMAIN, service_name, description)


def _handle_clear_cache(hass: HomeAssistant) -> ServiceHandler:
    """Build the clear_cache service handler."""

    async def handler(call: ServiceCall) -> GroqServiceResponse:
        _ensure_config_entry_id(call)
        _entry, runtime = await _runtime_from_call(hass, call)
        _ensure_feature(runtime, GroqFeature.PROMPT_CACHING)
        return {"cleared": runtime.prompt_cache.clear()}

    return handler


def _handle_list_models(hass: HomeAssistant) -> ServiceHandler:
    """Build the list_models service handler."""

    async def handler(call: ServiceCall) -> GroqServiceResponse:
        _ensure_config_entry_id(call)
        entry, runtime = await _runtime_from_call(hass, call)
        if call.data.get(ATTR_REFRESH):
            runtime.model_registry.replace_discovered(
                await runtime.client.async_list_models()
            )
            if runtime.client.can_update_repairs:
                async_reconcile_entry_issues(
                    hass, entry, model_registry=runtime.model_registry
                )
        return {
            "models": [
                model.as_dict()
                for model in sorted(
                    runtime.model_registry.models.values(),
                    key=lambda item: item.model_id,
                )
            ]
        }

    return handler


async def async_register_services(hass: HomeAssistant) -> None:
    """Register Groq response services once."""
    data = _domain_data(hass)
    if data.get(_REGISTERED):
        await async_update_service_descriptions(hass)
        return

    hass.services.async_register(
        DOMAIN,
        SERVICE_GENERATE_TEXT,
        _handle_generate_text(hass),
        schema=GENERATE_TEXT_SCHEMA,
        supports_response=SupportsResponse.ONLY,
    )
    hass.services.async_register(
        DOMAIN,
        SERVICE_GENERATE_STRUCTURED,
        _handle_generate_structured(hass),
        schema=GENERATE_STRUCTURED_SCHEMA,
        supports_response=SupportsResponse.ONLY,
    )
    hass.services.async_register(
        DOMAIN,
        SERVICE_ANALYZE_IMAGE,
        _handle_analyze_image(hass),
        schema=VISION_SCHEMA,
        supports_response=SupportsResponse.ONLY,
    )
    hass.services.async_register(
        DOMAIN,
        SERVICE_EXTRACT_TEXT_FROM_IMAGE,
        _handle_extract_text_from_image(hass),
        schema=OCR_SCHEMA,
        supports_response=SupportsResponse.ONLY,
    )
    hass.services.async_register(
        DOMAIN,
        SERVICE_TRANSCRIBE_AUDIO,
        _handle_transcribe_audio(hass),
        schema=TRANSCRIBE_AUDIO_SCHEMA,
        supports_response=SupportsResponse.ONLY,
    )
    hass.services.async_register(
        DOMAIN,
        SERVICE_TRANSLATE_AUDIO,
        _handle_transcribe_audio(hass, translate=True),
        schema=TRANSLATE_AUDIO_SCHEMA,
        supports_response=SupportsResponse.ONLY,
    )
    hass.services.async_register(
        DOMAIN,
        SERVICE_CLEAR_CACHE,
        _handle_clear_cache(hass),
        schema=CLEAR_CACHE_SCHEMA,
        supports_response=SupportsResponse.ONLY,
    )
    hass.services.async_register(
        DOMAIN,
        SERVICE_LIST_MODELS,
        _handle_list_models(hass),
        schema=LIST_MODELS_SCHEMA,
        supports_response=SupportsResponse.ONLY,
    )
    data[_REGISTERED] = True
    await async_update_service_descriptions(hass)


async def async_unregister_services(hass: HomeAssistant) -> None:
    """Remove Groq response services."""
    data = _domain_data(hass)
    if not data.pop(_REGISTERED, False):
        return
    for service in (
        SERVICE_GENERATE_TEXT,
        SERVICE_GENERATE_STRUCTURED,
        SERVICE_ANALYZE_IMAGE,
        SERVICE_EXTRACT_TEXT_FROM_IMAGE,
        SERVICE_TRANSCRIBE_AUDIO,
        SERVICE_TRANSLATE_AUDIO,
        SERVICE_CLEAR_CACHE,
        SERVICE_LIST_MODELS,
    ):
        hass.services.async_remove(DOMAIN, service)
