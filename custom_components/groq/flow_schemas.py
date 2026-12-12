"""Probatio schemas used by the Groq config and subentry flows."""

from __future__ import annotations

import math
from typing import Any

import probatio
from homeassistant import data_entry_flow
from homeassistant.const import CONF_LLM_HASS_API
from homeassistant.helpers.selector import Selector, selector

from .api import BROWSER_SEARCH_MODELS, browser_search_error
from .compound_tools import compound_builtin_tools_are_valid
from .const import (
    CONF_ADVANCED_OPTIONS,
    CONF_API_KEY,
    CONF_COMPOUND_BUILTIN_TOOLS,
    CONF_ENABLE_LONG_TTS,
    CONF_ENABLED_FEATURES,
    CONF_INCLUDE_REASONING,
    CONF_LANGUAGE,
    CONF_MAX_TOKENS,
    CONF_MODEL,
    CONF_NAME,
    CONF_NORMALIZE_AUDIO,
    CONF_PROMPT,
    CONF_PROMPT_CACHING,
    CONF_PROTECT_FREE_TIER,
    CONF_REASONING_EFFORT,
    CONF_REASONING_FORMAT,
    CONF_REQUEST_BODY_OPTIONS,
    CONF_RESET_OPTIONS,
    CONF_RESET_SAMPLE_RATE,
    CONF_RESET_SPEED,
    CONF_RESET_TEMPERATURE,
    CONF_RESPONSE_FORMAT,
    CONF_SAMPLE_RATE,
    CONF_SCHEMA,
    CONF_SCHEMA_NAME,
    CONF_SEED,
    CONF_SERVICE_TIER,
    CONF_SERVICE_TYPE,
    CONF_SPEED,
    CONF_STOP,
    CONF_STREAM,
    CONF_STRICT,
    CONF_STRUCTURED_OUTPUTS,
    CONF_SYSTEM_PROMPT,
    CONF_TEMPERATURE,
    CONF_TOP_P,
    CONF_VOCAL_DIRECTIONS,
    CONF_VOICE,
    DEFAULT_MODEL,
    DEFAULT_PROTECT_FREE_TIER,
    DEFAULT_RESPONSE_FORMAT,
    DEFAULT_STT_LANGUAGE,
    DEFAULT_STT_MODEL,
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_TEXT_MODEL,
    DEFAULT_TEXT_TEMPERATURE,
    DEFAULT_TTS_SPEED,
    DEFAULT_VISION_MODEL,
    DEFAULT_VOICE,
    FEATURE_LABELS,
    MODELS,
    REASONING_EFFORT_OPTIONS,
    REASONING_FORMAT_OPTIONS,
    RESETTABLE_ADVANCED_TEXT_OPTIONS,
    RESETTABLE_SERVICE_OPTIONS,
    RESETTABLE_TEXT_OPTIONS,
    RESPONSE_FORMATS,
    SERVICE_TIER_OPTIONS,
    SETUP_FEATURES,
    STT_LANGUAGE_OPTIONS,
    STT_LANGUAGES,
    STT_MODELS,
    SUPPORTED_FEATURES,
    TEXT_MODELS,
    TTS_SAMPLE_RATES,
    VISION_MODELS,
    VOCAL_DIRECTION_NONE,
    VOCAL_DIRECTION_OPTIONS,
    voice_options_for_model,
)
from .feature_registry import GroqFeature
from .model_registry import (
    GroqCapability,
    GroqModelRegistry,
    supports_reasoning_effort,
    supports_strict_outputs,
)
from .structured import requests_structured_output, response_format_type
from .text_generation import (
    body_keys_for_option,
    clamp_token_options,
    coerce_completion_tokens,
    effective_body_key,
    request_body_options_validation_error,
)
from .vocal_directions import normalize_vocal_directions, supports_vocal_directions


def _model_default(
    values: dict[str, Any],
    key: str,
    default: str,
    options: list[str],
) -> str:
    """Return a selector default that exists in the current option set."""
    if not options:
        return default
    configured = values.get(key)
    if isinstance(configured, str) and configured in options:
        return configured
    if default in options:
        return default
    return options[0]


def _response_format_default(values: dict[str, Any]) -> str:
    """Return a TTS response format selector default."""
    configured = values.get(CONF_RESPONSE_FORMAT)
    if isinstance(configured, str):
        configured = configured.strip().lower()
        if configured in RESPONSE_FORMATS:
            return configured
    return DEFAULT_RESPONSE_FORMAT


def _sample_rate_default(values: dict[str, Any]) -> int | None:
    """Return a selector-safe TTS sample-rate default."""
    configured = values.get(CONF_SAMPLE_RATE)
    if configured is None or configured == "":
        return None
    try:
        number = float(configured)
        if not number.is_integer():
            return None
        sample_rate = int(number)
    except (TypeError, ValueError):
        return None
    return sample_rate if sample_rate in TTS_SAMPLE_RATES else None


def _speed_default(values: dict[str, Any]) -> float:
    """Return a selector-safe TTS speed default."""
    configured = values.get(CONF_SPEED, DEFAULT_TTS_SPEED)
    try:
        speed = float(configured)
    except (TypeError, ValueError):
        return DEFAULT_TTS_SPEED
    if not 0.5 <= speed <= 5:
        return DEFAULT_TTS_SPEED
    return speed


def _vocal_directions_default(values: dict[str, Any]) -> str:
    """Return a selector-safe TTS vocal directions default."""
    configured = normalize_vocal_directions(values.get(CONF_VOCAL_DIRECTIONS))
    if not configured:
        return VOCAL_DIRECTION_NONE
    return configured


def _supports_model_option(
    registry: GroqModelRegistry | None,
    model: str,
    feature: GroqFeature | GroqCapability,
) -> bool:
    """Return whether a model supports an optional Groq feature."""
    if not model:
        return True
    active_registry = registry or GroqModelRegistry()
    return active_registry.supports(model, feature)


def _model_completion_token_limit(
    model: str,
    registry: GroqModelRegistry | None = None,
) -> int | None:
    """Return the configured completion-token ceiling for a model."""
    active_registry = registry or GroqModelRegistry()
    return active_registry.completion_token_limit(model)


def _max_tokens_selector_config(
    model: str,
    registry: GroqModelRegistry | None = None,
) -> dict[str, Any]:
    """Return a number selector config capped to the selected model."""
    config: dict[str, Any] = {"min": 1, "step": 1, "mode": "box"}
    if limit := _model_completion_token_limit(model, registry):
        config["max"] = limit
    return config


def _requested_max_completion_tokens(data: dict[str, Any]) -> tuple[str, int | None]:
    """Return the field and effective limit used in the outgoing request."""
    field = CONF_MAX_TOKENS
    value = data.get(field)
    body = data.get(CONF_REQUEST_BODY_OPTIONS)
    if isinstance(body, dict) and (key := effective_body_key(body, CONF_MAX_TOKENS)):
        field = CONF_REQUEST_BODY_OPTIONS
        value = body[key]
    return field, coerce_completion_tokens(value)


def _clamp_max_completion_tokens(
    data: dict[str, Any],
    model: str,
    registry: GroqModelRegistry | None = None,
) -> None:
    """Clamp stored token ceilings to the selected model limit in place."""
    limit = _model_completion_token_limit(model, registry)
    if limit is None:
        return

    clamp_token_options(data, (CONF_MAX_TOKENS,), limit, sanitize=True)
    body = data.get(CONF_REQUEST_BODY_OPTIONS)
    if isinstance(body, dict):
        clamp_token_options(
            body, body_keys_for_option(CONF_MAX_TOKENS), limit, sanitize=True
        )


def saved_model_capabilities(data: dict[str, Any]) -> set[GroqCapability]:
    """Retain capabilities evidenced by saved settings in this flow only."""
    capabilities: set[GroqCapability] = set()
    options = data.get(CONF_REQUEST_BODY_OPTIONS)
    body = options if isinstance(options, dict) else {}
    if data.get(CONF_LLM_HASS_API):
        capabilities.add(GroqCapability.TOOL_CALLING)
    if CONF_PROMPT_CACHING in data:
        capabilities.add(GroqCapability.PROMPT_CACHING)
    if any(
        key in data or key in body
        for key in (
            CONF_REASONING_EFFORT,
            CONF_REASONING_FORMAT,
            CONF_INCLUDE_REASONING,
        )
    ):
        capabilities.add(GroqCapability.REASONING)
    if (
        CONF_STRUCTURED_OUTPUTS in data
        or CONF_SCHEMA in data
        or requests_structured_output(body.get(CONF_RESPONSE_FORMAT))
    ):
        capabilities.add(GroqCapability.STRUCTURED_OUTPUTS)
    return capabilities


def sanitize_text_generation_service_data(
    user_input: dict[str, Any],
    model_registry: GroqModelRegistry | None = None,
) -> dict[str, Any]:
    """Remove hidden model-scoped options that no longer fit the selected model."""
    data = dict(user_input)
    model = str(data.get(CONF_MODEL, ""))
    request_body_options = data.get(CONF_REQUEST_BODY_OPTIONS)
    if isinstance(request_body_options, dict):
        request_body_options = dict(request_body_options)
        data[CONF_REQUEST_BODY_OPTIONS] = request_body_options

    if not _supports_model_option(model_registry, model, GroqFeature.REASONING):
        for key in (
            CONF_REASONING_EFFORT,
            CONF_REASONING_FORMAT,
            CONF_INCLUDE_REASONING,
        ):
            data.pop(key, None)
        if isinstance(request_body_options, dict):
            for key in ("reasoning_effort", "reasoning_format", "include_reasoning"):
                request_body_options.pop(key, None)
    else:
        efforts = [option["value"] for option in _reasoning_effort_options(model)]
        for source in (data, request_body_options):
            if (
                isinstance(source, dict)
                and source.get(CONF_REASONING_EFFORT) not in efforts
            ):
                source.pop(CONF_REASONING_EFFORT, None)

    if not _supports_model_option(model_registry, model, GroqFeature.PROMPT_CACHING):
        data.pop(CONF_PROMPT_CACHING, None)

    if model not in BROWSER_SEARCH_MODELS:
        data.pop("browser_search", None)

    if not _supports_model_option(model_registry, model, GroqCapability.COMPOUND):
        data.pop(CONF_COMPOUND_BUILTIN_TOOLS, None)
        if isinstance(request_body_options, dict):
            request_body_options.pop("compound_custom", None)

    if not _supports_model_option(
        model_registry,
        model,
        GroqFeature.STRUCTURED_OUTPUTS,
    ):
        for key in (
            CONF_STRUCTURED_OUTPUTS,
            CONF_SCHEMA,
            CONF_SCHEMA_NAME,
            CONF_STRICT,
        ):
            data.pop(key, None)
        if isinstance(request_body_options, dict) and (
            requests_structured_output(request_body_options.get("response_format"))
        ):
            request_body_options.pop("response_format", None)

    if not supports_strict_outputs(model):
        data.pop(CONF_STRICT, None)

    _clamp_max_completion_tokens(data, model, model_registry)
    if isinstance(request_body_options, dict) and not request_body_options:
        data.pop(CONF_REQUEST_BODY_OPTIONS, None)
    return data


def text_generation_model_capability_summary(
    model: str,
    registry: GroqModelRegistry | None = None,
) -> str:
    """Return a short user-facing capability summary for a text model."""
    active_registry = registry or GroqModelRegistry()
    model_data = active_registry.get(model)
    capabilities = model_data.capabilities if model_data else frozenset()
    limit = _model_completion_token_limit(model, active_registry)
    supported: list[str] = []
    unsupported: list[str] = []
    supported.append("Assist")
    supported.append("data generation tasks")
    if GroqCapability.STRUCTURED_OUTPUTS in capabilities:
        supported.append("structured outputs")
    else:
        unsupported.append("structured outputs")
    if GroqCapability.REASONING in capabilities:
        supported.append("reasoning")
    if GroqCapability.PROMPT_CACHING in capabilities:
        supported.append("local response caching")
    if GroqCapability.TOOL_CALLING in capabilities:
        supported.append("Home Assistant tool calls")
    else:
        unsupported.append("Home Assistant tool calls")
    if model in BROWSER_SEARCH_MODELS:
        supported.append("browser search")
    if GroqCapability.VISION in capabilities:
        supported.append("image input")

    summary = f"Supported: {', '.join(supported)}."
    if unsupported:
        summary = f"{summary} Not supported: {', '.join(unsupported)}."
    if model_data and model_data.context_window:
        summary = f"{summary} Context window: {model_data.context_window:,} tokens."
    if limit:
        summary = f"{summary} Max completion: {limit:,} tokens."
    return summary


def text_generation_model_select_options(
    models: list[str],
    registry: GroqModelRegistry | None = None,
) -> list[dict[str, str]]:
    """Return text generation model options with capability labels."""
    return [
        {
            "value": model,
            "label": f"{model} - {text_generation_model_capability_summary(model, registry)}",
        }
        for model in models
    ]


def api_key_selector() -> Selector[Any]:
    """Return a password-style selector for Groq API keys."""
    return selector({"text": {"type": "password"}})


def setup_schema() -> probatio.Schema:
    """Return the account-level setup schema."""
    return probatio.Schema(
        {
            probatio.Required(CONF_NAME, default="Groq"): str,
            probatio.Required(CONF_API_KEY): api_key_selector(),
        }
    )


def service_type_schema() -> probatio.Schema:
    """Return the Groq service type selector schema."""
    return probatio.Schema(
        {
            probatio.Required(CONF_SERVICE_TYPE): selector(
                {
                    "select": {
                        "options": [
                            {"value": feature, "label": FEATURE_LABELS[feature]}
                            for feature in SETUP_FEATURES
                        ],
                        "mode": "list",
                    }
                }
            )
        }
    )


def _protect_free_tier_field(values: dict[str, Any]) -> tuple[Any, Any]:
    """Return the shared per-service free-tier protection schema field."""
    return (
        probatio.Optional(
            CONF_PROTECT_FREE_TIER,
            default=values.get(CONF_PROTECT_FREE_TIER, DEFAULT_PROTECT_FREE_TIER),
        ),
        selector({"boolean": {}}),
    )


def speech_to_text_schema(
    user_input: dict[str, Any] | None = None,
    model_options: list[str] | None = None,
    default_language: str | None = None,
) -> probatio.Schema:
    """Return the speech-to-text service schema."""
    values = user_input or {}
    models = model_options or STT_MODELS
    protect_field, protect_selector = _protect_free_tier_field(values)
    language_default = _model_default(
        values,
        CONF_LANGUAGE,
        default_language or DEFAULT_STT_LANGUAGE,
        STT_LANGUAGES,
    )
    return probatio.Schema(
        {
            probatio.Required(
                CONF_NAME,
                default=values.get(CONF_NAME, "Speech-to-Text"),
            ): str,
            probatio.Required(
                CONF_MODEL,
                default=_model_default(values, CONF_MODEL, DEFAULT_STT_MODEL, models),
            ): selector({"select": {"options": models}}),
            probatio.Required(
                CONF_LANGUAGE,
                default=language_default,
            ): selector({"select": {"options": STT_LANGUAGE_OPTIONS}}),
            # A suggested value, not a default: a default would restore the saved
            # prompt when the user clears the field during reconfiguration.
            probatio.Optional(
                CONF_PROMPT,
                description={"suggested_value": values.get(CONF_PROMPT)},
            ): selector({"text": {"multiline": True}}),
            protect_field: protect_selector,
        }
    )


def reset_control(
    key: str, enabled: bool, *, selected: bool = False
) -> dict[probatio.Optional, Any]:
    """Offer an explicit reset only while the option has a value."""
    if not enabled:
        return {}
    marker = probatio.Optional(key, default=True if selected else probatio.UNDEFINED)
    return {marker: selector({"boolean": {}})}


def text_to_speech_schema(
    user_input: dict[str, Any] | None = None,
    model_options: list[str] | None = None,
    voice_options: list[str] | None = None,
    *,
    clear_voice: bool = False,
    ffmpeg_available: bool = True,
    reconfigure: bool = False,
    inherited_options: frozenset[str] = frozenset(),
) -> probatio.Schema:
    """Return the text-to-speech service schema."""
    values = user_input or {}
    models = model_options or MODELS
    protect_field, protect_selector = _protect_free_tier_field(values)
    selected_model = _model_default(values, CONF_MODEL, DEFAULT_MODEL, models)
    voices = voice_options or voice_options_for_model(selected_model)
    ffmpeg_option_selector = selector({"boolean": {"read_only": not ffmpeg_available}})
    sample_rate_default = _sample_rate_default(values)
    sample_rate_field = (
        probatio.Optional(CONF_SAMPLE_RATE, default=sample_rate_default)
        if sample_rate_default is not None
        else probatio.Optional(CONF_SAMPLE_RATE)
    )
    has_speed = values.get(CONF_SPEED) not in (None, "")
    response_formats = RESPONSE_FORMATS
    voice_field = (
        probatio.Required(CONF_VOICE)
        if clear_voice
        else probatio.Required(
            CONF_VOICE,
            default=_model_default(values, CONF_VOICE, DEFAULT_VOICE, voices),
        )
    )
    directions = {}
    if supports_vocal_directions(selected_model):
        directions[
            probatio.Optional(
                CONF_VOCAL_DIRECTIONS,
                default=_vocal_directions_default(values),
            )
        ] = selector(
            {
                "select": {
                    "options": VOCAL_DIRECTION_OPTIONS,
                    "custom_value": True,
                    "mode": "dropdown",
                }
            }
        )
    return probatio.Schema(
        {
            probatio.Required(
                CONF_NAME,
                default=values.get(CONF_NAME, "Text-to-Speech"),
            ): str,
            probatio.Required(
                CONF_MODEL,
                default=selected_model,
            ): selector({"select": {"options": models}}),
            voice_field: selector({"select": {"options": voices}}),
            probatio.Optional(
                CONF_RESPONSE_FORMAT,
                default=_response_format_default(values),
            ): selector({"select": {"options": response_formats}}),
            sample_rate_field: selector(
                {
                    "number": {
                        "min": min(TTS_SAMPLE_RATES),
                        "max": max(TTS_SAMPLE_RATES),
                        "step": 1,
                        "mode": "box",
                    }
                }
            ),
            **reset_control(
                CONF_RESET_SAMPLE_RATE,
                sample_rate_default is not None
                or CONF_SAMPLE_RATE in inherited_options,
            ),
            probatio.Optional(
                CONF_SPEED,
                default=(
                    _speed_default(values)
                    if has_speed or not reconfigure
                    else probatio.UNDEFINED
                ),
            ): selector(
                {
                    "number": {
                        "min": 0.5,
                        "max": 5,
                        "step": 0.1,
                        "mode": "slider",
                    }
                }
            ),
            **reset_control(
                CONF_RESET_SPEED,
                reconfigure and (has_speed or CONF_SPEED in inherited_options),
            ),
            **directions,
            probatio.Optional(
                CONF_NORMALIZE_AUDIO,
                default=(
                    values.get(CONF_NORMALIZE_AUDIO, False)
                    if ffmpeg_available
                    else False
                ),
            ): ffmpeg_option_selector,
            probatio.Optional(
                CONF_ENABLE_LONG_TTS,
                default=(
                    values.get(CONF_ENABLE_LONG_TTS, False)
                    if ffmpeg_available
                    else False
                ),
            ): ffmpeg_option_selector,
            protect_field: protect_selector,
        }
    )


def image_recognition_schema(
    user_input: dict[str, Any] | None = None,
    model_options: list[str] | None = None,
) -> probatio.Schema:
    """Return the image recognition service schema."""
    values = user_input or {}
    models = model_options or VISION_MODELS
    protect_field, protect_selector = _protect_free_tier_field(values)
    return probatio.Schema(
        {
            probatio.Required(
                CONF_NAME,
                default=values.get(CONF_NAME, "Image Recognition"),
            ): str,
            probatio.Required(
                CONF_MODEL,
                default=_model_default(
                    values, CONF_MODEL, DEFAULT_VISION_MODEL, models
                ),
            ): selector({"select": {"options": models}}),
            probatio.Optional(
                CONF_SYSTEM_PROMPT,
                default=values.get(CONF_SYSTEM_PROMPT, ""),
            ): str,
            probatio.Optional(
                CONF_PROMPT_CACHING, default=values.get(CONF_PROMPT_CACHING, False)
            ): selector({"boolean": {}}),
            protect_field: protect_selector,
        }
    )


def text_generation_model_default(values: dict[str, Any], models: list[str]) -> str:
    """Use the same available model for the form and its capability summary."""
    return _model_default(values, CONF_MODEL, DEFAULT_TEXT_MODEL, models)


def text_generation_basic_schema(
    user_input: dict[str, Any] | None = None,
    model_options: list[str] | None = None,
    model_registry: GroqModelRegistry | None = None,
    *,
    llm_api_options: list[dict[str, str]] | None = None,
    reconfigure: bool = False,
    inherited_options: frozenset[str] = frozenset(),
) -> probatio.Schema:
    """Return the basic text generation service schema."""
    values = user_input or {}
    models = model_options or TEXT_MODELS
    protect_field, protect_selector = _protect_free_tier_field(values)
    return probatio.Schema(
        {
            probatio.Required(
                CONF_NAME,
                default=values.get(CONF_NAME, "Text Generation"),
            ): str,
            probatio.Required(
                CONF_MODEL,
                default=text_generation_model_default(values, models),
            ): selector(
                {
                    "select": {
                        "options": text_generation_model_select_options(
                            models,
                            model_registry,
                        )
                    }
                }
            ),
            probatio.Optional(
                CONF_SYSTEM_PROMPT,
                default=values.get(CONF_SYSTEM_PROMPT, DEFAULT_SYSTEM_PROMPT),
            ): selector({"text": {"multiline": True}}),
            probatio.Optional(
                CONF_LLM_HASS_API,
                default=values.get(CONF_LLM_HASS_API, []),
            ): selector(
                {
                    "select": {
                        "options": llm_api_options or [],
                        "multiple": True,
                        "mode": "list",
                    }
                }
            ),
            **_optional_selector(
                values,
                CONF_TEMPERATURE,
                selector({"number": {"min": 0, "max": 2, "step": 0.1, "mode": "box"}}),
                None if reconfigure else DEFAULT_TEXT_TEMPERATURE,
            ),
            **reset_control(
                CONF_RESET_TEMPERATURE,
                reconfigure
                and CONF_TEMPERATURE in (resettable_fields(values) | inherited_options),
            ),
            probatio.Optional(
                CONF_ADVANCED_OPTIONS,
                default=values.get(CONF_ADVANCED_OPTIONS, False),
            ): selector({"boolean": {}}),
            protect_field: protect_selector,
        }
    )


def _optional_selector(
    values: dict[str, Any], key: str, field: Selector[Any], default: Any = None
) -> dict[probatio.Optional, Selector[Any]]:
    """Keep a malformed saved default from blocking the reset control."""
    value = values.get(key, default)
    if value is not None:
        try:
            checked = probatio.Schema(field)(value)
            if isinstance(checked, float) and not math.isfinite(checked):
                value = None
        except (probatio.Invalid, TypeError, ValueError, OverflowError):
            value = None
    marker = probatio.Optional(
        key, default=value if value is not None else probatio.UNDEFINED
    )
    return {marker: field}


def _structured_output_option(key: str, default: Any) -> data_entry_flow.Optional:
    """Show a schema field while Structured Outputs is enabled."""
    return data_entry_flow.Optional(
        key,
        default=default,
        visible={"field": CONF_STRUCTURED_OUTPUTS, "value": True},
    )


def _reasoning_effort_options(model: str) -> list[dict[str, str]]:
    """Restrict effort choices to the selected model's documented modes."""
    return [
        option
        for option in REASONING_EFFORT_OPTIONS
        if supports_reasoning_effort(model, option["value"])
    ]


def resettable_fields(values: dict[str, Any]) -> frozenset[str]:
    """Collect configured reset targets, including raw chat option aliases."""
    body = values.get(CONF_REQUEST_BODY_OPTIONS)
    fields = {
        key for key in RESETTABLE_SERVICE_OPTIONS if values.get(key) not in (None, "")
    }
    if isinstance(body, dict):
        fields.update(
            key
            for key in RESETTABLE_TEXT_OPTIONS
            if effective_body_key(body, key) is not None
        )
    return frozenset(fields)


def text_generation_advanced_schema(
    user_input: dict[str, Any] | None = None,
    model_registry: GroqModelRegistry | None = None,
    *,
    inherited_options: frozenset[str] = frozenset(),
) -> probatio.Schema:
    """Return advanced text generation request options."""
    values = user_input or {}
    model = str(values.get(CONF_MODEL, ""))
    schema: dict[Any, Any] = {
        **_optional_selector(
            values,
            CONF_MAX_TOKENS,
            selector({"number": _max_tokens_selector_config(model, model_registry)}),
        ),
        **_optional_selector(
            values,
            CONF_TOP_P,
            selector({"number": {"min": 0, "max": 1, "step": 0.01, "mode": "box"}}),
        ),
        **_optional_selector(
            values, CONF_STOP, selector({"text": {"multiline": True}})
        ),
        **_optional_selector(
            values,
            CONF_SEED,
            selector({"number": {"min": 0, "step": 1, "mode": "box"}}),
        ),
        probatio.Optional(
            CONF_SERVICE_TIER,
            default=values.get(CONF_SERVICE_TIER, ""),
        ): selector({"select": {"options": SERVICE_TIER_OPTIONS}}),
        probatio.Optional(CONF_STREAM, default=values.get(CONF_STREAM, True)): selector(
            {"boolean": {}}
        ),
    }
    if model in BROWSER_SEARCH_MODELS:
        schema[
            probatio.Optional(
                "browser_search", default=values.get("browser_search", False)
            )
        ] = selector({"boolean": {}})
    if _supports_model_option(model_registry, model, GroqFeature.REASONING):
        schema.update(
            {
                probatio.Optional(
                    CONF_REASONING_EFFORT,
                    default=values.get(CONF_REASONING_EFFORT, ""),
                ): selector({"select": {"options": _reasoning_effort_options(model)}}),
                probatio.Optional(
                    CONF_REASONING_FORMAT,
                    default=values.get(CONF_REASONING_FORMAT, ""),
                ): selector({"select": {"options": REASONING_FORMAT_OPTIONS}}),
                data_entry_flow.Optional(
                    CONF_INCLUDE_REASONING,
                    default=values.get(CONF_INCLUDE_REASONING, False),
                    visible={"field": CONF_REASONING_FORMAT, "value": ""},
                ): selector({"boolean": {}}),
            }
        )
    if _supports_model_option(model_registry, model, GroqFeature.PROMPT_CACHING):
        schema[
            probatio.Optional(
                CONF_PROMPT_CACHING,
                default=values.get(CONF_PROMPT_CACHING, False),
            )
        ] = selector({"boolean": {}})
    if _supports_model_option(model_registry, model, GroqFeature.STRUCTURED_OUTPUTS):
        schema.update(
            {
                probatio.Optional(
                    CONF_STRUCTURED_OUTPUTS,
                    default=values.get(CONF_STRUCTURED_OUTPUTS, False),
                ): selector({"boolean": {}}),
                _structured_output_option(
                    CONF_SCHEMA_NAME,
                    values.get(CONF_SCHEMA_NAME, "response"),
                ): str,
                _structured_output_option(
                    CONF_SCHEMA, values.get(CONF_SCHEMA, {})
                ): selector({"object": {}}),
            }
        )
        if supports_strict_outputs(model):
            schema[
                _structured_output_option(CONF_STRICT, values.get(CONF_STRICT, False))
            ] = selector({"boolean": {}})
    schema[
        probatio.Optional(
            CONF_REQUEST_BODY_OPTIONS,
            default=values.get(CONF_REQUEST_BODY_OPTIONS, {}),
        )
    ] = selector({"object": {}})
    # Number selectors restore defaults for omitted fields and reject null.
    # Inherited settings are reset targets only. Using them as defaults
    # would copy account settings to the service on an unrelated edit.
    targets = resettable_fields(values) | inherited_options
    resettable = [key for key in RESETTABLE_ADVANCED_TEXT_OPTIONS if key in targets]
    if resettable:
        schema[probatio.Optional(CONF_RESET_OPTIONS)] = selector(
            {
                "select": {
                    "options": resettable,
                    "multiple": True,
                    "translation_key": CONF_RESET_OPTIONS,
                }
            }
        )
    return probatio.Schema(schema)


def entry_defaults(user_input: dict[str, Any]) -> dict[str, Any]:
    """Return normalized account-level setup data."""
    data = dict(user_input)
    if not data.get(CONF_NAME):
        data[CONF_NAME] = "Groq"
    data.pop(CONF_ENABLED_FEATURES, None)
    return data


async def validate_user_input(user_input: dict[str, Any]) -> None:
    """Validate account-level setup input."""
    if not user_input.get(CONF_API_KEY):
        raise ValueError("API key is required")
    if CONF_ENABLED_FEATURES in user_input:
        enabled_features = user_input[CONF_ENABLED_FEATURES]
        if isinstance(enabled_features, str):
            enabled_features = [enabled_features]
        try:
            invalid_features = set(enabled_features) - set(SUPPORTED_FEATURES)
        except TypeError as err:
            raise ValueError("Enabled features are invalid") from err
        if invalid_features:
            raise ValueError("Enabled features are invalid")


def clean_service_input(user_input: dict[str, Any]) -> dict[str, Any]:
    """Remove blank service fields before storing a subentry."""
    data = dict(user_input)
    data.pop(CONF_API_KEY, None)
    # Empty strings come back from optional selectors when the user leaves them
    # blank. Drop those values so service calls can fall back to integration
    # defaults instead of storing meaningless overrides.
    for key in (
        CONF_ADVANCED_OPTIONS,
        CONF_LLM_HASS_API,
        CONF_LANGUAGE,
        CONF_PROMPT,
        CONF_REASONING_EFFORT,
        CONF_REASONING_FORMAT,
        CONF_RESPONSE_FORMAT,
        CONF_SAMPLE_RATE,
        CONF_SERVICE_TIER,
        CONF_STOP,
        CONF_COMPOUND_BUILTIN_TOOLS,
    ):
        if data.get(key) in ("", None):
            data.pop(key, None)
    if isinstance(data.get(CONF_PROMPT), str):
        data[CONF_PROMPT] = data[CONF_PROMPT].strip()
        if not data[CONF_PROMPT]:
            data.pop(CONF_PROMPT, None)
    if isinstance(data.get(CONF_RESPONSE_FORMAT), str):
        data[CONF_RESPONSE_FORMAT] = data[CONF_RESPONSE_FORMAT].strip().lower()
        if not data[CONF_RESPONSE_FORMAT]:
            data.pop(CONF_RESPONSE_FORMAT, None)
    if data.get(CONF_SAMPLE_RATE) in ("", None):
        data.pop(CONF_SAMPLE_RATE, None)
    elif isinstance(data.get(CONF_SAMPLE_RATE), str):
        try:
            data[CONF_SAMPLE_RATE] = int(data[CONF_SAMPLE_RATE])
        except ValueError:
            pass
    if data.get(CONF_SPEED) in ("", None):
        data.pop(CONF_SPEED, None)
    elif isinstance(data.get(CONF_SPEED), str):
        try:
            data[CONF_SPEED] = float(data[CONF_SPEED])
        except ValueError:
            pass
    if CONF_VOCAL_DIRECTIONS in data:
        data[CONF_VOCAL_DIRECTIONS] = normalize_vocal_directions(
            data.get(CONF_VOCAL_DIRECTIONS)
        )
    if not data.get(CONF_LLM_HASS_API):
        data.pop(CONF_LLM_HASS_API, None)
    if not data.get(CONF_REQUEST_BODY_OPTIONS):
        data.pop(CONF_REQUEST_BODY_OPTIONS, None)
    if not data.get(CONF_SCHEMA):
        data.pop(CONF_SCHEMA, None)
    if not data.get(CONF_INCLUDE_REASONING):
        data.pop(CONF_INCLUDE_REASONING, None)
    if not data.get(CONF_COMPOUND_BUILTIN_TOOLS):
        data.pop(CONF_COMPOUND_BUILTIN_TOOLS, None)
    return data


def validate_text_generation_input(
    user_input: dict[str, Any],
    model_registry: GroqModelRegistry | None = None,
) -> dict[str, str]:
    """Return validation errors for text generation options."""
    errors: dict[str, str] = {}
    model = str(user_input.get(CONF_MODEL, ""))
    # Reasoning, local response caching, and strict structured outputs are model-scoped
    # Groq features. Validate here so unsupported combinations fail in the setup
    # UI instead of later during Assist or service execution.
    has_reasoning_options = any(
        (
            user_input.get(CONF_REASONING_EFFORT),
            user_input.get(CONF_REASONING_FORMAT),
            user_input.get(CONF_INCLUDE_REASONING),
        )
    )
    if has_reasoning_options and not _supports_model_option(
        model_registry, model, GroqFeature.REASONING
    ):
        errors[CONF_MODEL] = "unsupported_reasoning_model"
    elif not supports_reasoning_effort(model, user_input.get(CONF_REASONING_EFFORT)):
        errors[CONF_REASONING_EFFORT] = "invalid_reasoning_effort"
    if user_input.get(CONF_PROMPT_CACHING) and not _supports_model_option(
        model_registry, model, GroqFeature.PROMPT_CACHING
    ):
        errors[CONF_MODEL] = "unsupported_prompt_caching_model"
    if user_input.get(CONF_STRUCTURED_OUTPUTS) and not _supports_model_option(
        model_registry, model, GroqFeature.STRUCTURED_OUTPUTS
    ):
        errors[CONF_MODEL] = "unsupported_structured_outputs_model"
    if user_input.get(CONF_LLM_HASS_API) and not _supports_model_option(
        model_registry,
        model,
        GroqCapability.TOOL_CALLING,
    ):
        errors[CONF_LLM_HASS_API] = "unsupported_tool_calling_model"
    compound_builtin_tools = user_input.get(CONF_COMPOUND_BUILTIN_TOOLS)
    if compound_builtin_tools:
        if not _supports_model_option(model_registry, model, GroqCapability.COMPOUND):
            errors[CONF_COMPOUND_BUILTIN_TOOLS] = (
                "unsupported_compound_builtin_tools_model"
            )
        elif not compound_builtin_tools_are_valid(compound_builtin_tools):
            errors[CONF_COMPOUND_BUILTIN_TOOLS] = "invalid_compound_builtin_tools"
    body = user_input.get(CONF_REQUEST_BODY_OPTIONS)
    if body is not None and not isinstance(body, dict):
        errors[CONF_REQUEST_BODY_OPTIONS] = "invalid_request_body_options"
    if user_input.get("browser_search") and (
        error := browser_search_error(
            model,
            structured=bool(user_input.get(CONF_STRUCTURED_OUTPUTS)),
            response_format=(
                body.get(CONF_RESPONSE_FORMAT) if isinstance(body, dict) else None
            ),
        )
    ):
        errors["browser_search"] = error[0]
    active_registry = model_registry or GroqModelRegistry()
    if body_error := request_body_options_validation_error(
        active_registry,
        model,
        user_input.get(CONF_REQUEST_BODY_OPTIONS),
    ):
        errors[CONF_REQUEST_BODY_OPTIONS] = body_error
    elif isinstance(body, dict) and not supports_reasoning_effort(
        model, body.get(CONF_REASONING_EFFORT)
    ):
        errors[CONF_REQUEST_BODY_OPTIONS] = "invalid_reasoning_effort"
    elif (
        isinstance(body, dict)
        and isinstance(response_format := body.get(CONF_RESPONSE_FORMAT), dict)
        and response_format_type(response_format) == "json_schema"
        and isinstance(settings := response_format.get("json_schema"), dict)
        and settings.get(CONF_STRICT)
        and not supports_strict_outputs(model)
    ):
        errors[CONF_REQUEST_BODY_OPTIONS] = "invalid_response_format"
    limit = _model_completion_token_limit(model, model_registry)
    if limit is not None:
        field, requested = _requested_max_completion_tokens(user_input)
        if requested is not None and requested > limit:
            errors[field] = "max_completion_tokens_exceeded"
    return errors
