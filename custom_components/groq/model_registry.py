"""Model and capability registry for Groq features."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import lru_cache
from typing import Any

from .const import (
    COMPOUND_MODELS,
    DEFAULT_VISION_MODEL as DEFAULT_VISION_MODEL,
    MODELS,
    MUSE_VISION_MODEL,
    PROMPT_CACHING_MODELS,
    QWEN_VISION_MODEL,
    REASONING_MODELS,
    RETIRED_MODELS,
    STRICT_STRUCTURED_OUTPUTS_MODELS,
    STRUCTURED_OUTPUTS_MODELS,
    STT_MODELS,
    TEXT_MODELS,
    VISION_MODELS,
)
from .feature_registry import GroqFeature


class GroqCapability(StrEnum):
    """Capability ids used to match models to features."""

    TEXT = "text_generation"
    TEXT_GENERATION = "text_generation"
    SPEECH_TO_TEXT = "speech_to_text"
    TEXT_TO_SPEECH = "text_to_speech"
    VISION = "vision"
    OCR = "vision"
    REASONING = "reasoning"
    STRUCTURED_OUTPUTS = "structured_outputs"
    PROMPT_CACHING = "prompt_caching"
    COMPOUND = "compound"
    TOOL_CALLING = "tool_calling"


@dataclass(frozen=True, slots=True)
class GroqModel:
    """Groq model metadata relevant to the integration."""

    model_id: str
    active: bool = True
    owned_by: str | None = None
    context_window: int | None = None
    max_completion_tokens: int | None = None
    capabilities: frozenset[GroqCapability] = frozenset()

    @property
    def completion_token_limit(self) -> int | None:
        """Return the safest known upper bound for generated tokens."""
        limits = [
            value
            for value in (self.context_window, self.max_completion_tokens)
            if value is not None
        ]
        return min(limits) if limits else None

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "id": self.model_id,
            "active": self.active,
            "owned_by": self.owned_by,
            "context_window": self.context_window,
            "max_completion_tokens": self.max_completion_tokens,
            "completion_token_limit": self.completion_token_limit,
            "capabilities": sorted(str(capability) for capability in self.capabilities),
        }


def image_limit(model_id: str, default: int = 4) -> int:
    """Return the model's documented per-request image limit."""
    if model_id == QWEN_VISION_MODEL:
        return 3
    if model_id == MUSE_VISION_MODEL:
        return 5
    return default


def supports_reasoning_effort(model_id: str, effort: object) -> bool:
    """Match the selected reasoning model's effort modes, including UI defaults."""
    if effort == "xhigh":
        return model_id == MUSE_VISION_MODEL
    if effort in ("none", "default"):
        return model_id in (QWEN_VISION_MODEL, "qwen/qwen3-32b")
    return effort in (None, "", "low", "medium", "high")


def supports_strict_outputs(model_id: str) -> bool:
    """Return whether Groq documents strict JSON Schema decoding."""
    return model_id in STRICT_STRUCTURED_OUTPUTS_MODELS


DEFAULT_STRUCTURED_MODEL = "openai/gpt-oss-20b"

METADATA_SUPPORT_FLAGS = ("supported", "available", "enabled", "active")
# Accept both snake_case and camelCase collections such as supportedFeatures.
_CAPABILITY_FIELDS = frozenset(
    {
        "capabilities",
        "capability",
        "endpoints",
        "endpoint",
        "features",
        "feature",
        "tasks",
        "task",
    }
)
CAPABILITY_METADATA_KEYS = _CAPABILITY_FIELDS | {
    f"{flag}{separator}{field}"
    for field in _CAPABILITY_FIELDS
    for flag in METADATA_SUPPORT_FLAGS
    for separator in ("", "_")
}
# Only machine-readable fields describe capabilities. A description or
# example may mention other tasks without advertising them.
CAPABILITY_DESCRIPTOR_KEYS = CAPABILITY_METADATA_KEYS | {
    *METADATA_SUPPORT_FLAGS,
    "id",
    "name",
    "type",
    "key",
    "value",
    "values",
}
DESCRIPTIVE_METADATA_KEYS = frozenset(
    {
        "description",
        "descriptions",
        "summary",
        "example",
        "examples",
        "documentation",
        "title",
        "display_name",
        "displayname",
        "notes",
    }
)
GENERIC_MODALITY_KEYS = frozenset({"modality", "modalities"})
INPUT_CAPABILITY_METADATA_KEYS = frozenset(
    {
        *GENERIC_MODALITY_KEYS,
        "inputmodalities",
        "inputmodality",
        "input_modality",
        "input_modalities",
        "input",
        "inputs",
        "inputtypes",
        "inputtype",
        "input_type",
        "input_types",
        "supportedinputs",
        "supported_inputs",
    }
)
OUTPUT_CAPABILITY_METADATA_KEYS = frozenset(
    {
        "outputmodalities",
        "outputmodality",
        "output_modality",
        "output_modalities",
        "output",
        "outputs",
        "outputtypes",
        "outputtype",
        "output_type",
        "output_types",
        "supportedoutputs",
        "supported_outputs",
    }
)
MODALITY_METADATA_KEYS = (
    OUTPUT_CAPABILITY_METADATA_KEYS | INPUT_CAPABILITY_METADATA_KEYS
)
CAPABILITY_ALIASES: dict[str, GroqCapability] = {
    "audio_transcription": GroqCapability.SPEECH_TO_TEXT,
    "chat": GroqCapability.TEXT_GENERATION,
    "chat_completion": GroqCapability.TEXT_GENERATION,
    "chat_completions": GroqCapability.TEXT_GENERATION,
    "completion": GroqCapability.TEXT_GENERATION,
    "completions": GroqCapability.TEXT_GENERATION,
    "compound": GroqCapability.COMPOUND,
    "function_calling": GroqCapability.TOOL_CALLING,
    "image": GroqCapability.VISION,
    "image_input": GroqCapability.VISION,
    "image_understanding": GroqCapability.VISION,
    "json_schema": GroqCapability.STRUCTURED_OUTPUTS,
    "multimodal": GroqCapability.VISION,
    "ocr": GroqCapability.VISION,
    "prompt_caching": GroqCapability.PROMPT_CACHING,
    "reasoning": GroqCapability.REASONING,
    "speech": GroqCapability.TEXT_TO_SPEECH,
    "speech_to_text": GroqCapability.SPEECH_TO_TEXT,
    "stt": GroqCapability.SPEECH_TO_TEXT,
    "structured_output": GroqCapability.STRUCTURED_OUTPUTS,
    "structured_outputs": GroqCapability.STRUCTURED_OUTPUTS,
    "text": GroqCapability.TEXT_GENERATION,
    "text_generation": GroqCapability.TEXT_GENERATION,
    "text_to_speech": GroqCapability.TEXT_TO_SPEECH,
    "tool_calling": GroqCapability.TOOL_CALLING,
    "tools": GroqCapability.TOOL_CALLING,
    "transcription": GroqCapability.SPEECH_TO_TEXT,
    "tts": GroqCapability.TEXT_TO_SPEECH,
    "vision": GroqCapability.VISION,
}
# Consume the longest complete alias before falling back to one word.
# Normalize separators first so composite labels and lists agree.
_CAPABILITY_WORDS = re.compile(
    r"(?:^|_)("
    + "|".join(sorted(CAPABILITY_ALIASES, key=len, reverse=True))
    + r"|[^_]+)(?=_|$)"
)
# Speech is an input data type for transcription, not evidence of synthesis.
INPUT_CAPABILITY_ALIASES = {
    key: value for key, value in CAPABILITY_ALIASES.items() if key != "speech"
}
# Within a named task, both text and speech describe the data it handles.
TASK_CAPABILITY_ALIASES = {
    key: value for key, value in INPUT_CAPABILITY_ALIASES.items() if key != "text"
}
VISION_MODEL_MARKERS = frozenset(
    {
        "image",
        "multimodal",
        "omni",
        "vision",
        "vl",
    }
)
VISION_MODEL_PREFIXES = ("qwen/qwen3.6-", "qwen/qwen3.8-")

_MULTIMODAL_CAPABILITIES = frozenset(
    {
        GroqCapability.TEXT_GENERATION,
        GroqCapability.REASONING,
        GroqCapability.VISION,
        GroqCapability.STRUCTURED_OUTPUTS,
        GroqCapability.TOOL_CALLING,
    }
)

BUILT_IN_MODELS: dict[str, GroqModel] = {
    "llama-3.1-8b-instant": GroqModel(
        model_id="llama-3.1-8b-instant",
        context_window=131072,
        max_completion_tokens=131072,
        capabilities=frozenset(
            {
                GroqCapability.TEXT_GENERATION,
                GroqCapability.TOOL_CALLING,
            }
        ),
    ),
    "llama-3.3-70b-versatile": GroqModel(
        model_id="llama-3.3-70b-versatile",
        context_window=131072,
        max_completion_tokens=32768,
        capabilities=frozenset(
            {
                GroqCapability.TEXT_GENERATION,
                GroqCapability.TOOL_CALLING,
            }
        ),
    ),
    "openai/gpt-oss-20b": GroqModel(
        model_id="openai/gpt-oss-20b",
        context_window=131072,
        max_completion_tokens=65536,
        capabilities=frozenset(
            {
                GroqCapability.TEXT_GENERATION,
                GroqCapability.REASONING,
                GroqCapability.STRUCTURED_OUTPUTS,
                GroqCapability.PROMPT_CACHING,
                GroqCapability.TOOL_CALLING,
            }
        ),
    ),
    "openai/gpt-oss-120b": GroqModel(
        model_id="openai/gpt-oss-120b",
        context_window=131072,
        max_completion_tokens=65536,
        capabilities=frozenset(
            {
                GroqCapability.TEXT_GENERATION,
                GroqCapability.REASONING,
                GroqCapability.STRUCTURED_OUTPUTS,
                GroqCapability.PROMPT_CACHING,
                GroqCapability.TOOL_CALLING,
            }
        ),
    ),
    "openai/gpt-oss-safeguard-20b": GroqModel(
        model_id="openai/gpt-oss-safeguard-20b",
        context_window=131072,
        max_completion_tokens=65536,
        capabilities=frozenset(
            {
                GroqCapability.TEXT_GENERATION,
                GroqCapability.REASONING,
                GroqCapability.PROMPT_CACHING,
                GroqCapability.STRUCTURED_OUTPUTS,
                GroqCapability.TOOL_CALLING,
            }
        ),
    ),
    QWEN_VISION_MODEL: GroqModel(
        model_id=QWEN_VISION_MODEL,
        context_window=131072,
        max_completion_tokens=16384,
        capabilities=_MULTIMODAL_CAPABILITIES,
    ),
    MUSE_VISION_MODEL: GroqModel(
        model_id=MUSE_VISION_MODEL,
        context_window=131072,
        max_completion_tokens=131072,
        capabilities=_MULTIMODAL_CAPABILITIES,
    ),
    "qwen/qwen3-32b": GroqModel(
        model_id="qwen/qwen3-32b",
        context_window=131072,
        max_completion_tokens=40960,
        capabilities=frozenset(
            {
                GroqCapability.TEXT_GENERATION,
                GroqCapability.REASONING,
                GroqCapability.TOOL_CALLING,
            }
        ),
    ),
    "groq/compound": GroqModel(
        model_id="groq/compound",
        context_window=131072,
        max_completion_tokens=8192,
        capabilities=frozenset(
            {
                GroqCapability.TEXT_GENERATION,
                GroqCapability.COMPOUND,
            }
        ),
    ),
    "groq/compound-mini": GroqModel(
        model_id="groq/compound-mini",
        context_window=131072,
        max_completion_tokens=8192,
        capabilities=frozenset(
            {
                GroqCapability.TEXT_GENERATION,
                GroqCapability.COMPOUND,
            }
        ),
    ),
    "meta-llama/llama-4-scout-17b-16e-instruct": GroqModel(
        model_id="meta-llama/llama-4-scout-17b-16e-instruct",
        context_window=131072,
        max_completion_tokens=8192,
        capabilities=frozenset(
            {
                GroqCapability.TEXT_GENERATION,
                GroqCapability.VISION,
                GroqCapability.STRUCTURED_OUTPUTS,
                GroqCapability.TOOL_CALLING,
            }
        ),
    ),
    "qwen/qwen3.6-27b": GroqModel(
        model_id="qwen/qwen3.6-27b",
        context_window=131072,
        max_completion_tokens=8192,
        capabilities=frozenset(
            {
                GroqCapability.TEXT_GENERATION,
                GroqCapability.VISION,
                GroqCapability.STRUCTURED_OUTPUTS,
                GroqCapability.TOOL_CALLING,
            }
        ),
    ),
    "meta-llama/llama-4-maverick-17b-128e-instruct": GroqModel(
        model_id="meta-llama/llama-4-maverick-17b-128e-instruct",
        context_window=131072,
        max_completion_tokens=8192,
        capabilities=frozenset(
            {
                GroqCapability.TEXT_GENERATION,
                GroqCapability.VISION,
                GroqCapability.TOOL_CALLING,
            }
        ),
    ),
    "whisper-large-v3": GroqModel(
        model_id="whisper-large-v3",
        capabilities=frozenset({GroqCapability.SPEECH_TO_TEXT}),
    ),
    "whisper-large-v3-turbo": GroqModel(
        model_id="whisper-large-v3-turbo",
        capabilities=frozenset({GroqCapability.SPEECH_TO_TEXT}),
    ),
    "canopylabs/orpheus-v1-english": GroqModel(
        model_id="canopylabs/orpheus-v1-english",
        context_window=4000,
        max_completion_tokens=50000,
        capabilities=frozenset({GroqCapability.TEXT_TO_SPEECH}),
    ),
    "canopylabs/orpheus-arabic-saudi": GroqModel(
        model_id="canopylabs/orpheus-arabic-saudi",
        context_window=4000,
        max_completion_tokens=50000,
        capabilities=frozenset({GroqCapability.TEXT_TO_SPEECH}),
    ),
}

FEATURE_CAPABILITIES: dict[GroqFeature, frozenset[GroqCapability]] = {
    GroqFeature.TEXT_GENERATION: frozenset({GroqCapability.TEXT_GENERATION}),
    GroqFeature.SPEECH_TO_TEXT: frozenset({GroqCapability.SPEECH_TO_TEXT}),
    GroqFeature.TEXT_TO_SPEECH: frozenset({GroqCapability.TEXT_TO_SPEECH}),
    GroqFeature.VISION: frozenset({GroqCapability.VISION}),
    GroqFeature.OCR: frozenset({GroqCapability.VISION}),
    GroqFeature.REASONING: frozenset({GroqCapability.REASONING}),
    GroqFeature.STRUCTURED_OUTPUTS: frozenset({GroqCapability.STRUCTURED_OUTPUTS}),
    GroqFeature.PROMPT_CACHING: frozenset({GroqCapability.PROMPT_CACHING}),
}


def _normalized_capability_token(value: str) -> str:
    """Return a normalized token for capability matching."""
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def _capability_tokens(label: str) -> list[str]:
    """Split a provider label while keeping compound aliases intact."""
    return _CAPABILITY_WORDS.findall(_normalized_capability_token(label))


def _is_alias_list(label: str, aliases: dict[str, GroqCapability]) -> bool:
    """Require the whole label to name capabilities, excluding incidental prose."""
    tokens = _capability_tokens(label)
    return bool(tokens) and all(token in aliases for token in tokens)


def _metadata_value_is_enabled(value: Any) -> bool:
    """Return whether a metadata value indicates support."""
    if value is False or value is None:
        return False
    if isinstance(value, str):
        return _normalized_capability_token(value) not in {
            "false",
            "no",
            "none",
            "unsupported",
        }
    if isinstance(value, dict):
        for key in METADATA_SUPPORT_FLAGS:
            if key in value:
                return _metadata_value_is_enabled(value[key])
        return any(_metadata_value_is_enabled(item) for item in value.values())
    if isinstance(value, list | tuple | set):
        return any(_metadata_value_is_enabled(item) for item in value)
    return bool(value)


def _modality_capabilities(key: str, value: Any) -> set[GroqCapability]:
    """A text input or output describes data, not a chat endpoint."""
    capabilities = _capabilities_from_metadata_value(value, modality=key)
    if key in OUTPUT_CAPABILITY_METADATA_KEYS:
        # Filter after recursion so even nested output descriptors are covered.
        capabilities.discard(GroqCapability.VISION)
    capabilities.discard(GroqCapability.TEXT_GENERATION)
    return capabilities


def _capabilities_from_metadata_value(
    value: Any, *, modality: str | None = None, within_task: bool = False
) -> set[GroqCapability]:
    """Return capabilities parsed from a model metadata value."""
    if isinstance(value, dict):
        # Read task identities before their sibling type descriptors,
        # regardless of the order of fields in the provider response.
        if not _metadata_value_is_enabled(value):
            return set()
        within_task = within_task or any(
            _is_alias_list(label, TASK_CAPABILITY_ALIASES)
            for field, label in value.items()
            if isinstance(label, str)
            and _normalized_capability_token(str(field)) in CAPABILITY_DESCRIPTOR_KEYS
        )
    if within_task:
        aliases = TASK_CAPABILITY_ALIASES
    elif modality in INPUT_CAPABILITY_METADATA_KEYS:
        aliases = INPUT_CAPABILITY_ALIASES
    else:
        aliases = CAPABILITY_ALIASES
    capabilities: set[GroqCapability] = set()
    if isinstance(value, str):
        for token in _capability_tokens(value):
            if capability := aliases.get(token):
                capabilities.add(capability)
            elif "vision" in token or "image" in token:
                capabilities.add(GroqCapability.VISION)
        return capabilities
    if isinstance(value, list | tuple | set):
        for item in value:
            capabilities.update(
                _capabilities_from_metadata_value(
                    item, modality=modality, within_task=within_task
                )
            )
        return capabilities
    if isinstance(value, dict):
        for key, item in value.items():
            if not _metadata_value_is_enabled(item):
                continue
            token = _normalized_capability_token(str(key))
            if token in MODALITY_METADATA_KEYS:
                # Generic descriptors inherit the enclosing input/output direction.
                if modality and token in GENERIC_MODALITY_KEYS:
                    token = modality
                capabilities.update(_modality_capabilities(token, item))
                continue
            if key_capability := aliases.get(token):
                capabilities.add(key_capability)
                # Preserve explicit subfeatures but treat bare speech and
                # text as data types throughout the task's descriptors.
                capabilities.update(
                    _capabilities_from_metadata_value(
                        item, modality=modality, within_task=True
                    )
                )
            elif token not in DESCRIPTIVE_METADATA_KEYS and (
                item is True
                or token in CAPABILITY_DESCRIPTOR_KEYS
                or isinstance(item, dict | list | tuple | set)
                or isinstance(item, str)
                and _is_alias_list(item, aliases)
            ):
                # Providers group flags and lists under arbitrary labels.
                # Retain the enclosing direction through every such group.
                capabilities.update(
                    _capabilities_from_metadata_value(
                        str(key) if item is True else item,
                        modality=modality,
                        within_task=within_task
                        and token not in CAPABILITY_METADATA_KEYS,
                    )
                )
        return capabilities
    return capabilities


def capabilities_from_api_metadata(data: dict[str, Any]) -> frozenset[GroqCapability]:
    """Return capabilities explicitly advertised by a Groq model payload."""
    capabilities: set[GroqCapability] = set()
    for key, value in data.items():
        token = _normalized_capability_token(key)
        if token in MODALITY_METADATA_KEYS:
            capabilities.update(_modality_capabilities(token, value))
        elif token in CAPABILITY_METADATA_KEYS:
            capabilities.update(_capabilities_from_metadata_value(value))
    return frozenset(capabilities)


def _model_id_tokens(model_id: str) -> set[str]:
    """Return normalized model id tokens."""
    return {
        token
        for token in (
            _normalized_capability_token(part)
            for part in re.split(r"[/_.:-]+", model_id)
        )
        if token
    }


def _is_known_vision_model_id(model_id: str) -> bool:
    """Return whether a sparse model id is known to represent vision input."""
    model = model_id.lower()
    return (
        "llama-4" in model
        or model.startswith(VISION_MODEL_PREFIXES)
        or bool(VISION_MODEL_MARKERS & _model_id_tokens(model))
    )


@lru_cache(maxsize=512)
def infer_capabilities(model_id: str) -> frozenset[GroqCapability]:
    """Infer capabilities for discovered models when Groq metadata is sparse."""
    if model_id in BUILT_IN_MODELS:
        return BUILT_IN_MODELS[model_id].capabilities

    model = model_id.lower()
    capabilities: set[GroqCapability] = set()
    # Groq's /models endpoint is OpenAI-compatible and may not include feature
    # metadata, so discovered models get conservative capability guesses by id.
    if "whisper" in model:
        capabilities.add(GroqCapability.SPEECH_TO_TEXT)
    elif "orpheus" in model:
        capabilities.add(GroqCapability.TEXT_TO_SPEECH)
    elif "tts" in model or "prompt-guard" in model:
        return frozenset()
    else:
        capabilities.add(GroqCapability.TEXT_GENERATION)

    if _is_known_vision_model_id(model_id):
        capabilities.add(GroqCapability.VISION)
    if model_id in REASONING_MODELS:
        capabilities.add(GroqCapability.REASONING)
    if model.startswith("groq/compound"):
        capabilities.add(GroqCapability.COMPOUND)
    if model_id in PROMPT_CACHING_MODELS:
        capabilities.add(GroqCapability.PROMPT_CACHING)
    if model_id in STRUCTURED_OUTPUTS_MODELS:
        capabilities.add(GroqCapability.STRUCTURED_OUTPUTS)
    return frozenset(capabilities)


def model_from_api(
    data: dict[str, Any], *, catalogue_row: dict[str, Any] | None = None
) -> GroqModel:
    """Build GroqModel metadata from the OpenAI-compatible /models response."""
    model_id = str(data.get("id") or data.get("name") or "")
    built_in = BUILT_IN_MODELS.get(model_id)
    # Either endpoint can be sparse. Combine explicit evidence before
    # inferring defaults so a limits-only row cannot restore a chat guess.
    advertised = capabilities_from_api_metadata(data)
    if catalogue_row:
        advertised |= capabilities_from_api_metadata(catalogue_row)
    inferred = infer_capabilities(model_id)
    if built_in is None and advertised & {
        GroqCapability.SPEECH_TO_TEXT,
        GroqCapability.TEXT_TO_SPEECH,
    }:
        # For unfamiliar speech model IDs, discard the default chat guess.
        inferred = inferred.difference({GroqCapability.TEXT_GENERATION})
    capabilities = inferred | advertised
    return GroqModel(
        model_id=model_id,
        active=bool(data.get("active", True)),
        owned_by=data.get("owned_by"),
        context_window=data.get(
            "context_window",
            built_in.context_window if built_in else None,
        ),
        max_completion_tokens=data.get(
            "max_completion_tokens",
            built_in.max_completion_tokens if built_in else None,
        ),
        capabilities=capabilities,
    )


class GroqModelRegistry:
    """Capability-aware registry for built-in and discovered Groq models."""

    def __init__(
        self,
        models: Iterable[GroqModel] | None = None,
        *,
        include_built_ins: bool = True,
    ) -> None:
        self._allow_missing_inference = include_built_ins
        self._models: dict[str, GroqModel] = {}
        if include_built_ins:
            self.update(
                BUILT_IN_MODELS[key]
                for key in (*TEXT_MODELS, *VISION_MODELS, *STT_MODELS, *MODELS)
            )
        if models:
            self.update(models)

    @property
    def is_discovered(self) -> bool:
        """Return whether the registry reflects a successful account lookup."""
        return not self._allow_missing_inference

    @property
    def models(self) -> dict[str, GroqModel]:
        """Return registered models by id."""
        return self._models

    def preserve_selection(
        self, model_id: str, feature: GroqFeature, saved: set[GroqCapability]
    ) -> None:
        """Keep an existing service selectable when discovery metadata is offline."""
        model = model_from_api({"id": model_id})
        capabilities = model.capabilities | FEATURE_CAPABILITIES[feature] | saved
        self.update([replace(model, capabilities=capabilities)])

    def replace_discovered(self, models: Iterable[GroqModel]) -> None:
        """Refresh the catalogue shared by actions and already loaded entities."""
        discovered = GroqModelRegistry(models, include_built_ins=False)
        self._models = discovered.models
        self._allow_missing_inference = False

    def is_retired(self, model_id: str) -> bool:
        """Respect enterprise access and ignore failed discovery."""
        listed = self.get(model_id)
        return (
            self.is_discovered
            and model_id in RETIRED_MODELS
            and (listed is None or not listed.active)
        )

    def update(self, models: Iterable[GroqModel]) -> None:
        """Merge discovered models into the registry."""
        for model in models:
            if model.model_id and model.model_id not in COMPOUND_MODELS:
                self._models[model.model_id] = model

    def get(self, model_id: str) -> GroqModel | None:
        """Return model metadata by id."""
        return self._models.get(model_id)

    def completion_token_limit(self, model_id: str) -> int | None:
        """Return the safest known generated-token upper bound for a model."""
        model = self._models.get(model_id) or BUILT_IN_MODELS.get(model_id)
        return model.completion_token_limit if model is not None else None

    def context_window(self, model_id: str) -> int | None:
        """Return the known context-window upper bound for a model."""
        model = self._models.get(model_id) or BUILT_IN_MODELS.get(model_id)
        return model.context_window if model is not None else None

    def models_for_feature(self, feature: GroqFeature) -> list[GroqModel]:
        """Return active models known to support a feature."""
        required = FEATURE_CAPABILITIES[feature]
        if not required:
            return list(self._models.values())
        return sorted(
            (
                model
                for model in self._models.values()
                if model.active and required.issubset(model.capabilities)
            ),
            key=lambda item: item.model_id,
        )

    def all_models(self) -> list[GroqModel]:
        """Return all registered models sorted by id."""
        return sorted(self._models.values(), key=lambda item: item.model_id)

    def supports(
        self,
        model_id: str,
        feature_or_capability: GroqFeature | GroqCapability,
    ) -> bool:
        """Return whether a model supports a feature or direct capability."""
        if isinstance(feature_or_capability, GroqCapability):
            required = frozenset({feature_or_capability})
        else:
            required = FEATURE_CAPABILITIES[feature_or_capability]
        if not required:
            return True
        model = self._models.get(model_id)
        if model is None:
            if not self._allow_missing_inference:
                return False
            return required.issubset(infer_capabilities(model_id))
        return model.active and required.issubset(model.capabilities)
