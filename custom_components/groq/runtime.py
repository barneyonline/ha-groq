"""Runtime data helpers for Groq config entries."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from weakref import WeakValueDictionary

from homeassistant.config_entries import ConfigEntryState
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ConfigEntryAuthFailed, ConfigEntryNotReady
from homeassistant.util.hass_dict import HassKey

from .api import GroqApiClient, normalize_base_url
from .audio_files import AudioResourceBudget
from .const import (
    CONF_API_KEY,
    CONF_BASE_URL,
    CONF_CACHE_SIZE,
    CONF_ENABLED_FEATURES,
    CONF_INCLUDE_REASONING,
    CONF_REASONING_EFFORT,
    CONF_REASONING_FORMAT,
    CONF_STRUCTURED_OUTPUTS,
    CONF_URL,
    DEFAULT_CACHE_SIZE,
    FEATURE_IMAGE_RECOGNITION,
    FEATURE_TEXT_GENERATION,
    entry_value,
    enabled_features_from_entry,
)
from .errors import GroqApiError, GroqResponseError
from .feature_registry import (
    GroqFeature,
    GroqFeatureRegistry,
    enabled_features_from_options,
)
from .model_registry import GroqModelRegistry
from .prompt_cache import GroqPromptCache
from .rate_limit import GroqRateLimiter
from .subentries import (
    legacy_tts_active,
    legacy_tts_unique_id,
    service_data_by_type,
)
from .text_generation import service_model, service_prompt_caching
from .tool_admission import ToolCallSlots
from .types import GroqConfigEntry

SETUP_MODELS_TIMEOUT = 8

CONF_PROMPT_CACHE_SIZE = "prompt_cache_size"
CONF_PROMPT_CACHE_TTL = "prompt_cache_ttl"

_LOGGER = logging.getLogger(__name__)
_AUDIO_RESOURCE_BUDGETS: HassKey[dict[str, AudioResourceBudget]] = HassKey(
    "groq_audio_resource_budgets"
)
_TOOL_SLOTS: HassKey[WeakValueDictionary[str, ToolCallSlots]] = HassKey(
    "groq_tool_slots"
)


def _start_runtime_reauth(hass: HomeAssistant, entry: GroqConfigEntry) -> None:
    """Start reauthentication only for an entry that finished setup."""
    if getattr(entry, "state", None) != ConfigEntryState.LOADED:
        return
    entry.async_start_reauth(hass)


@dataclass(slots=True)
class SetupStats:
    """Account setup totals for the current Home Assistant process."""

    attempts: int = 0
    completed: int = 0
    last_started_utc: str = ""


SETUP_STATS: HassKey[dict[str, SetupStats]] = HassKey("groq_setup_stats")


@dataclass(slots=True)
class GroqRuntimeData:
    """Shared runtime objects for one Groq config entry."""

    client: GroqApiClient
    configuration_is_current: Callable[[], bool]
    model_registry: GroqModelRegistry
    feature_registry: GroqFeatureRegistry
    rate_limiter: GroqRateLimiter
    prompt_cache: GroqPromptCache
    services_by_type: dict[str, tuple[dict[str, Any], ...]]
    legacy_tts_id: str | None

    def supports_ai_task(self, entry: GroqConfigEntry, service: dict[str, Any]) -> bool:
        """Use the same model eligibility for reservations and registration."""
        return self.model_registry.supports(
            service_model(entry, service), GroqFeature.TEXT_GENERATION
        )


def build_runtime(hass: HomeAssistant, entry: GroqConfigEntry) -> GroqRuntimeData:
    """Create runtime data for a config entry."""
    base_url = entry_value(
        entry,
        CONF_BASE_URL,
        normalize_base_url(entry_value(entry, CONF_URL)),
    )
    cache_size = int(
        entry_value(
            entry,
            CONF_PROMPT_CACHE_SIZE,
            entry_value(entry, CONF_CACHE_SIZE, DEFAULT_CACHE_SIZE),
        )
    )
    cache_ttl = entry_value(entry, CONF_PROMPT_CACHE_TTL, 300)

    configured_features = entry.options.get(
        CONF_ENABLED_FEATURES,
        entry.data.get(CONF_ENABLED_FEATURES),
    )
    enabled_features = set(
        enabled_features_from_options({CONF_ENABLED_FEATURES: configured_features})
        if configured_features is not None
        else ()
    )
    enabled_features.update(
        GroqFeature(feature) for feature in enabled_features_from_entry(entry)
    )
    services_by_type = service_data_by_type(entry)
    for service_type, services in services_by_type.items():
        try:
            enabled_features.add(GroqFeature(service_type))
        except ValueError:
            continue
        # Discovery runs after runtime construction. Use the saved opt-in
        # here and check the current model when handling each action.
        if service_type in (FEATURE_TEXT_GENERATION, FEATURE_IMAGE_RECOGNITION) and any(
            service_prompt_caching(entry, data) for data in services
        ):
            enabled_features.add(GroqFeature.PROMPT_CACHING)
        if service_type == FEATURE_TEXT_GENERATION:
            # Text generation sub-options become runtime features only when a
            # configured service actually enables them.
            for data in services:
                if data.get(CONF_STRUCTURED_OUTPUTS):
                    enabled_features.add(GroqFeature.STRUCTURED_OUTPUTS)
                if (
                    data.get(CONF_REASONING_EFFORT)
                    or data.get(CONF_REASONING_FORMAT)
                    or data.get(CONF_INCLUDE_REASONING)
                ):
                    enabled_features.add(GroqFeature.REASONING)

    rate_limiter = GroqRateLimiter()
    # A runtime reload must leave existing directories charged until cleanup.
    budgets = hass.data.setdefault(_AUDIO_RESOURCE_BUDGETS, {})
    audio_resource_budget = budgets.setdefault(entry.entry_id, AudioResourceBudget())
    # A retired client still holds its pool until its active tools finish.
    tool_pools = hass.data.setdefault(_TOOL_SLOTS, WeakValueDictionary())
    tool_slots = tool_pools.setdefault(entry.entry_id, ToolCallSlots())
    original_unique_id = getattr(entry, "unique_id", None)
    original_data, original_options = entry.data, entry.options
    original_subentries = getattr(entry, "subentries", None)
    original_service_data = tuple(
        (subentry, getattr(subentry, "data", None))
        for subentry in (original_subentries or {}).values()
    )

    def configuration_is_current() -> bool:
        # Core marks the entry disabled before awaiting platform unload and
        # replaces configuration mappings before update listeners run.
        return (
            getattr(entry, "disabled_by", None) is None
            and getattr(entry, "unique_id", None) == original_unique_id
            and entry.data is original_data
            and entry.options is original_options
            and getattr(entry, "subentries", None) is original_subentries
            and all(
                getattr(subentry, "data", None) is data
                for subentry, data in original_service_data
            )
        )

    return GroqRuntimeData(
        client=GroqApiClient(
            hass,
            api_key=entry_value(entry, CONF_API_KEY),
            entry_id=entry.entry_id,
            base_url=base_url,
            rate_limiter=rate_limiter,
            audio_resource_budget=audio_resource_budget,
            tool_slots=tool_slots,
            auth_failure_callback=lambda: _start_runtime_reauth(hass, entry),
            repair_context_is_current=configuration_is_current,
        ),
        configuration_is_current=configuration_is_current,
        model_registry=GroqModelRegistry(),
        feature_registry=GroqFeatureRegistry(enabled_features),
        rate_limiter=rate_limiter,
        prompt_cache=GroqPromptCache(max_size=cache_size, default_ttl=cache_ttl),
        services_by_type=services_by_type,
        legacy_tts_id=legacy_tts_unique_id(entry) if legacy_tts_active(entry) else None,
    )


async def async_hydrate_runtime_model_registry(
    entry: GroqConfigEntry,
    runtime: GroqRuntimeData,
    *,
    hydrate_details: bool = False,
    raise_not_ready: bool = False,
) -> None:
    """Hydrate runtime model metadata from Groq when credentials are available."""
    if not entry_value(entry, CONF_API_KEY):
        return
    try:
        async with asyncio.timeout(SETUP_MODELS_TIMEOUT if raise_not_ready else None):
            with runtime.client.usage.measure("setup_catalogue"):
                models = await runtime.client.async_list_models(hydrate=hydrate_details)
        runtime.model_registry = GroqModelRegistry(models, include_built_ins=False)
    except ConfigEntryAuthFailed:
        raise
    except (GroqApiError, GroqResponseError, TimeoutError) as err:
        if raise_not_ready:
            raise ConfigEntryNotReady("Could not connect to Groq API") from err
        # Built-in model metadata keeps setup usable when Groq is temporarily
        # unreachable; users can still refresh model data from the integration.
        _LOGGER.debug("Could not hydrate Groq model metadata during setup: %s", err)


async def async_get_runtime(
    hass: HomeAssistant,
    entry: GroqConfigEntry,
) -> GroqRuntimeData:
    """Return typed runtime data for a config entry, creating it if needed."""
    runtime = getattr(entry, "runtime_data", None)
    if isinstance(runtime, GroqRuntimeData):
        return runtime
    runtime = build_runtime(hass, entry)
    entry.runtime_data = runtime
    return runtime
