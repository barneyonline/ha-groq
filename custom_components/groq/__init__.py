"""Custom integration for Groq."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from typing import Any

import homeassistant.helpers.config_validation as cv
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import (
    ConfigEntryAuthFailed,
    ConfigEntryError,
    ConfigEntryNotReady,
)
from homeassistant.util import dt as dt_util
from homeassistant.util.hass_dict import HassKey

from .api import async_preload_clientsession_helper
from .const import CONF_SUBENTRY_ID, DOMAIN, UNIQUE_ID
from .entity import service_entity_unique_id
from .feature_registry import FEATURE_DESCRIPTORS
from .repairs import async_reconcile_entry_issues, async_reconcile_startup_issues
from .runtime import (
    SETUP_STATS,
    GroqRuntimeData,
    SetupStats,
    async_hydrate_runtime_model_registry,
    build_runtime,
)
from .sensor import SENSOR_KEYS
from .subentries import (
    ServiceRegistration,
    async_migrate_service_ids,
)
from .types import GroqConfigEntry

CONFIG_SCHEMA = cv.empty_config_schema(DOMAIN)
_PENDING_ENTITIES: HassKey[set[tuple[str, str]]] = HassKey("groq_pending_entities")


async def async_setup(hass: HomeAssistant, config: dict[str, Any]) -> bool:
    """Set up Groq integration-level actions."""
    from .services import async_register_services

    async_reconcile_startup_issues(hass)
    await async_register_services(hass)
    return True


async def async_setup_entry(hass: HomeAssistant, entry: GroqConfigEntry) -> None:
    """Set up entities."""
    stats = hass.data.setdefault(SETUP_STATS, {}).setdefault(
        entry.entry_id, SetupStats()
    )
    stats.attempts += 1
    stats.last_started_utc = dt_util.utcnow().isoformat()
    await async_preload_clientsession_helper(hass)
    runtime = build_runtime(hass, entry)
    entry.async_on_unload(
        entry.add_update_listener(partial(_async_update_listener, runtime))
    )
    try:
        await async_hydrate_runtime_model_registry(entry, runtime, raise_not_ready=True)
    except ConfigEntryAuthFailed as err:
        if runtime.client.can_update_repairs:
            raise
        raise ConfigEntryNotReady("Groq configuration changed during setup") from err
    if not runtime.client.can_update_repairs:
        raise ConfigEntryNotReady("Groq configuration changed during setup")
    with _reserve_service_ids(hass, entry, runtime):
        entry.runtime_data = runtime
        async_reconcile_entry_issues(hass, entry, model_registry=runtime.model_registry)

        from .services import async_update_service_descriptions

        await async_update_service_descriptions(hass)
        # The legacy flat TTS platform can also be enabled without any subentries.
        await hass.config_entries.async_forward_entry_setups(
            entry, runtime.feature_registry.enabled_platforms()
        )
    stats.completed += 1


def _registry_conflict() -> ConfigEntryError:
    """Return the same repair guidance for pending and existing ID conflicts."""
    return ConfigEntryError(
        translation_domain=DOMAIN, translation_key="registry_conflict"
    )


@contextmanager
def _reserve_service_ids(
    hass: HomeAssistant, entry: GroqConfigEntry, runtime: GroqRuntimeData
) -> Iterator[None]:
    """Reserve entity IDs across concurrent setups until HA registers them."""
    pending = hass.data.setdefault(_PENDING_ENTITIES, set())
    registrations: dict[str, ServiceRegistration] = {}

    def add_registration(registration: ServiceRegistration) -> None:
        if registration.identifier in registrations or not pending.isdisjoint(
            registration.targets
        ):
            raise _registry_conflict()
        registrations[registration.identifier] = registration

    if legacy_id := runtime.legacy_tts_id:
        add_registration(
            ServiceRegistration(
                legacy_id, None, [("tts", service_entity_unique_id(legacy_id, "tts"))]
            )
        )

    for feature, descriptor in FEATURE_DESCRIPTORS.items():
        for service in runtime.services_by_type.get(feature, ()):
            if not (owner := service.get(CONF_SUBENTRY_ID)):
                continue
            targets: list[tuple[str, str]] = []
            for domain in descriptor.platforms:
                if domain == "sensor":
                    targets.extend(
                        (
                            domain,
                            service_entity_unique_id(owner, domain, sensor_key=key),
                        )
                        for key in SENSOR_KEYS
                    )
                elif domain != "ai_task" or runtime.supports_ai_task(entry, service):
                    targets.append((domain, service_entity_unique_id(owner, domain)))
            add_registration(ServiceRegistration(owner, owner, targets))

    async_migrate_service_ids(hass, entry, SENSOR_KEYS)
    reserved: set[tuple[str, str]] = set()
    for registration in registrations.values():
        if registration.async_has_conflict(hass, entry):
            raise _registry_conflict()
        reserved.update(registration.targets)
    pending.update(reserved)
    try:
        yield
    finally:
        pending.difference_update(reserved)


async def _async_update_listener(
    runtime: GroqRuntimeData, hass: HomeAssistant, entry: GroqConfigEntry
) -> None:
    """Reload Groq when account options or service subentries change."""
    if runtime.configuration_is_current():
        # Discovery publishes labels after reserving IDs. Before then, the
        # new title will be picked up by setup itself.
        if getattr(entry, "runtime_data", None) is runtime:
            from .services import async_update_service_descriptions

            await async_update_service_descriptions(hass)
        return
    async_reconcile_entry_issues(hass, entry)
    await hass.config_entries.async_reload(entry.entry_id)


async def async_unload_entry(hass: HomeAssistant, entry: GroqConfigEntry) -> None:
    """Unload a config entry."""
    runtime = getattr(entry, "runtime_data", None)
    platforms = runtime.feature_registry.enabled_platforms() if runtime else []
    await hass.config_entries.async_unload_platforms_or_raise(entry, platforms)
    if runtime is not None:
        runtime.prompt_cache.close()
        await runtime.client.async_shutdown()
    from .services import async_update_service_descriptions

    await async_update_service_descriptions(
        hass,
        exclude_entry_id=entry.entry_id,
    )


async def async_migrate_entry(hass: HomeAssistant, entry: GroqConfigEntry) -> None:
    """Migrate legacy stable IDs using Home Assistant's immutable data mappings."""
    if (version := getattr(entry, "version", 1)) > 1:
        raise ConfigEntryError(
            f"This Groq configuration uses version {version}, but the installed "
            "integration supports up to version 1. Update the Groq integration "
            "to a version that supports this configuration.",
            translation_domain=DOMAIN,
            translation_key="unsupported_config_version",
            translation_placeholders={
                "version": str(version),
                "supported_version": "1",
            },
        )
    if getattr(entry, "minor_version", 1) >= 2:
        return
    updates: dict[str, Any] = {"minor_version": 2}
    if not entry.unique_id and UNIQUE_ID in entry.data:
        data = dict(entry.data)
        updates["unique_id"] = data.pop(UNIQUE_ID)
        updates["data"] = data
    hass.config_entries.async_update_entry(entry, **updates)


async def async_remove_entry(hass: HomeAssistant, entry: GroqConfigEntry) -> None:
    """Remove persistent issues owned by a deleted account."""
    hass.data.get(SETUP_STATS, {}).pop(entry.entry_id, None)
    async_reconcile_entry_issues(hass, entry, remove_entry=True)
