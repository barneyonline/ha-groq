"""Helpers for Groq config subentry data."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er

from .const import (
    CONF_MODEL,
    CONF_SERVICE_TYPE,
    CONF_SUBENTRY_ID,
    CONF_URL,
    CONF_VOICE,
    DOMAIN,
    FEATURE_IMAGE_RECOGNITION,
    FEATURE_TEXT_GENERATION,
    FEATURE_TEXT_TO_SPEECH,
    UNIQUE_ID,
    enabled_features_from_entry,
)
from .entity import TEXT_ENTITY_SUFFIXES, service_entity_unique_id
from .types import GroqConfigEntry

LEGACY_SERVICE_ID = "legacy_service_id"


def has_legacy_tts_config(entry: GroqConfigEntry) -> bool:
    """Check for the settings required by the flat account TTS entity."""
    return all(entry.data.get(key) for key in (CONF_URL, CONF_MODEL, CONF_VOICE))


def legacy_tts_active(entry: GroqConfigEntry) -> bool:
    """Only enable flat TTS when no named speech service replaces it."""
    return (
        has_legacy_tts_config(entry)
        and FEATURE_TEXT_TO_SPEECH in enabled_features_from_entry(entry)
        and not service_data_for_type(entry, FEATURE_TEXT_TO_SPEECH)
    )


def legacy_tts_unique_id(entry: GroqConfigEntry) -> str:
    """Keep the account-based identifier used by flat TTS installations."""
    return str(
        getattr(entry, "unique_id", None)
        or entry.data.get(UNIQUE_ID)
        or f"{entry.data.get(CONF_URL)}_{entry.data.get(CONF_MODEL)}"
    )


def service_data_by_type(
    entry: GroqConfigEntry,
    *,
    preserve_legacy_ids: bool = False,
) -> dict[str, tuple[dict[str, Any], ...]]:
    """Return configured subentry data grouped by Groq service type."""
    services: dict[str, list[dict[str, Any]]] = {}
    for subentry in (getattr(entry, "subentries", None) or {}).values():
        data = dict(getattr(subentry, "data", {}))
        service_type = data.get(CONF_SERVICE_TYPE)
        if not service_type:
            continue
        subentry_id = getattr(subentry, "subentry_id", None)
        data[CONF_SUBENTRY_ID] = subentry_id
        # Keep aliases for old automations and original nulls for repairs.
        # Only physical IDs can safely key per-service usage and cache data.
        if preserve_legacy_ids:
            data.setdefault(UNIQUE_ID, subentry_id)
        else:
            data[LEGACY_SERVICE_ID] = data.get(UNIQUE_ID)
            data[UNIQUE_ID] = subentry_id or data.get(UNIQUE_ID)
        services.setdefault(service_type, []).append(data)
    return {
        service_type: tuple(service_data)
        for service_type, service_data in services.items()
    }


def service_data_for_type(
    entry: GroqConfigEntry,
    service_type: str,
) -> list[dict[str, Any]]:
    """Return configured subentry data for a single Groq service type."""
    return [dict(data) for data in service_data_by_type(entry).get(service_type, ())]


def _ordered_moves(
    moves: dict[str, str], occupied: Callable[[str], bool]
) -> Iterator[tuple[str, str]]:
    """Free destinations first and leave unrelated registry owners untouched."""
    while moves:
        for source, target in moves.items():
            if target not in moves:
                del moves[source]
                if not occupied(target):
                    yield source, target
                break
        else:
            # A cycle of aliases needs one temporary identifier to allow a swap.
            source, target = moves.popitem()
            temporary = uuid4().hex
            moves[temporary] = target
            yield source, temporary


@callback
def async_migrate_service_ids(
    hass: HomeAssistant, entry: GroqConfigEntry, sensor_keys: frozenset[str]
) -> None:
    """Keep registered devices and entity IDs when moving to physical IDs."""
    text_ids: dict[str, str] = {}
    sensor_ids: dict[str, str] = {}
    for owner, service in (getattr(entry, "subentries", None) or {}).items():
        if service.data.get(CONF_SERVICE_TYPE) not in (
            FEATURE_TEXT_GENERATION,
            FEATURE_IMAGE_RECOGNITION,
        ):
            continue
        # Sensors used a stored empty string literally. Assist and AI Task
        # used the account identifier for both blank and null service IDs.
        previous_id = service.data.get(UNIQUE_ID, owner)
        if previous_id == owner:
            continue
        if previous_id is not None:
            sensor_ids[owner] = str(previous_id)
        if service.data.get(CONF_SERVICE_TYPE) == FEATURE_TEXT_GENERATION:
            text_ids[owner] = str(previous_id or entry.unique_id or entry.entry_id)
    if not text_ids and not sensor_ids:
        return

    devices = dr.async_get(hass)

    def device_for(identifier: str) -> dr.DeviceEntry | None:
        return devices.async_get_device_by_identifier(
            (DOMAIN, identifier), entry.entry_id
        )

    # A blank legacy ID could create distinct Assist and sensor devices.
    # Prefer the Assist record if both exist, otherwise keep the sensor's.
    device_sources: dict[str, str] = {}
    for candidates in (sensor_ids, text_ids):
        for owner, device_id in candidates.items():
            device = device_for(device_id)
            if device is not None and device.config_subentry_id == owner:
                device_sources[owner] = device_id
    device_moves = {previous: owner for owner, previous in device_sources.items()}
    for source, target in _ordered_moves(
        device_moves, lambda key: device_for(key) is not None
    ):
        current = device_for(source)
        assert current is not None
        devices.async_update_device(
            current.id,
            new_identifiers=(current.identifiers - {(DOMAIN, source)})
            | {(DOMAIN, target)},
        )

    registry = er.async_get(hass)
    entity_moves: dict[str, dict[str, str]] = {}
    for entity in er.async_entries_for_config_entry(registry, entry.entry_id):
        subentry_id = entity.config_subentry_id
        if entity.platform != DOMAIN or subentry_id is None:
            continue
        key = None
        if entity.domain == "sensor":
            previous = sensor_ids.get(subentry_id)
            if previous is None:
                continue
            # Historical registry entries can lack translation metadata.
            key = entity.unique_id.removeprefix(f"{previous}_")
            if key not in sensor_keys:
                continue
        elif entity.domain in TEXT_ENTITY_SUFFIXES:
            previous = text_ids.get(subentry_id)
            if previous is None:
                continue
        else:
            continue
        if entity.unique_id != service_entity_unique_id(
            previous, entity.domain, sensor_key=key
        ):
            continue
        new_id = service_entity_unique_id(subentry_id, entity.domain, sensor_key=key)
        entity_moves.setdefault(entity.domain, {})[entity.unique_id] = new_id

    for domain, moves in entity_moves.items():

        def occupied(key: str, domain: str = domain) -> bool:
            return registry.async_get_entity_id(domain, DOMAIN, key) is not None

        for source, target in _ordered_moves(moves, occupied):
            entity_id = registry.async_get_entity_id(domain, DOMAIN, source)
            assert entity_id is not None
            registry.async_update_entity(entity_id, new_unique_id=target)


@dataclass(slots=True)
class ServiceRegistration:
    """Device and entity identities assigned to a single service during setup."""

    identifier: str
    owner: str | None
    targets: list[tuple[str, str]]

    @callback
    def async_has_conflict(self, hass: HomeAssistant, entry: GroqConfigEntry) -> bool:
        """Check whether registration would move another service's device or entity."""
        device = dr.async_get(hass).async_get_device_by_identifier(
            (DOMAIN, self.identifier), entry.entry_id
        )
        if device is not None and device.config_subentry_id != self.owner:
            return True

        # Entity unique IDs are global to the platform, unlike device identifiers.
        registry = er.async_get(hass)
        for domain, unique_id in self.targets:
            if not (
                entity_id := registry.async_get_entity_id(domain, DOMAIN, unique_id)
            ):
                continue
            entity = registry.async_get(entity_id)
            assert entity is not None
            if (
                entity.config_entry_id != entry.entry_id
                or entity.config_subentry_id != self.owner
            ):
                return True
        return False
