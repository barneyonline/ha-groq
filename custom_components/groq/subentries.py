"""Helpers for Groq config subentry data."""

from __future__ import annotations

from typing import Any

from .const import (
    CONF_MODEL,
    CONF_SERVICE_TYPE,
    CONF_SUBENTRY_ID,
    CONF_URL,
    CONF_VOICE,
    UNIQUE_ID,
)
from .types import GroqConfigEntry


def has_legacy_tts_config(entry: GroqConfigEntry) -> bool:
    """Check for the settings required by the flat account TTS entity."""
    return all(entry.data.get(key) for key in (CONF_URL, CONF_MODEL, CONF_VOICE))


def speech_entity_data(
    config_entry: GroqConfigEntry, service_type: str
) -> list[dict[str, Any]]:
    """Use physical subentry IDs for speech entities even with legacy service IDs."""
    services = service_data_for_type(config_entry, service_type)
    for service in services:
        identifier = service[CONF_SUBENTRY_ID] or service.get(UNIQUE_ID)
        service[CONF_SUBENTRY_ID] = service[UNIQUE_ID] = identifier
    return services


def service_data_by_type(
    entry: GroqConfigEntry,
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
        data.setdefault(UNIQUE_ID, subentry_id)
        if data.get(UNIQUE_ID) is None:
            data.pop(UNIQUE_ID, None)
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
    return list(service_data_by_type(entry).get(service_type, ()))
