"""Shared entity helpers for Groq services."""

from __future__ import annotations

from homeassistant.helpers.device_registry import DeviceEntryType, DeviceInfo

from .const import DOMAIN

TEXT_ENTITY_SUFFIXES = {"conversation": "assist", "ai_task": "ai_task"}


def service_entity_unique_id(
    service_id: str, domain: str, *, sensor_key: str | None = None
) -> str:
    """Build the registry unique ID for a Groq service entity."""
    if domain == "tts":
        return service_id
    suffix = sensor_key or TEXT_ENTITY_SUFFIXES.get(domain, domain)
    return f"{service_id}_{suffix}"


def service_device_info(unique_id: str, model: str, name: str) -> DeviceInfo:
    """Return registry information for a Groq cloud service."""
    return DeviceInfo(
        entry_type=DeviceEntryType.SERVICE,
        identifiers={(DOMAIN, unique_id)},
        manufacturer="Groq",
        model=model,
        name=name,
    )
