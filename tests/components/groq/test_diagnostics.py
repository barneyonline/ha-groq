from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import ClassVar

from homeassistant.components.diagnostics import async_redact_data
import pytest
from pytest_homeassistant.common import MockConfigEntry

from custom_components.groq.diagnostics import (
    ISSUE_KEYS_TO_REDACT,
    async_get_config_entry_diagnostics,
    async_get_device_diagnostics,
)
from custom_components.groq.runtime import build_runtime
from custom_components.groq.usage import GroqUsage


def test_repair_diagnostics_redaction() -> None:
    """Keep troubleshooting context while masking issue ownership and user values."""
    issue = {
        "translation_placeholders": {"service_name": "Office", "model": "private"},
        "data": {
            "entry_id": "account",
            "service_id": "alias",
            "subentry_id": "owner",
            "model": "private",
            "feature": "vision",
            "reason": "catalogue",
        },
    }
    assert async_redact_data(issue, ISSUE_KEYS_TO_REDACT) == {
        "translation_placeholders": {
            "service_name": "**REDACTED**",
            "model": "**REDACTED**",
        },
        "data": {
            "entry_id": "**REDACTED**",
            "service_id": "**REDACTED**",
            "subentry_id": "**REDACTED**",
            "model": "**REDACTED**",
            "feature": "vision",
            "reason": "catalogue",
        },
    }


class DummyEntry:
    entry_id = "diagnostics"
    data: ClassVar[dict[str, object]] = {
        "api_key": "secret-key",
        "url": "https://user:secret@example.test/openai/v1/audio/speech",
        "base_url": "https://token@example.test/openai/v1",
        "model": "canopylabs/orpheus-v1-english",
        "voice": "autumn",
        "response_format": "wav",
        "vocal_directions": "friendly",
    }
    options: ClassVar[dict[str, object]] = {
        "api_key": "option-secret",
        "url": "https://option-secret@example.test/openai/v1/audio/speech",
        "base_url": "https://option-token@example.test/openai/v1",
        "enabled_features": ["text_to_speech", "image_recognition"],
        "voice": "troy",
        "normalize_audio": True,
        "enable_long_tts": True,
        "cache_size": 64,
        "protect_free_tier": False,
    }


@pytest.mark.asyncio
async def test_config_entry_diagnostics_redacts_api_keys(hass) -> None:
    diagnostics = await async_get_config_entry_diagnostics(hass, DummyEntry())

    assert diagnostics["entry_data"]["api_key"] == "**REDACTED**"
    assert diagnostics["options"]["api_key"] == "**REDACTED**"
    assert diagnostics["entry_data"]["url"] == "**REDACTED**"
    assert diagnostics["entry_data"]["base_url"] == "**REDACTED**"
    assert diagnostics["options"]["url"] == "**REDACTED**"
    assert diagnostics["options"]["base_url"] == "**REDACTED**"
    assert diagnostics["summary"] == {
        "enabled_features": ["text_to_speech", "image_recognition"],
        "available_features": [
            "text_generation",
            "speech_to_text",
            "text_to_speech",
            "image_recognition",
        ],
        "text_to_speech_enabled": True,
        "service_counts": {},
        "total_services": 0,
        "services": {},
        "legacy_defaults": {
            "text_to_speech": {
                "model": "canopylabs/orpheus-v1-english",
                "voice": "troy",
                "response_format": "wav",
                "sample_rate": None,
                "speed": None,
                "vocal_directions_configured": True,
                "normalize_audio": True,
                "enable_long_tts": True,
                "cache_size": 64,
            }
        },
    }


@pytest.mark.asyncio
async def test_config_entry_diagnostics_defaults_legacy_entry_to_tts(hass) -> None:
    entry = SimpleNamespace(
        entry_id="diagnostics",
        data={
            "api_key": "secret-key",
            "url": "https://api.groq.com/openai/v1/audio/speech",
            "model": "canopylabs/orpheus-v1-english",
            "voice": "autumn",
        },
        options={},
    )

    diagnostics = await async_get_config_entry_diagnostics(hass, entry)

    assert diagnostics["summary"]["enabled_features"] == ["text_to_speech"]
    assert diagnostics["summary"]["text_to_speech_enabled"] is True
    assert (
        diagnostics["summary"]["legacy_defaults"]["text_to_speech"]["response_format"]
        == "wav"
    )


@pytest.mark.asyncio
async def test_config_entry_diagnostics_account_only_entry_has_no_services(
    hass,
) -> None:
    entry = SimpleNamespace(
        entry_id="diagnostics",
        data={"api_key": "secret-key", "name": "Groq"},
        options={},
    )

    diagnostics = await async_get_config_entry_diagnostics(hass, entry)

    assert diagnostics["summary"]["enabled_features"] == []
    assert diagnostics["summary"]["text_to_speech_enabled"] is False
    assert diagnostics["summary"]["total_services"] == 0


@pytest.mark.asyncio
async def test_config_entry_diagnostics_summarizes_service_subentries(hass) -> None:
    entry = SimpleNamespace(
        entry_id="diagnostics",
        data={"api_key": "secret-key", "name": "Groq"},
        options={},
        subentries={
            "text": SimpleNamespace(
                subentry_id="text-id",
                title="Assistant",
                data={
                    "name": "Assistant",
                    "service_type": "text_generation",
                    "model": "openai/gpt-oss-20b",
                    "system_prompt": "secret instructions",
                    "temperature": 0.2,
                    "stream": True,
                    "structured_outputs": True,
                },
            ),
            "tts": SimpleNamespace(
                subentry_id="tts-id",
                title="Voice",
                data={
                    "name": "Voice",
                    "service_type": "text_to_speech",
                    "model": "canopylabs/orpheus-v1-english",
                    "voice": "autumn",
                    "sample_rate": 24000,
                    "speed": 1.1,
                    "protect_free_tier": True,
                },
            ),
        },
    )

    diagnostics = await async_get_config_entry_diagnostics(hass, entry)

    assert diagnostics["summary"]["service_counts"] == {
        "text_generation": 1,
        "text_to_speech": 1,
    }
    assert diagnostics["summary"]["total_services"] == 2
    assert "legacy_defaults" not in diagnostics["summary"]
    text_service = diagnostics["summary"]["services"]["text_generation"][0]
    assert text_service == {
        "subentry_id": "text-id",
        "title": "Assistant",
        "name": "Assistant",
        "model": "openai/gpt-oss-20b",
        "temperature": 0.2,
        "stream": True,
        "structured_outputs": True,
    }
    assert "system_prompt" not in text_service
    tts_service = diagnostics["summary"]["services"]["text_to_speech"][0]
    assert tts_service["sample_rate"] == 24000
    assert tts_service["speed"] == 1.1


@pytest.mark.asyncio
async def test_device_diagnostics_adds_device_context(hass) -> None:
    device = SimpleNamespace(
        identifiers={("groq", "abc")},
        name="Groq",
        manufacturer="Groq",
        model="canopylabs/orpheus-v1-english",
    )

    diagnostics = await async_get_device_diagnostics(hass, DummyEntry(), device)

    assert diagnostics["entry_data"]["api_key"] == "**REDACTED**"
    assert diagnostics["device"]["identifiers"] == [("groq", "abc")]
    assert diagnostics["device"]["manufacturer"] == "Groq"


@pytest.fixture
def runtime_entry(hass):
    """Build the account runtime without performing provider discovery."""
    entry = MockConfigEntry(domain="groq", data={"api_key": "test-key"})
    entry.add_to_hass(hass)
    entry.runtime_data = build_runtime(hass, entry)
    return entry


@pytest.mark.asyncio
async def test_loaded_entry_exposes_rate_limit_summary(hass, runtime_entry):
    limiter = runtime_entry.runtime_data.rate_limiter
    limiter.update_from_headers(None, {"x-ratelimit-limit-tokens": "8000"})
    result = await async_get_config_entry_diagnostics(hass, runtime_entry)
    assert result["summary"]["rate_limits"]["last_response_limits"] == {
        "limit_tokens": "8000"
    }


def test_operation_timings_include_interrupted_calls_and_ignore_late_results(
    monkeypatch,
):
    """Account timings survive failures without retaining content or stale work."""
    ticks = iter([1, 5, 6, 7, 8, 9])
    monkeypatch.setattr(
        "custom_components.groq.usage.perf_counter", lambda: next(ticks)
    )
    usage = GroqUsage()
    with pytest.raises(asyncio.CancelledError), usage.measure("tts"):
        raise asyncio.CancelledError
    with usage.measure("tts"):
        pass
    assert usage.timings == {
        "tts": {"attempts": 2, "last_seconds": 1, "max_seconds": 4}
    }
    with usage.measure("stt"):
        usage.close()
    assert not usage.timings


@pytest.mark.asyncio
async def test_diagnostic_timings_are_independent_snapshots(hass, runtime_entry):
    """Changing exported statistics cannot corrupt the next request count."""
    usage = runtime_entry.runtime_data.client.usage
    with usage.measure("tts"):
        pass
    diagnostics = await async_get_config_entry_diagnostics(hass, runtime_entry)
    diagnostics["summary"]["operation_timings"]["tts"]["attempts"] = 99
    with usage.measure("tts"):
        pass
    assert usage.timings["tts"]["attempts"] == 2
