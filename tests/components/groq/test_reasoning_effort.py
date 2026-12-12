"""Reasoning effort follows the effective model and final request fields."""

from unittest.mock import patch

import pytest
from homeassistant.exceptions import ServiceValidationError
from homeassistant.setup import async_setup_component

from custom_components.groq.const import (
    DEFAULT_TEXT_MODEL,
    MUSE_VISION_MODEL,
    QWEN_VISION_MODEL,
)
from custom_components.groq.flow_schemas import validate_text_generation_input

from .test_lifecycle_contracts import LifecycleSession, account, text_service


@pytest.mark.parametrize(
    ("options", "field"),
    [
        ({"reasoning_effort": "xhigh"}, "reasoning_effort"),
        (
            {"request_body_options": {"reasoning_effort": "none"}},
            "request_body_options",
        ),
    ],
)
def test_effort_error_is_attached_to_the_edited_field(options, field):
    assert validate_text_generation_input({"model": DEFAULT_TEXT_MODEL, **options}) == {
        field: "invalid_reasoning_effort"
    }


@pytest.fixture
async def provider(hass, enable_custom_integrations):
    """Load a service with a Muse-only default through Home Assistant."""
    assert await async_setup_component(hass, "homeassistant", {})
    service = text_service(model=MUSE_VISION_MODEL)
    service["data"]["reasoning_effort"] = "xhigh"
    entry = account(hass, services=[service])
    session = LifecycleSession()
    with patch(
        "custom_components.groq.api.async_get_clientsession", return_value=session
    ):
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()
        session.requests.clear()
        yield session
        assert await hass.config_entries.async_unload(entry.entry_id)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options",
    [
        {"model": DEFAULT_TEXT_MODEL},
        {"model": QWEN_VISION_MODEL, "reasoning_effort": "xhigh"},
        {"request_body_options": {"reasoning_effort": "default"}},
        {"request_body_options": {"reasoning_effort": ["low"]}},
        {
            "model": DEFAULT_TEXT_MODEL,
            "request_body_options": {"reasoning_effort": None},
        },
    ],
)
async def test_unsupported_effort_stops_before_dispatch(hass, provider, options):
    with pytest.raises(ServiceValidationError) as error:
        await hass.services.async_call(
            "groq",
            "generate_text",
            {"service_id": "text-service", "prompt": "Hello", **options},
            blocking=True,
            return_response=True,
        )
    assert error.value.translation_key == "invalid_reasoning_effort"
    assert not provider.requests


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, "xhigh"),
        ({"model": QWEN_VISION_MODEL, "reasoning_effort": "none"}, "none"),
        ({"model": DEFAULT_TEXT_MODEL, "reasoning_effort": "low"}, "low"),
        (
            {
                "model": DEFAULT_TEXT_MODEL,
                "request_body_options": {"reasoning_effort": "medium"},
            },
            "medium",
        ),
        ({"request_body_options": {"reasoning_effort": ""}}, None),
    ],
)
async def test_final_effort_wins_over_saved_default(hass, provider, options, expected):
    await hass.services.async_call(
        "groq",
        "generate_text",
        {"service_id": "text-service", "prompt": "Hello", **options},
        blocking=True,
        return_response=True,
    )
    [(_, request)] = provider.requests
    assert request["json"].get("reasoning_effort") == expected
