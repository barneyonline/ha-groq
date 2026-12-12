"""Regression tests for generation contracts at Home Assistant boundaries."""

import json
from unittest.mock import AsyncMock, patch

import probatio
import pytest
from homeassistant.components.ai_task import async_generate_data
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers import selector
from homeassistant.setup import async_setup_component

from custom_components.groq.api import (
    ChatCompletionResult,
    TextGenerationRequest,
    build_text_generation_payload,
)
from custom_components.groq.chat import async_tool_calls_for_completion
from custom_components.groq.flow_schemas import validate_text_generation_input
from custom_components.groq.model_registry import GroqModelRegistry
from custom_components.groq.structured import validate_json_schema_data
from custom_components.groq.text_generation import validate_generation_options

from .test_foundation import DummyResponse, DummySession
from .test_lifecycle_contracts import LifecycleSession, account, text_service
from .test_tool_turn_lifecycle import ToolSession, tool_turn

MODEL = "openai/gpt-oss-20b"


@pytest.mark.asyncio
@pytest.mark.parametrize("arguments", ['{"level":0.25}', {"level": 0.25}])
async def test_validate_tool_numbers(hass, arguments):
    """Accept fractions and check inline arguments from pre-decoded results."""
    request = TextGenerationRequest(
        prompt="Set level",
        model=MODEL,
        tools=[{"type": "function", "function": {"name": "Fixture"}}],
    )
    result = ChatCompletionResult(
        text="",
        model=MODEL,
        usage={},
        raw={},
        tool_calls=[
            {"id": "1", "function": {"name": "Fixture", "arguments": arguments}}
        ],
    )
    (call,) = await async_tool_calls_for_completion(
        hass, request, result, final_tool_round=False
    )
    assert call.tool_args == {"level": 0.25}
    result.tool_calls[0]["function"]["arguments"] = {"a": [{"level": float("inf")}]}
    with pytest.raises(HomeAssistantError):
        await async_tool_calls_for_completion(
            hass, request, result, final_tool_round=False
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", ["assist", "ai_task"])
@pytest.mark.parametrize(
    ("finish", "last_call"),
    [
        ("length", {}),
        ("stop", {}),
        (None, {}),
        ("tool_calls", "malformed"),
        ("tool_calls", {"function": {"name": "Fixture", "arguments": "INLINE"}}),
        (
            "tool_calls",
            {"function": {"name": "Fixture", "arguments": '{"value":NaN,"value":1}'}},
        ),
        (
            "tool_calls",
            {"function": {"name": "Fixture", "arguments": '{"value":1e999,"value":1}'}},
        ),
        ("tool_calls", {"id": " \t "}),
        ("tool_calls", {"type": "unsupported"}),
        ("tool_calls", {"function": None}),
        ("tool_calls", {"function": {"arguments": "{}"}}),
        ("tool_calls", {"function": {"name": "Fixture"}}),
        ("tool_calls", {"function": {"name": "Fixture", "arguments": ""}}),
        ("tool_calls", {"function": {"name": "Fixture", "arguments": '{"value":NaN}'}}),
        (
            "tool_calls",
            {"function": {"name": "Fixture", "arguments": '{"value":[1e999]}'}},
        ),
        (
            "tool_calls",
            {
                "function": {
                    "name": "Fixture",
                    "arguments": {"nested": {"value": float("inf")}},
                }
            },
        ),
    ],
)
async def test_reject_entire_incomplete_tool_batch(hass, platform, finish, last_call):
    """A malformed second call must prevent the valid first call from running."""

    class IncompleteSession(ToolSession):
        def request(self, method, url, **kwargs):
            response = super().request(method, url, **kwargs)
            if len(self.requests) == 1:
                payload = json.loads(response.body)
                choice = payload["choices"][0]
                choice["finish_reason"] = finish
                calls = choice["message"]["tool_calls"]
                if isinstance(last_call, dict):
                    calls[-1].update(last_call)
                else:
                    calls[-1] = last_call
                # Keep both occurrences on the wire, before JSON decoding.
                response.body = (
                    json.dumps(payload)
                    .encode()
                    .replace(b'"INLINE"', b'{"level":1e999,"level":1}')
                )
            return response

    run_tool = AsyncMock()
    session = IncompleteSession(2, final_round=2)
    turn, _ = tool_turn(hass, platform, session, run_tool)
    with pytest.raises(HomeAssistantError) as error:
        await turn()
    assert error.value.translation_key == "invalid_api_response"
    run_tool.assert_not_awaited()
    assert len(session.requests) == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("enable_custom_integrations")
@pytest.mark.parametrize("multiple", [False, True])
async def test_native_task_preserves_selector_shapes(hass, multiple):
    """Validate the same data through native JSON Schema and actual HA selectors."""
    data = {
        "names": ["one", "two"] if multiple else "one",
        "items": [{"label": "new"}] if multiple else {"label": "new"},
    }
    label_selector = {"options": ["old"], "custom_value": True}
    structure = probatio.Schema(
        {
            probatio.Required("names"): selector.TextSelector({"multiple": multiple}),
            probatio.Required("items"): selector.ObjectSelector(
                {
                    "multiple": multiple,
                    "fields": {
                        "label": {
                            "required": True,
                            "selector": (
                                {"select": label_selector}
                                if multiple
                                else selector.SelectSelector(label_selector)
                            ),
                        }
                    },
                }
            ),
        }
    )
    session = DummySession(
        DummyResponse(
            200, {}, {"choices": [{"message": {"content": json.dumps(data)}}]}
        )
    )
    assert await async_setup_component(hass, "homeassistant", {})
    service = text_service(model=MODEL)
    service["data"]["request_body_options"] = {"response_format": {}}
    entry = account(hass, services=[service])
    with patch(
        "custom_components.groq.api.async_get_clientsession",
        return_value=LifecycleSession(),
    ) as get_session:
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()
        entity_id = er.async_get(hass).async_get_entity_id(
            "ai_task", "groq", "text-service_ai_task"
        )
        assert entity_id is not None
        get_session.return_value = session
        result = await async_generate_data(
            hass,
            task_name="items",
            entity_id=entity_id,
            instructions="List items",
            structure=structure,
        )
        schema = {"type": "object"}
        response = await hass.services.async_call(
            "groq",
            "generate_text",
            {"prompt": "List items", "service_id": "text-service", "schema": schema},
            blocking=True,
            return_response=True,
        )
        assert response["data"] == data
        assert (
            session.calls[-1]["kwargs"]["json"]["response_format"]["json_schema"][
                "schema"
            ]
            == schema
        )
        assert entry.subentries["text-service"].data["request_body_options"] == {
            "response_format": {}
        }
        assert await hass.config_entries.async_unload(entry.entry_id)
    assert result.data == data
    body = session.calls[0]["kwargs"]["json"]["response_format"]["json_schema"]
    assert body["strict"] is True
    item = {
        "type": "object",
        "properties": {"label": {"type": "string"}},
        "required": ["label"],
        "additionalProperties": False,
    }
    expected = {"names": {"type": "string"}, "items": item}
    if multiple:
        expected = {
            key: {"type": "array", "items": schema} for key, schema in expected.items()
        }
    assert body["schema"]["properties"] == expected
    for invalid in ({}, {"label": "new", "unknown": True}):
        bad = {**data, "items": [invalid] if multiple else invalid}
        with pytest.raises(probatio.Invalid):
            structure(bad)
        with pytest.raises(HomeAssistantError):
            validate_json_schema_data(bad, body["schema"])


@pytest.mark.parametrize(
    "value",
    ["json_object", "json_schema", {"type": "json_object"}, {"type": "json_schema"}],
)
def test_browser_search_rejects_structured_formats(value):
    """Configuration and the GPT-OSS payload must agree."""
    body = {"response_format": value}
    options = {"browser_search": True, "request_body_options": body}
    assert validate_text_generation_input({"model": MODEL, **options}) == {
        "browser_search": "browser_search_structured_output"
    }
    request = TextGenerationRequest(
        prompt="News", model=MODEL, browser_search=True, extra_body=body
    )
    with pytest.raises(HomeAssistantError, match="Browser search"):
        build_text_generation_payload(request)


@pytest.mark.parametrize("search", [True, False])
@pytest.mark.parametrize("value", [[], {"type": []}, {"type": {}}, {}, 1])
def test_invalid_response_format_is_a_validation_error(value, search):
    body = {"response_format": value}
    assert validate_text_generation_input(
        {"model": MODEL, "browser_search": search, "request_body_options": body}
    ) == {"request_body_options": "invalid_response_format"}
    request = TextGenerationRequest(
        prompt="Hello", model=MODEL, browser_search=search, extra_body=body
    )
    with pytest.raises(HomeAssistantError) as err:
        validate_generation_options(GroqModelRegistry(), request)
    assert err.value.translation_key == "invalid_chat_response_format"


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", ["assist", "assist_stream", "ai_task"])
async def test_invalid_entity_format_has_specific_translation(hass, platform):
    session = ToolSession(0)
    turn, _ = tool_turn(
        hass,
        platform,
        session,
        AsyncMock(),
        request_body_options={"response_format": {"type": []}},
    )
    with pytest.raises(HomeAssistantError) as err:
        await turn()
    assert err.value.translation_key == "invalid_chat_response_format"
    assert not session.requests
