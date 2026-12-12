"""Offline multimodal requests and model-specific structured output handling."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import probatio
import pytest
from homeassistant.components import conversation
from homeassistant.components.ai_task import GenDataTask
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.chat_session import async_get_chat_session

from custom_components.groq import api, services
from custom_components.groq.ai_task import GroqAITaskEntity
from custom_components.groq.api import VisionRequest
from custom_components.groq.attachments import ImageAttachmentBudget
from custom_components.groq.chat import _async_chat_log_messages
from custom_components.groq.const import MUSE_VISION_MODEL, QWEN_VISION_MODEL
from custom_components.groq.model_registry import GroqModel, GroqModelRegistry
from custom_components.groq.structured import (
    strict_schema_compatible,
    validate_structured_options,
)
from custom_components.groq.text_generation import async_request_context_window_error

from .test_attachment_history_budget import _chat_log, _image, _user
from .test_foundation import (
    DummyEntry,
    DummyHass,
    DummyResponse,
    DummySession,
    DummyTextClient,
    service_call,
)

PACKAGE_SCHEMA = {
    "type": "object",
    "properties": {"package": {"type": "boolean"}},
    "required": ["package"],
    "additionalProperties": False,
}


@pytest.mark.asyncio
async def test_image_limits_across_turns(hass, tmp_path):
    """Prefer current images and never split an older group."""
    image = _image(tmp_path / "camera.png", 1)
    log = _chat_log(hass, _user("old", image), _user("now", image, image, image))
    messages = await _async_chat_log_messages(
        hass, GroqModelRegistry(), QWEN_VISION_MODEL, log, "now"
    )
    assert messages[0]["content"] == "old"
    assert len(messages[1]["content"]) == 4
    with pytest.raises(HomeAssistantError, match="at most 3 image"):
        await _async_chat_log_messages(
            hass, GroqModelRegistry(), QWEN_VISION_MODEL, log, "now", [image] * 4
        )
    assert ImageAttachmentBudget.for_model(MUSE_VISION_MODEL).remaining_count == 5


@pytest.mark.asyncio
async def test_qwen_image_tokens_count_towards_context(hass):
    registry = GroqModelRegistry([GroqModel(QWEN_VISION_MODEL, context_window=2048)])
    request = VisionRequest(model=QWEN_VISION_MODEL, prompt="Describe", image_url="x")
    assert await async_request_context_window_error(hass, registry, request)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["valid", "mismatch", "oversize", "context"])
async def test_camera_schema_action(monkeypatch, mode):
    entry = DummyEntry()
    entry.subentries = {
        "camera": SimpleNamespace(
            subentry_id="camera",
            data={
                "service_type": "image_recognition",
                "name": "Doorbell",
                "model": QWEN_VISION_MODEL,
                "system_prompt": "Only visible objects.",
            },
        )
    }
    hass = DummyHass([entry])
    session = DummySession(
        DummyResponse(
            200,
            {},
            {
                "choices": [
                    {
                        "message": {
                            "content": (
                                "{}" if mode == "mismatch" else '{"package":true}'
                            )
                        }
                    }
                ]
            },
        )
    )
    call = service_call(
        services.VISION_SCHEMA(
            {
                "config_entry_id": entry.entry_id,
                "service_id": "camera",
                "prompt": "Check for a delivery",
                "image_url": "data:image/png;base64,YWJj",
                "schema": PACKAGE_SCHEMA,
                "schema_name": "doorbell",
                "strict": True,
            }
        ),
        service="analyze_image",
    )
    handler = services._handle_analyze_image(hass)
    with patch(
        "custom_components.groq.api.async_get_clientsession", return_value=session
    ):
        if mode == "oversize":
            monkeypatch.setattr(api, "MAX_IMAGE_REQUEST_BYTES", 256)
            monkeypatch.setattr(api, "JSON_EXECUTOR_THRESHOLD", 64)
        if mode == "context":
            monkeypatch.setattr(GroqModelRegistry, "context_window", lambda *_: 2048)
        if mode != "valid":
            with pytest.raises(HomeAssistantError) as err:
                await handler(call)
            assert (
                err.value.translation_key
                == {
                    "mismatch": "structured_response_invalid",
                    "oversize": "image_request_too_large",
                    "context": "request_invalid",
                }[mode]
            )
            assert len(session.calls) == int(mode == "mismatch")
            return
        response = await handler(call)
    assert response["data"] == {"package": True}
    payload = session.calls[0]["kwargs"]["json"]
    assert payload["messages"][0]["content"] == "Only visible objects."
    assert (
        payload["messages"][1]["content"][1]["image_url"]["url"]
        == call.data["image_url"]
    )
    assert payload["response_format"]["json_schema"] == {
        "name": "doorbell",
        "strict": True,
        "schema": PACKAGE_SCHEMA,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "required", "expected"),
    [
        (QWEN_VISION_MODEL, True, True),
        (QWEN_VISION_MODEL, False, False),
        ("openai/gpt-oss-safeguard-20b", True, False),
    ],
)
async def test_task_strict_mode_tracks_schema_and_model(
    hass, monkeypatch, model, required, expected
):
    client = DummyTextClient('{"package":true}')
    entity = GroqAITaskEntity(
        hass, DummyEntry(), {"unique_id": "task", "model": model}, client
    )
    entity.platform = SimpleNamespace(domain="groq")
    entity.entity_id = "ai_task.delivery"
    monkeypatch.setattr(entity, "async_write_ha_state", Mock())
    field = probatio.Required if required else probatio.Optional
    task = GenDataTask(
        name="delivery",
        instructions="Is there a package?",
        structure=probatio.Schema({field("package"): bool}),
    )
    with async_get_chat_session(hass, context=None) as session:
        result = await entity.internal_async_generate_data(session, task)
        with conversation.async_get_chat_log(hass, session) as log:
            assert log.content[-1].role == "assistant"
            assert log.content[-1].content == client.text
    assert result.data == {"package": True}
    assert client.requests[0].strict is expected


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "object"},
        {"anyOf": [PACKAGE_SCHEMA, {"type": "object"}]},
        {"items": False},
        {"type": ["object", "null"]},
        {"if": {"type": "object"}},
        {"then": {"type": "object"}},
        {"else": {"items": {"type": "object"}}},
        {**PACKAGE_SCHEMA, "required": ["package", "package"]},
        {"$defs": {"nested": {**PACKAGE_SCHEMA, "required": []}}},
        {
            "properties": {"nested": {"type": "object"}},
            "required": ["nested"],
            "additionalProperties": False,
        },
    ],
)
def test_reject_incompatible_strict_schema(schema):
    assert not strict_schema_compatible(schema)


@pytest.mark.parametrize(
    "overrides",
    [
        {"tools": [{"type": "function"}]},
        {"stream": True},
        {"model": "openai/gpt-oss-safeguard-20b"},
        {
            "response_format": {
                "type": "json_schema",
                "json_schema": {"strict": True, "schema": {"type": "object"}},
            }
        },
    ],
)
def test_explicit_strict_request_never_silently_downgraded(overrides):
    with pytest.raises(HomeAssistantError) as error:
        validate_structured_options(
            {
                "model": QWEN_VISION_MODEL,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"strict": True, "schema": PACKAGE_SCHEMA},
                },
                **overrides,
            }
        )
    assert (
        error.value.translation_key
        == {
            "tools": "structured_incompatible",
            "stream": "structured_incompatible",
            "model": "strict_unsupported",
            "response_format": "strict_schema_invalid",
        }[next(iter(overrides))]
    )
