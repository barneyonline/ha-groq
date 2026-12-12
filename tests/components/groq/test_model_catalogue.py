"""Public fallback choices and account-scoped model discovery."""

from pathlib import Path
from unittest.mock import AsyncMock

import pytest
import yaml
from homeassistant.setup import async_setup_component

from custom_components.groq import config_flow, flow_schemas
from custom_components.groq.const import (
    COMPOUND_MODELS,
    DEFAULT_TEXT_MODEL,
    DEFAULT_VISION_MODEL,
    MUSE_VISION_MODEL,
    ORPHEUS_ARABIC_MODEL,
    QWEN_VISION_MODEL,
    RETIRED_MODELS,
    TEXT_MODELS,
    VISION_MODELS,
    voice_options_for_model,
)
from custom_components.groq.feature_registry import GroqFeature
from custom_components.groq.model_registry import (
    GroqCapability,
    GroqModelRegistry,
    image_limit,
    model_from_api,
    supports_strict_outputs,
)


@pytest.mark.parametrize(
    ("model_id", "metadata", "expected"),
    [
        ("whisper-large-v3", ["speech_to_text"], GroqCapability.SPEECH_TO_TEXT),
        (ORPHEUS_ARABIC_MODEL, {"text_to_speech": True}, GroqCapability.TEXT_TO_SPEECH),
        ("private/asr", ["speech-to-text"], GroqCapability.SPEECH_TO_TEXT),
        ("private/voice", ["text_to_speech"], GroqCapability.TEXT_TO_SPEECH),
    ],
)
def test_audio_capability_aliases_are_atomic(model_id, metadata, expected):
    model = model_from_api({"id": model_id, "capabilities": metadata})
    assert model.capabilities == {expected}


@pytest.mark.parametrize("speech", [["speech"], {"speech": True}, [{"type": "speech"}]])
def test_speech_input_does_not_imply_synthesis(speech):
    model = model_from_api(
        {
            "id": "whisper-large-v3",
            "capabilities": ["speech_to_text"],
            "input_modalities": speech,
            "output_modalities": ["text"],
        }
    )
    assert model.capabilities == {GroqCapability.SPEECH_TO_TEXT}


@pytest.mark.parametrize(
    "outputs", [["speech"], [{"modality": "speech"}], {"modalities": ["speech"]}]
)
def test_output_speech_implies_synthesis(outputs):
    model = model_from_api({"id": "private/voice", "outputs": outputs})
    assert model.capabilities == {GroqCapability.TEXT_TO_SPEECH}


def test_explicit_chat_capability_survives_audio_discovery():
    model = model_from_api(
        {"id": "private/voice", "capabilities": ["speech_to_text", "chat"]}
    )
    assert model.capabilities == {
        GroqCapability.SPEECH_TO_TEXT,
        GroqCapability.TEXT_GENERATION,
    }


def test_multi_capability_speech_model_drops_only_the_chat_guess():
    model = model_from_api(
        {
            "id": "private/omni-asr",
            "capabilities": ["speech_to_text"],
            "output_modalities": ["text"],
        }
    )
    assert model.capabilities == {GroqCapability.SPEECH_TO_TEXT, GroqCapability.VISION}


@pytest.mark.parametrize(
    ("metadata", "vision"),
    [
        ({"outputs": [{"modality": "image"}]}, False),
        ({"modalities": {"input": ["text"], "output": ["image"]}}, False),
        ({"modalities": {"input": ["image"], "output": ["text"]}}, True),
    ],
)
def test_only_image_inputs_imply_vision(metadata, vision):
    model = model_from_api({"id": "private/custom", **metadata})
    assert (GroqCapability.VISION in model.capabilities) is vision


@pytest.mark.parametrize("suffix", ["Type", "Types", "Modality", "Modalities"])
def test_nested_speech_descriptor_is_not_a_list_of_tasks(suffix):
    descriptor = {f"input{suffix}": "speech", f"output{suffix}": "text"}
    model = model_from_api(
        {"id": "private/asr", "capabilities": {"speech_to_text": descriptor}}
    )
    assert model.capabilities == {GroqCapability.SPEECH_TO_TEXT}


@pytest.mark.parametrize(
    "descriptor",
    [
        ["speech", "text"],
        {"speech": True, "text": True},
        "text",
        {"description": "speech"},
        [{"type": "speech"}, {"type": "text"}],
        {"description": {"text": "Transcribes speech"}},
    ],
)
def test_named_capability_ignores_unlabelled_descriptors(descriptor):
    model = model_from_api(
        {
            "id": "private/asr",
            "capabilities": {"speech_to_text": descriptor, "tools": True},
        }
    )
    assert model.capabilities == {
        GroqCapability.SPEECH_TO_TEXT,
        GroqCapability.TOOL_CALLING,
    }


def test_named_task_description_is_not_a_capability():
    model = model_from_api(
        {
            "id": "private/asr",
            "capabilities": [
                {
                    "name": "speech_to_text",
                    "description": "Converts speech to text",
                    "summary": "Speech and image",
                    "tools": True,
                }
            ],
        }
    )
    assert model.capabilities == {
        GroqCapability.SPEECH_TO_TEXT,
        GroqCapability.TOOL_CALLING,
    }


@pytest.mark.parametrize("flag", ["supported", "enabled", "active", "available"])
def test_disabled_speech_descriptor_does_not_change_model_type(flag):
    disabled = {"name": "speech_to_text", flag: False}
    model = model_from_api({"id": "private/chat", "capabilities": [disabled]})
    assert model.capabilities == {GroqCapability.TEXT_GENERATION}
    voice = model_from_api(
        {"id": "private/voice", "capabilities": ["text_to_speech", disabled]}
    )
    assert voice.capabilities == {GroqCapability.TEXT_TO_SPEECH}


@pytest.mark.parametrize(
    "label",
    [
        None,
        "enabled",
        "active",
        "supported",
        "available",
        "capabilities",
        "features",
        "supported_features",
        "supportedFeatures",
    ],
)
def test_chat_preserves_nested_capability_lists(label):
    features = ["prompt_caching", "tool_calling"]
    model = model_from_api(
        {
            "id": "private/chat",
            "capabilities": {"chat": {label: features} if label else features},
        }
    )
    assert model.capabilities == {
        GroqCapability.TEXT_GENERATION,
        GroqCapability.PROMPT_CACHING,
        GroqCapability.TOOL_CALLING,
    }


@pytest.mark.parametrize(
    ("name", "kind", "expected"),
    [
        ("speech_to_text", "speech", GroqCapability.SPEECH_TO_TEXT),
        ("text_to_speech", "text", GroqCapability.TEXT_TO_SPEECH),
    ],
)
@pytest.mark.parametrize(
    "field", ["name", "capability", "feature", "endpoint", "value"]
)
def test_grouped_tasks_respect_the_named_speech_task(name, kind, expected, field):
    model = model_from_api(
        {
            "id": "private/sound",
            "capabilities": {
                "audio": {"tasks": [{"type": kind, field: name}]},
                "inference": {"features": ["prompt_caching"]},
            },
        }
    )
    assert model.capabilities == {expected, GroqCapability.PROMPT_CACHING}
    named = model_from_api(
        {
            "id": "private/sound",
            "capabilities": [{field: f"{name}+tools", "type": kind}],
        }
    )
    assert named.capabilities == {expected, GroqCapability.TOOL_CALLING}


@pytest.mark.parametrize(
    "group",
    [["stt"], {"speech_to_text": True}, [{"name": "stt"}], "speech_to_text"],
)
def test_group_labels_preserve_features_and_input_context(group):
    model = model_from_api(
        {
            "id": "private/asr",
            "capabilities": {"audio": group, "advanced": {"prompt_caching": True}},
            "input_modalities": {"data": {"features": ["speech"]}},
        }
    )
    assert model.capabilities == {
        GroqCapability.SPEECH_TO_TEXT,
        GroqCapability.PROMPT_CACHING,
    }


def test_nested_flags_are_explicit_capabilities():
    model = model_from_api(
        {
            "id": "private/chat",
            "capabilities": {
                "chat": {
                    "tools": True,
                    "prompt_caching": True,
                    "reasoning": {"enabled": True},
                    "structured_outputs": False,
                }
            },
        }
    )
    assert model.capabilities == {
        GroqCapability.TEXT_GENERATION,
        GroqCapability.TOOL_CALLING,
        GroqCapability.PROMPT_CACHING,
        GroqCapability.REASONING,
    }


def test_nested_capability_advertisements_are_preserved():
    model = model_from_api(
        {
            "id": "private/asr",
            "capabilities": {
                "speech_to_text": [
                    {"input_modalities": ["image"]},
                    {"capabilities": ["tools"]},
                ]
            },
        }
    )
    assert model.capabilities == {
        GroqCapability.SPEECH_TO_TEXT,
        GroqCapability.VISION,
        GroqCapability.TOOL_CALLING,
    }


@pytest.mark.parametrize("separator", ["+", "/", " ", ",", ";", "|"])
def test_composite_capabilities_preserve_speech_alias(separator):
    label = f"speech_to_text{separator}tools"
    for metadata in ([label], {"audio": label}, {"audio": [label]}):
        model = model_from_api({"id": "private/asr", "capabilities": metadata})
        assert model.capabilities == {
            GroqCapability.SPEECH_TO_TEXT,
            GroqCapability.TOOL_CALLING,
        }


def test_grouped_capabilities_keep_distinct_aliases_but_ignore_prose():
    model = model_from_api(
        {
            "id": "private/asr",
            "capabilities": {
                "name": "speech_to_text,text,tools",
                "details": "can interpret speech",
            },
        }
    )
    assert model.capabilities == {
        GroqCapability.SPEECH_TO_TEXT,
        GroqCapability.TEXT_GENERATION,
        GroqCapability.TOOL_CALLING,
    }


def test_unrecognized_composite_keeps_vision_hint():
    model = model_from_api(
        {"id": "private/custom", "capabilities": ["chat+imageencoder"]}
    )
    assert model.capabilities == {
        GroqCapability.TEXT_GENERATION,
        GroqCapability.VISION,
    }


@pytest.mark.parametrize(
    ("model_id", "images", "tokens"),
    [(QWEN_VISION_MODEL, 3, 16384), (MUSE_VISION_MODEL, 5, 131072)],
)
def test_multimodal_model_with_sparse_metadata(model_id, images, tokens):
    """The model ID alone is sufficient for the image setup flow."""
    registry = GroqModelRegistry(
        [model_from_api({"id": model_id})], include_built_ins=False
    )
    assert registry.is_discovered
    for feature in (
        GroqFeature.VISION,
        GroqFeature.OCR,
        GroqFeature.TEXT_GENERATION,
        GroqFeature.REASONING,
        GroqFeature.STRUCTURED_OUTPUTS,
    ):
        assert config_flow._model_ids_for_feature(registry, feature) == [model_id]
    assert registry.supports(model_id, GroqCapability.TOOL_CALLING)
    assert registry.completion_token_limit(model_id) == tokens
    assert registry.context_window(model_id) == 131072
    assert supports_strict_outputs(model_id)
    assert image_limit(model_id) == images


def test_discovery_respects_enterprise_access_and_inactive_status():
    legacy = "qwen/qwen3.6-27b"
    registry = GroqModelRegistry(
        [
            model_from_api({"id": legacy}),
            model_from_api({"id": QWEN_VISION_MODEL, "active": False}),
            model_from_api({"id": "meta-llama/llama-prompt-guard-2-22m"}),
            *(model_from_api({"id": model}) for model in COMPOUND_MODELS),
        ],
        include_built_ins=False,
    )
    for feature in (GroqFeature.VISION, GroqFeature.TEXT_GENERATION):
        assert config_flow._model_ids_for_feature(registry, feature) == [legacy]
    assert image_limit(legacy, 2) == 2
    assert not supports_strict_outputs(legacy)


def test_fallback_and_action_suggestions_match():
    registry = GroqModelRegistry()
    assert not registry.is_discovered
    assert RETIRED_MODELS.isdisjoint(registry.models)
    assert MUSE_VISION_MODEL not in registry.models
    assert DEFAULT_VISION_MODEL == "qwen/qwen3.8-27b"
    assert DEFAULT_TEXT_MODEL == "openai/gpt-oss-20b"
    assert flow_schemas.image_recognition_schema()({})["model"] == DEFAULT_VISION_MODEL
    actions = yaml.safe_load(Path("custom_components/groq/services.yaml").read_text())
    for action, models, feature in (
        ("generate_text", TEXT_MODELS, GroqFeature.TEXT_GENERATION),
        ("generate_structured", TEXT_MODELS, GroqFeature.STRUCTURED_OUTPUTS),
        ("analyze_image", VISION_MODELS, GroqFeature.VISION),
        ("extract_text_from_image", VISION_MODELS, GroqFeature.OCR),
    ):
        selector = actions[action]["fields"]["model"]["selector"]["select"]
        assert selector["custom_value"]
        assert [option["value"] for option in selector["options"]] == models
        assert set(config_flow._model_ids_for_feature(registry, feature)) == set(models)


@pytest.mark.asyncio
@pytest.mark.parametrize("saved", ["llama-3.1-8b-instant", "groq/compound"])
async def test_discovery_failure_preserves_enterprise_selection_only(
    monkeypatch, saved
):
    flow = config_flow.GroqServiceSubentryFlow()
    registry = GroqModelRegistry()
    monkeypatch.setattr(flow, "_model_registry", AsyncMock(return_value=registry))
    monkeypatch.setattr(flow, "_existing_service_data", lambda: {"model": saved})
    choices, _ = await flow._model_options(GroqFeature.TEXT_GENERATION)
    assert (saved in choices) == (saved not in COMPOUND_MODELS)


def test_advanced_options_match_model():
    def fields(model):
        return flow_schemas.text_generation_advanced_schema({"model": model}).schema

    assert "compound_builtin_tools" not in fields("groq/compound")
    assert "strict" in fields(QWEN_VISION_MODEL)
    safeguard = "openai/gpt-oss-safeguard-20b"
    assert "structured_outputs" in fields(safeguard)
    assert "strict" not in fields(safeguard)
    assert "strict" not in flow_schemas.sanitize_text_generation_service_data(
        {"model": safeguard, "strict": True}
    )
    for model, extra in (
        (QWEN_VISION_MODEL, {"none", "default"}),
        (MUSE_VISION_MODEL, {"xhigh"}),
        (DEFAULT_TEXT_MODEL, set()),
    ):
        options = fields(model)["reasoning_effort"].config["options"]
        assert {item["value"] for item in options} == {
            "",
            "low",
            "medium",
            "high",
        } | extra


def test_reconfigure_clears_model_specific_effort_and_compound_options():
    """Do not send former tool permissions or unsupported effort on model change."""
    saved = {
        "model": DEFAULT_TEXT_MODEL,
        "compound_builtin_tools": ["web_search"],
        "reasoning_effort": "xhigh",
        "request_body_options": {
            "compound_custom": {"tools": {"enabled_tools": ["web_search"]}},
            "reasoning_effort": "none",
            "user": "example",
        },
    }
    assert flow_schemas.sanitize_text_generation_service_data(saved) == {
        "model": DEFAULT_TEXT_MODEL,
        "request_body_options": {"user": "example"},
    }
    assert saved["request_body_options"]["reasoning_effort"] == "none"


def test_sparse_unknown_model_does_not_advertise_home_control():
    model = model_from_api({"id": "new-text-model"})
    registry = GroqModelRegistry([model], include_built_ins=False)
    summary = flow_schemas.text_generation_model_capability_summary(
        model.model_id, registry
    )
    assert "Home Assistant tool calls" in summary.split("Not supported: ")[1]


@pytest.mark.asyncio
async def test_offline_vision_reconfigure_preserves_metadata_only_model(monkeypatch):
    flow = config_flow.GroqServiceSubentryFlow()
    registry = GroqModelRegistry()
    monkeypatch.setattr(flow, "_model_registry", AsyncMock(return_value=registry))
    saved = {"model": "private/enterprise-27b"}
    monkeypatch.setattr(flow, "_existing_service_data", lambda: saved)
    choices, _ = await flow._model_options(GroqFeature.VISION)
    form = flow_schemas.image_recognition_schema(saved, choices)
    assert form({})["model"] == saved["model"]
    assert registry.supports(saved["model"], GroqFeature.VISION)


@pytest.mark.asyncio
@pytest.mark.usefixtures("enable_custom_integrations")
async def test_switch_to_best_effort_requires_review_of_strict_override(
    hass, monkeypatch
):
    """Offer the advanced editor even if the user only changed the model."""
    from .test_lifecycle_contracts import account, text_service

    assert await async_setup_component(hass, "homeassistant", {})
    safeguard = "openai/gpt-oss-safeguard-20b"
    service = text_service(model=DEFAULT_TEXT_MODEL)
    body = {
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "example", "schema": {}, "strict": True},
        }
    }
    service["data"]["request_body_options"] = body
    entry = account(hass, services=[service])
    monkeypatch.setattr(
        config_flow.GroqApiClient,
        "async_list_models",
        AsyncMock(
            return_value=[
                model_from_api({"id": model})
                for model in (DEFAULT_TEXT_MODEL, safeguard)
            ]
        ),
    )
    flows = hass.config_entries.subentries
    form = await flows.async_init(
        (entry.entry_id, "text_generation"),
        context={"source": "reconfigure", "subentry_id": "text-service"},
    )
    result = await flows.async_configure(
        form["flow_id"], {"model": safeguard, "advanced_options": False}
    )
    assert result["step_id"] == "text_generation_advanced"
    assert result["errors"] == {"request_body_options": "invalid_response_format"}
    assert entry.subentries["text-service"].data["model"] == DEFAULT_TEXT_MODEL
    result = await flows.async_configure(
        form["flow_id"], {"request_body_options": body}
    )
    assert result["errors"] == {"request_body_options": "invalid_response_format"}
    result = await flows.async_configure(form["flow_id"], {"request_body_options": {}})
    assert result["reason"] == "reconfigure_successful"
    saved = entry.subentries["text-service"].data
    assert saved["model"] == safeguard
    assert "request_body_options" not in saved


@pytest.mark.asyncio
@pytest.mark.usefixtures("enable_custom_integrations")
@pytest.mark.parametrize("advanced", [False, True])
async def test_offline_text_rename_retains_enterprise_options(
    hass, monkeypatch, advanced
):
    """A catalogue timeout cannot invalidate metadata-only capabilities."""
    from .test_lifecycle_contracts import account, text_service

    service = text_service(model="private/enterprise-27b")
    service["data"].update(
        reasoning_effort="low",
        prompt_caching=True,
        structured_outputs=True,
        schema={"type": "object"},
        schema_name="report",
        request_body_options={"reasoning_format": "parsed"},
    )
    assert await async_setup_component(hass, "homeassistant", {})
    entry = account(hass, services=[service])
    monkeypatch.setattr(
        config_flow.GroqApiClient,
        "async_list_models",
        AsyncMock(side_effect=TimeoutError),
    )
    flows = hass.config_entries.subentries
    form = await flows.async_init(
        (entry.entry_id, "text_generation"),
        context={"source": "reconfigure", "subentry_id": "text-service"},
    )
    result = await flows.async_configure(
        form["flow_id"], {"name": "Renamed", "advanced_options": advanced}
    )
    if advanced:
        assert result["step_id"] == "text_generation_advanced"
        result = await flows.async_configure(form["flow_id"], {})
    assert result["reason"] == "reconfigure_successful"
    saved = entry.subentries["text-service"].data
    for key, value in {**service["data"], "name": "Renamed"}.items():
        assert saved[key] == value


@pytest.mark.asyncio
@pytest.mark.usefixtures("enable_custom_integrations")
async def test_only_arabic_model_defaults_to_matching_voice(hass, monkeypatch):
    """A single Arabic model needs no English voice or second submission."""
    from .test_lifecycle_contracts import account

    assert await async_setup_component(hass, "homeassistant", {})
    entry = account(hass)
    monkeypatch.setattr(
        config_flow.GroqApiClient,
        "async_list_models",
        AsyncMock(return_value=[model_from_api({"id": ORPHEUS_ARABIC_MODEL})]),
    )
    flows = hass.config_entries.subentries
    form = await flows.async_init(
        (entry.entry_id, "text_to_speech"), context={"source": "user"}
    )
    assert "vocal_directions" not in form["data_schema"].schema
    result = await flows.async_configure(form["flow_id"], {})
    assert result["type"] == "create_entry"
    (service,) = entry.subentries.values()
    assert service.data["model"] == ORPHEUS_ARABIC_MODEL
    assert service.data["voice"] in voice_options_for_model(ORPHEUS_ARABIC_MODEL)
    assert not service.data.get("vocal_directions")
