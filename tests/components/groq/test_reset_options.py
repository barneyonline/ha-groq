"""Service resets must survive legacy defaults and later unrelated edits."""

from unittest.mock import AsyncMock, patch

import pytest
from homeassistant.setup import async_setup_component

from custom_components.groq.ai_task import GroqAITaskEntity
from custom_components.groq.api import GroqApiClient, build_text_generation_payload
from custom_components.groq.model_registry import GroqModelRegistry
from custom_components.groq.subentries import service_data_for_type
from custom_components.groq.tts import GroqTTSEntity

from .test_groq import PCM_WAV_BYTES
from .test_lifecycle_contracts import (
    account,
    assist_request,
    call_generation_action,
    loaded_accounts,
    text_service,
    voice_service,
)

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.usefixtures("enable_custom_integrations"),
]


@pytest.fixture(autouse=True)
async def offline_configuration(hass):
    """Run the HA form manager without network or executable lookups."""
    assert await async_setup_component(hass, "homeassistant", {})
    with (
        patch(
            "custom_components.groq.config_flow.async_get_model_registry",
            return_value=GroqModelRegistry(),
        ),
        patch(
            "custom_components.groq.config_flow.async_ffmpeg_available",
            return_value=True,
        ) as ffmpeg,
    ):
        yield ffmpeg


@pytest.fixture
def text_config():
    service = text_service(model="openai/gpt-oss-20b")
    service["data"].pop("llm_hass_api")
    return service


def text_payload(hass, entry):
    (data,) = service_data_for_type(entry, "text_generation")
    task = GroqAITaskEntity(hass, entry, data, GroqApiClient(hass, api_key="test-key"))
    return build_text_generation_payload(task._text_generation_request("Hello"))


async def open_reconfigure(hass, entry, service_id):
    """Start a Home Assistant service reconfiguration."""
    return await hass.config_entries.subentries.async_init(
        (entry.entry_id, entry.subentries[service_id].subentry_type),
        context={"source": "reconfigure", "subentry_id": service_id},
    )


async def reconfigure(hass, entry, service_id, basic, advanced=None):
    """Submit a real service flow with Home Assistant's selector defaults."""
    flows = hass.config_entries.subentries
    form = await open_reconfigure(hass, entry, service_id)
    for control in basic:
        if control.startswith("reset_"):
            assert control in form["data_schema"].schema
    result = await flows.async_configure(form["flow_id"], basic)
    if advanced is not None:
        assert result["step_id"] == "text_generation_advanced"
        result = await flows.async_configure(result["flow_id"], advanced)
    assert result["reason"] == "reconfigure_successful"


@pytest.mark.parametrize(
    ("service", "field", "default"),
    [("text_to_speech", "speed", 1.0), ("text_generation", "temperature", 0.2)],
)
async def test_new_services_keep_numeric_defaults(hass, service, field, default):
    entry = account(hass)
    flows = hass.config_entries.subentries
    form = await flows.async_init((entry.entry_id, service), context={"source": "user"})
    assert f"reset_{field}" not in form["data_schema"].schema
    result = await flows.async_configure(form["flow_id"], {})
    assert result["type"] == "create_entry"
    (created,) = entry.subentries.values()
    assert created.data[field] == default


@pytest.mark.parametrize(
    ("field", "configured", "inherited"),
    [
        ("sample_rate", 48000, None),
        ("sample_rate", 48000, 16000),
        ("speed", 1.3, None),
        ("speed", 1.3, 0.9),
    ],
)
async def test_reset_voice_option_masks_account_option_after_rename(
    hass, field, configured, inherited
):
    voice = voice_service()
    voice["data"].update({"name": "Voice", field: configured})
    entry = account(
        hass,
        services=[voice],
        options={field: inherited} if inherited else {},
    )
    await reconfigure(hass, entry, "voice", {})
    assert entry.subentries["voice"].data[field] == configured
    control = f"reset_{field}"
    for change in ({control: True}, {"name": "Renamed"}):
        await reconfigure(hass, entry, "voice", change)
        saved = entry.subentries["voice"].data
        assert control not in saved
        if inherited is None:
            assert field not in saved
        client = GroqApiClient(hass, api_key="test-key")
        (data,) = service_data_for_type(entry, "text_to_speech")
        entity = GroqTTSEntity(hass, entry, client, data)
        assert entity.default_options[field] is None
        transport = AsyncMock(return_value=PCM_WAV_BYTES)
        with patch.object(client, "_request_audio", transport):
            assert await entity.async_get_tts_audio("Hello", "en") == (
                "wav",
                PCM_WAV_BYTES,
            )
            assert field not in transport.await_args.kwargs["json_payload"]
            if field == "sample_rate":
                transport.return_value = b"\xff\xff"
                await entity.async_get_tts_audio(
                    "Hello", "en", {"response_format": "mulaw"}
                )
                payload = transport.await_args.kwargs["json_payload"]
                assert payload["response_format"] == "mulaw"
                assert payload["sample_rate"] == 8000
    assert entry.options.get(field) == inherited


@pytest.mark.parametrize(
    "source", ["service", "account", "account_body", "service_body"]
)
async def test_basic_temperature_reset_survives_rename(hass, text_config, source):
    settings = {"temperature": 0}
    if source.endswith("_body"):
        settings = {
            "request_body_options": {"temperature": 0, "frequency_penalty": 0.2}
        }
    if source.startswith("service"):
        text_config["data"].update(settings)
        settings = {}
    entry = account(hass, services=[text_config], options=settings)
    await reconfigure(hass, entry, "text-service", {})
    assert text_payload(hass, entry)["temperature"] == 0
    if source != "service":
        assert "temperature" not in entry.subentries["text-service"].data
    for change in ({"reset_temperature": True}, {"name": "Renamed"}):
        await reconfigure(hass, entry, "text-service", change)
        assert "reset_temperature" not in entry.subentries["text-service"].data
        payload = text_payload(hass, entry)
        assert "temperature" not in payload
        if source.endswith("_body"):
            assert payload["frequency_penalty"] == 0.2
    await reconfigure(hass, entry, "text-service", {"temperature": 0.4})
    assert text_payload(hass, entry)["temperature"] == 0.4


@pytest.mark.parametrize("source", ["account", "account_body", "service_body"])
async def test_reset_text_fields_masks_account_defaults_after_rename(
    hass, text_config, source
):
    service = text_config
    service["data"].update(top_p=0.4, seed=0, stop="END")
    defaults = {"top_p": 0.7, "seed": 123, "stop": "OLD"}
    if source != "account":
        defaults = {
            "request_body_options": {
                **defaults,
                "max_completion_tokens": 50,
                "frequency_penalty": 0.2,
            }
        }
        if source == "service_body":
            service["data"].update(defaults)
            defaults = {}
    else:
        defaults["max_tokens"] = 50
    entry = account(hass, services=[service], data={"api_key": "test-key", **defaults})
    await reconfigure(
        hass,
        entry,
        "text-service",
        {"advanced_options": True},
        {"reset_options": ["top_p", "max_tokens", "seed"], "stop": ""},
    )
    for rename in (False, True):
        if rename:
            await reconfigure(hass, entry, "text-service", {"name": "Renamed"})
        payload = text_payload(hass, entry)
        assert (
            not {"max_tokens", "max_completion_tokens", "top_p", "seed", "stop"}
            & payload.keys()
        )
        if source != "account":
            assert payload["frequency_penalty"] == 0.2
    await reconfigure(
        hass,
        entry,
        "text-service",
        {"advanced_options": True},
        {"seed": 7, "max_tokens": 128, "top_p": 0.8, "stop": "NEW"},
    )
    payload = text_payload(hass, entry)
    assert payload["seed"] == 7
    assert payload["max_completion_tokens"] == 128
    assert "max_tokens" not in payload
    assert payload["top_p"] == 0.8
    assert payload["stop"] == "NEW"


@pytest.mark.parametrize("preference", [None, False])
async def test_text_advanced_preserves_effective_cache_preference(
    hass, text_config, preference
):
    service = text_config
    if preference is not None:
        service["data"]["prompt_caching"] = preference
    entry = account(
        hass, services=[service], options={"enabled_features": ["prompt_caching"]}
    )
    await reconfigure(
        hass, entry, "text-service", {"advanced_options": True}, {"stream": False}
    )
    assert entry.subentries["text-service"].data["prompt_caching"] is (
        preference is None
    )


async def test_new_service_reset_on_retry_suppresses_account_seed(hass):
    entry = account(hass, options={"seed": 5})
    flows = hass.config_entries.subentries
    form = await flows.async_init(
        (entry.entry_id, "text_generation"), context={"source": "user"}
    )
    flow_id = form["flow_id"]
    await flows.async_configure(flow_id, {"advanced_options": True})
    retry = await flows.async_configure(
        flow_id, {"seed": 9, "request_body_options": {"model": "invalid"}}
    )
    assert retry["errors"] == {"request_body_options": "reserved_request_body_option"}
    assert "reset_options" in retry["data_schema"].schema
    result = await flows.async_configure(
        flow_id, {"reset_options": ["seed"], "request_body_options": {}}
    )
    assert result["type"] == "create_entry"
    assert "seed" not in text_payload(hass, entry)


@pytest.mark.parametrize("clear_stop", [True, False])
async def test_reset_text_options_survives_validation_retry(
    hass, text_config, clear_stop
):
    text_config["data"].update(
        top_p=0.5,
        seed=0,
        stop="END",
        structured_outputs=False,
        schema={"type": "object"},
    )
    entry = account(hass, services=[text_config])
    flows = hass.config_entries.subentries
    form = await open_reconfigure(hass, entry, "text-service")
    flow_id = form["flow_id"]
    form = await flows.async_configure(flow_id, {"advanced_options": True})
    assert "reset_options" in form["data_schema"].schema
    form = await flows.async_configure(
        flow_id,
        {
            "reset_options": ["max_tokens", "seed"] + (["stop"] if clear_stop else []),
            **({} if clear_stop else {"stop": ""}),
            "request_body_options": {"model": "invalid"},
        },
    )
    assert form["errors"] == {"request_body_options": "reserved_request_body_option"}
    defaults = form["data_schema"]({})
    assert not {"max_tokens", "seed", "stop"} & defaults.keys()
    assert defaults["top_p"] == 0.5
    result = await flows.async_configure(
        flow_id, {"request_body_options": {}, "reset_options": ["top_p"]}
    )
    assert result["reason"] == "reconfigure_successful"
    saved = entry.subentries["text-service"].data
    assert not {"max_tokens", "seed", "stop", "top_p", "reset_options"} & saved.keys()
    assert saved["schema"] == {"type": "object"}


async def reset_sampling_options(hass, entry):
    """Clear the four numeric options through the two HA forms."""
    await reconfigure(
        hass,
        entry,
        "text-service",
        {"reset_temperature": True, "advanced_options": True},
        {"reset_options": ["seed", "top_p", "max_tokens"]},
    )


async def generation_payloads(hass, session):
    """Capture the actual request sent by each generation action."""
    for action in ("generate_text", "generate_structured"):
        await call_generation_action(hass, action, service_id="text-service")
        yield session.requests[-1][1]["json"]


@pytest.mark.parametrize("temperature", [3, "invalid", "nan"])
async def test_reset_invalid_service_defaults(hass, text_config, temperature):
    text_config["data"].update(temperature=temperature, seed="bad", top_p=-1)
    entry = account(hass, services=[text_config])
    await reconfigure(
        hass,
        entry,
        "text-service",
        {"reset_temperature": True, "advanced_options": True},
        {"reset_options": ["seed", "top_p"]},
    )
    assert not {"seed", "temperature", "top_p"} & text_payload(hass, entry).keys()


async def test_raw_service_options_mask_invalid_account_values_until_reset(
    hass, text_config
):
    text_config["data"].pop("max_tokens")
    settings = {
        "seed": 7,
        "temperature": 0.3,
        "top_p": 0.5,
        "max_completion_tokens": 40,
    }
    text_config["data"]["request_body_options"] = settings.copy()
    entry = account(
        hass,
        services=[text_config],
        options={
            "seed": "bad",
            "temperature": "nan",
            "top_p": "bad",
            "max_tokens": "bad",
        },
    )
    for reset in (False, True):
        if reset:
            await reset_sampling_options(hass, entry)
        async with loaded_accounts(hass, entry) as session:
            (data,) = service_data_for_type(entry, "text_generation")
            request = await assist_request(hass, entry, data)
            payloads = [
                build_text_generation_payload(request),
                text_payload(hass, entry),
            ]
            payloads.extend([body async for body in generation_payloads(hass, session)])
            for payload in payloads:
                assert "max_tokens" not in payload
                actual = {key: payload[key] for key in settings if key in payload}
                assert actual == ({} if reset else settings)


async def test_reset_suppresses_blank_account_body_seed(hass, text_config):
    text_config["data"]["seed"] = 7
    entry = account(
        hass, services=[text_config], options={"request_body_options": {"seed": ""}}
    )
    await reconfigure(
        hass,
        entry,
        "text-service",
        {"advanced_options": True},
        {"reset_options": ["seed"]},
    )
    assert entry.subentries["text-service"].data["seed"] is None
    assert "seed" not in text_payload(hass, entry)
    async with loaded_accounts(hass, entry) as session:
        async for payload in generation_payloads(hass, session):
            assert "seed" not in payload


async def test_service_tier_overrides_account_body_on_both_entities(hass, text_config):
    text_config["data"]["service_tier"] = "auto"
    entry = account(
        hass,
        services=[text_config],
        options={"request_body_options": {"service_tier": "flex"}},
    )
    async with loaded_accounts(hass, entry):
        (data,) = service_data_for_type(entry, "text_generation")
        request = await assist_request(hass, entry, data)
        assert build_text_generation_payload(request)["service_tier"] == "auto"
        assert text_payload(hass, entry)["service_tier"] == "auto"


async def test_form_and_requests_agree_on_completion_token_alias(hass, text_config):
    entry = account(hass, services=[text_config])
    await reconfigure(
        hass,
        entry,
        "text-service",
        {"advanced_options": True},
        {"request_body_options": {"max_completion_tokens": 20, "max_tokens": 999999}},
    )
    async with loaded_accounts(hass, entry) as session:
        async for payload in generation_payloads(hass, session):
            assert payload["max_completion_tokens"] == 20
            assert "max_tokens" not in payload
    payload = text_payload(hass, entry)
    assert payload["max_completion_tokens"] == 20
    assert "max_tokens" not in payload


@pytest.mark.parametrize("token_key", ["max_tokens", "max_completion_tokens"])
async def test_service_body_masks_excessive_account_limit(hass, text_config, token_key):
    text_config["data"].pop("max_tokens")
    text_config["data"]["request_body_options"] = {token_key: 20}
    entry = account(hass, services=[text_config], options={"max_tokens": 999999})
    async with loaded_accounts(hass, entry) as session:
        async for payload in generation_payloads(hass, session):
            assert payload[token_key] == 20
            assert payload.keys() & {"max_tokens", "max_completion_tokens"} == {
                token_key
            }


async def test_generation_actions_inherit_and_reset_sampling_options(hass, text_config):
    """Both generation actions follow inherited settings before and after a reset."""
    text_config["data"].pop("max_tokens")
    entry = account(
        hass,
        services=[text_config],
        options={
            "temperature": 0,
            "seed": 7,
            "request_body_options": {
                "top_p": 0.7,
                "max_completion_tokens": 20,
                "frequency_penalty": 0.3,
            },
        },
    )
    inherited = {"temperature": 0, "seed": 7, "top_p": 0.7, "max_completion_tokens": 20}
    for reset in (False, True):
        if reset:
            await reset_sampling_options(hass, entry)
            await reconfigure(hass, entry, "text-service", {"name": "Renamed"})
        async with loaded_accounts(hass, entry) as session:
            async for payload in generation_payloads(hass, session):
                assert "frequency_penalty" not in payload
                actual = {key: payload[key] for key in inherited if key in payload}
                assert actual == ({} if reset else inherited)


async def test_reset_only_inherited_text_options_survives_retry(hass, text_config):
    service = text_config
    service["data"].pop("max_tokens")
    entry = account(
        hass,
        services=[service],
        options={
            "seed": 0,
            "stop": "END",
            "request_body_options": {"top_p": 0.7, "max_completion_tokens": 20},
        },
    )
    basic = {"advanced_options": True}
    await reconfigure(hass, entry, "text-service", basic, {"stream": False})
    fields = {"seed", "stop", "max_tokens", "top_p"}
    assert not fields & entry.subentries["text-service"].data.keys()
    flows = hass.config_entries.subentries
    form = await open_reconfigure(hass, entry, "text-service")
    flow_id = form["flow_id"]
    form = await flows.async_configure(flow_id, basic)
    assert "reset_options" in form["data_schema"].schema
    retry = await flows.async_configure(
        flow_id,
        {
            "reset_options": sorted(fields),
            "request_body_options": {"model": "invalid"},
        },
    )
    assert retry["errors"] == {"request_body_options": "reserved_request_body_option"}
    assert "reset_options" not in retry["data_schema"].schema
    result = await flows.async_configure(flow_id, {"request_body_options": {}})
    assert result["reason"] == "reconfigure_successful"
    await reconfigure(hass, entry, "text-service", basic, {"stream": True})
    payload = text_payload(hass, entry)
    assert not (fields | {"max_completion_tokens"}) & payload.keys()


@pytest.mark.parametrize(("field", "default"), [("sample_rate", 16000), ("speed", 1.2)])
async def test_reset_only_inherited_voice_option_survives_retry(hass, field, default):
    voice = voice_service()
    voice["data"].update(name="Voice")
    entry = account(hass, services=[voice], options={field: default})
    await reconfigure(hass, entry, "voice", {"name": "Renamed"})
    assert field not in entry.subentries["voice"].data
    flows = hass.config_entries.subentries
    form = await open_reconfigure(hass, entry, "voice")
    control = f"reset_{field}"
    assert control in form["data_schema"].schema
    flow_id = form["flow_id"]
    retry = await flows.async_configure(
        flow_id, {control: True, "vocal_directions": "very warm"}
    )
    assert retry["errors"] == {"vocal_directions": "invalid_vocal_directions"}
    assert control not in retry["data_schema"].schema
    result = await flows.async_configure(flow_id, {"vocal_directions": "warm"})
    assert result["reason"] == "reconfigure_successful"
    await reconfigure(hass, entry, "voice", {"name": "New name"})
    (data,) = service_data_for_type(entry, "text_to_speech")
    client = GroqApiClient(hass, api_key="test-key")
    assert GroqTTSEntity(hass, entry, client, data).default_options[field] is None


@pytest.mark.parametrize(
    ("body", "basic", "advanced"),
    [
        ({"seed": 7}, {}, {"reset_options": ["seed"]}),
        ({"temperature": 0.2}, {"reset_temperature": True}, {}),
    ],
)
async def test_clearing_last_body_option_keeps_account_body_hidden(
    hass, text_config, body, basic, advanced
):
    text_config["data"].pop("max_tokens")
    text_config["data"]["request_body_options"] = body
    entry = account(
        hass,
        services=[text_config],
        options={"request_body_options": {"stop": "OLD", "frequency_penalty": 0.5}},
    )
    flows = hass.config_entries.subentries
    form = await open_reconfigure(hass, entry, "text-service")
    flow_id = form["flow_id"]
    await flows.async_configure(flow_id, {"advanced_options": True, **basic})
    retry = await flows.async_configure(
        flow_id,
        {**advanced, "browser_search": True, "structured_outputs": True},
    )
    assert retry["errors"] == {"browser_search": "browser_search_structured_output"}
    assert "reset_options" not in retry["data_schema"].schema
    result = await flows.async_configure(
        flow_id, {"browser_search": False, "structured_outputs": False}
    )
    assert result["reason"] == "reconfigure_successful"
    for edit in (None, {"name": "Renamed"}, {"advanced_options": True}):
        if edit:
            advanced = {} if "advanced_options" in edit else None
            await reconfigure(hass, entry, "text-service", edit, advanced)
        assert entry.subentries["text-service"].data["request_body_options"] == {}
        assert (
            not {"seed", "temperature", "stop", "frequency_penalty"}
            & text_payload(hass, entry).keys()
        )


async def test_tts_reset_ignores_sample_rate_in_text_request_body(hass):
    voice = voice_service()
    voice["data"].update(name="Voice", sample_rate=48000)
    entry = account(
        hass,
        services=[voice],
        options={"request_body_options": {"sample_rate": 16000}},
    )
    await reconfigure(hass, entry, "voice", {"reset_sample_rate": True})
    assert "sample_rate" not in entry.subentries["voice"].data
    form = await open_reconfigure(hass, entry, "voice")
    assert "reset_sample_rate" not in form["data_schema"].schema
    await hass.config_entries.subentries.async_configure(form["flow_id"], {})


@pytest.mark.parametrize("rate", [22050, 32000, 44100])
@pytest.mark.parametrize("available", [True, False])
async def test_ogg_sample_rate_retry_preserves_voice_and_format(
    hass, rate, available, offline_configuration
):
    """Let HA validate the selector, then correct only the incompatible rate."""
    offline_configuration.return_value = available
    entry = account(hass)
    flows = hass.config_entries.subentries
    form = await flows.async_init(
        (entry.entry_id, "text_to_speech"), context={"source": "user"}
    )
    retry = await flows.async_configure(
        form["flow_id"],
        {"voice": "troy", "response_format": "ogg", "sample_rate": rate},
    )
    assert retry["type"] == "form"
    assert retry["errors"] == {"sample_rate": "invalid_ogg_sample_rate"}
    assert "sample_rate" not in retry["data_schema"]({})
    assert not entry.subentries
    result = await flows.async_configure(retry["flow_id"], {"sample_rate": 24000})
    assert result["type"] == "create_entry"
    (voice,) = entry.subentries.values()
    assert voice.data["voice"] == "troy"
    assert voice.data["response_format"] == "ogg"
    assert voice.data["sample_rate"] == 24000
    await reconfigure(hass, entry, voice.subentry_id, {"reset_speed": True})
    updated = entry.subentries[voice.subentry_id]
    assert "speed" not in updated.data
    assert updated.data["response_format"] == "ogg"
    assert updated.data["sample_rate"] == 24000


@pytest.mark.parametrize("existing", [False, True])
async def test_ogg_rejects_inherited_rate_until_reset(hass, existing):
    voice = voice_service()
    voice["data"].update(name="Voice", response_format="wav")
    entry = account(
        hass,
        services=[voice] if existing else [],
        options={"sample_rate": 44100},
    )
    flows = hass.config_entries.subentries
    form = (
        await open_reconfigure(hass, entry, "voice")
        if existing
        else await flows.async_init(
            (entry.entry_id, "text_to_speech"), context={"source": "user"}
        )
    )
    retry = await flows.async_configure(form["flow_id"], {"response_format": "ogg"})
    assert retry["errors"] == {"sample_rate": "invalid_ogg_sample_rate"}
    assert "reset_sample_rate" in retry["data_schema"].schema
    await flows.async_configure(retry["flow_id"], {"reset_sample_rate": True})
    (saved,) = entry.subentries.values()
    assert saved.data["response_format"] == "ogg"
    assert saved.data["sample_rate"] is None
    await reconfigure(hass, entry, saved.subentry_id, {"name": "Renamed"})
    assert entry.subentries[saved.subentry_id].data["sample_rate"] is None
