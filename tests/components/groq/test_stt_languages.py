"""Regression coverage for STT language configuration and Assist requests."""

from unittest.mock import AsyncMock, Mock

import pytest
from homeassistant.components import stt, websocket_api
from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.service import async_get_all_descriptions
from homeassistant.helpers.translation import async_get_translations
from homeassistant.setup import async_setup_component

from custom_components.groq.api import GroqApiClient
from custom_components.groq.const import STT_LANGUAGE_OPTIONS, stt_language_default
from custom_components.groq.flow_schemas import speech_to_text_schema
from custom_components.groq.stt import GroqSTTEntity

from .test_foundation import DummyEntry, DummyHass
from .test_stt_prompt import account as stt_account
from .test_transport_architecture import Response, Session

LOCALES = """ar-SA bn-BD bg-BG ca-ES zh-CN zh-SG zh-TW hr-HR cs-CZ da-DK nl-NL nl-BE
en en-AU en-CA en-IN en-IE en-NZ en-ZA en-GB en-US et-EE tl-PH fi-FI fr-FR fr-BE
fr-CA fr-CH de-DE de-AT de-CH el-GR he-IL hi-IN hu-HU is-IS id-ID it-IT ja-JP
ko-KR lv-LV lt-LT ms-MY nb-NO fa-IR pl-PL pt-PT pt-BR ro-RO ru-RU sr-RS sk-SK
sl-SI es-ES es-AR es-CL es-CO es-MX es-US sv-SE ta-IN th-TH tr-TR uk-UA ur-PK vi-VN""".split()


def test_stt_selector_languages() -> None:
    """Offer every locale exactly once and distinguish regional variants."""
    assert sorted(option["value"] for option in STT_LANGUAGE_OPTIONS) == sorted(LOCALES)
    assert len({option["label"] for option in STT_LANGUAGE_OPTIONS}) == len(LOCALES)
    for option in STT_LANGUAGE_OPTIONS:
        if not option["value"].startswith("en"):
            assert " — " in option["label"]
    schema = speech_to_text_schema()
    for locale in LOCALES:
        assert schema({"language": locale})["language"] == locale
        assert stt_language_default(locale.lower().replace("-", "_")) == locale


@pytest.mark.parametrize(
    ("locale", "expected"),
    [
        ("sr-Latn", "sr-RS"),
        ("zh-Hans-SG", "zh-SG"),
        ("iw", "he-IL"),
        ("no", "nb-NO"),
        ("fil", "tl-PH"),
        ("en-XX", "en"),
        ("es", "es-ES"),
        ("pt", "pt-PT"),
        ("zh-Hant", "zh-TW"),
        ("pt_BR", "pt-BR"),
        ("ro", "ro-RO"),
        ("ro-RO", "ro-RO"),
        ("ro_RO", "ro-RO"),
        ("hu", "hu-HU"),
        ("hu-HU", "hu-HU"),
        ("hu_HU", "hu-HU"),
        ("pl", "pl-PL"),
        ("pl-PL", "pl-PL"),
        ("pl_PL", "pl-PL"),
        ("ca", "ca-ES"),
        ("ca-ES", "ca-ES"),
        ("ca_ES", "ca-ES"),
    ],
)
def test_stt_locale_defaults(locale: str, expected: str) -> None:
    """Use the closest supported locale for new and reconfigured services."""
    default = stt_language_default(locale)
    assert default == expected
    assert speech_to_text_schema(default_language=default)({})["language"] == expected
    assert (
        speech_to_text_schema({"language": expected}, default_language="en-US")({})[
            "language"
        ]
        == expected
    )


def test_existing_language_defaults_are_preserved():
    assert speech_to_text_schema()({})["language"] == "en-US"
    assert stt_language_default("xx-YY") == "en-US"
    assert (
        speech_to_text_schema({"language": "fr-FR"}, default_language="ro-RO")({})[
            "language"
        ]
        == "fr-FR"
    )


async def _setup_stt(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch, locale: str
) -> None:
    """Set up a real STT entry without fetching the model list."""
    monkeypatch.setattr(GroqApiClient, "async_list_models", AsyncMock(return_value=[]))
    assert await async_setup_component(hass, "homeassistant", {})
    entry = stt_account(hass, data={"language": locale})
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()


@pytest.mark.asyncio
@pytest.mark.usefixtures("enable_custom_integrations")
async def test_transcription_action_languages(
    hass: HomeAssistant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check the registered action and Home Assistant's translation fallback."""
    await _setup_stt(hass, monkeypatch, "ca-ES")

    descriptions = await async_get_all_descriptions(hass)
    fields = descriptions["groq"]["transcribe_audio"]["fields"]
    assert fields["timestamp_granularities"]["visible"] == {
        "field": "response_format",
        "value": "verbose_json",
    }
    selector = fields["language"]["selector"]["select"]
    assert selector == {"custom_value": True, "options": STT_LANGUAGE_OPTIONS}

    strings = await async_get_translations(hass, "ca", "services", ["groq"])
    prefix = "component.groq.services.transcribe_audio.fields."
    assert strings[prefix + "language.name"] == "Idioma"
    assert strings[prefix + "audio_file.name"] != "Audio File"
    assert strings["component.groq.services.clear_cache.name"] == "Clear Cache"

    labels = await async_get_translations(hass, "ca", "selector", ["groq"])
    for field in ("response_format", "timestamp_granularities"):
        select = fields[field]["selector"]["select"]
        key = select["translation_key"]
        for value in select["options"]:
            assert labels[f"component.groq.selector.{key}.options.{value}"]
    assert (
        labels["component.groq.selector.timestamp_granularities.options.word"]
        == "Paraula"
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("enable_custom_integrations")
@pytest.mark.parametrize(
    "locale", ["ca-ES", "pl-PL", "nb-NO", "ar-SA", "tl-PH", "pt-BR"]
)
async def test_assist_discovers_groq(
    locale: str,
    hass: HomeAssistant,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Discover the Groq STT entity through Home Assistant for a selected pipeline."""

    await _setup_stt(hass, monkeypatch, locale)

    entity_id = er.async_get(hass).async_get_entity_id("stt", "groq", "speech_stt")
    assert entity_id is not None
    connection = Mock(spec=websocket_api.ActiveConnection)
    stt.websocket_list_engines(
        hass,
        connection,
        {"id": 1, "type": "stt/engine/list", "language": locale.split("-")[0]},
    )
    connection.send_message.assert_called_once()
    result = connection.send_message.call_args.args[0]
    assert result["success"]
    supported = next(
        provider["supported_languages"]
        for provider in result["result"]["providers"]
        if provider["engine_id"] == entity_id
    )
    if locale == "pt-BR":
        assert set(supported) == {"pt-BR", "pt-PT"}
    else:
        assert supported == [locale]


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["whisper-large-v3", "whisper-large-v3-turbo"])
@pytest.mark.parametrize("use_configured_language", [False, True])
@pytest.mark.parametrize("locale", LOCALES)
async def test_assist_language_and_request(
    model: str, use_configured_language: bool, locale: str
) -> None:
    """Assist accepts the locale and the client sends the ISO language hint."""
    session = Session(Response(body=b'{"text":"Transcribed"}'))
    client = GroqApiClient(DummyHass(), api_key="fake", session=session)
    service = {"model": model}
    if use_configured_language:
        service["language"] = locale
    entity = GroqSTTEntity(DummyEntry(), service, client)
    assert locale in entity.supported_languages
    metadata = stt.SpeechMetadata(
        # A saved service hint takes precedence over a different pipeline language.
        language=(
            ("ja-JP" if locale == "en-US" else "en-US")
            if use_configured_language
            else locale
        ),
        format=stt.AudioFormats.WAV,
        codec=stt.AudioCodecs.PCM,
        bit_rate=stt.AudioBitRates.BITRATE_16,
        sample_rate=stt.AudioSampleRates.SAMPLERATE_16000,
        channel=stt.AudioChannels.CHANNEL_MONO,
    )
    assert entity.check_metadata(metadata)

    async def stream():
        yield b"\x00\x00" * 160

    result = await entity.async_process_audio_stream(metadata, stream())
    assert result.result is stt.SpeechResultState.SUCCESS
    assert result.text == "Transcribed"
    hint = "no" if locale == "nb-NO" else locale.split("-")[0]
    fields = session.calls[0][1]["data"]._fields
    assert [
        (header["name"], value)
        for header, _, value in fields
        if header["name"] == "language"
    ] == [("language", hint)]
