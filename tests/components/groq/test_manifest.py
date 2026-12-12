from __future__ import annotations

import json
from pathlib import Path
import re
import tomllib

import yaml

from custom_components.groq.const import DOMAIN


def test_manifest_metadata_is_consistent() -> None:
    root = Path(__file__).resolve().parents[3]
    manifest = json.loads(
        (root / "custom_components" / "groq" / "manifest.json").read_text(
            encoding="utf-8"
        )
    )

    assert manifest["domain"] == "groq"
    assert manifest["domain"] == DOMAIN
    assert manifest["config_flow"] is True
    assert manifest["after_dependencies"] == ["assist_pipeline", "camera", "intent"]
    assert manifest["dependencies"] == ["conversation", "media_source"]
    assert manifest["integration_type"] == "service"
    assert manifest["iot_class"] == "cloud_polling"
    assert manifest["loggers"] == []
    assert manifest["quality_scale"] == "platinum"
    assert manifest["requirements"] == ["jsonschema==4.26.0"]
    assert "single_config_entry" not in manifest
    assert manifest["documentation"].endswith("ha-groq")
    assert manifest["issue_tracker"].endswith("ha-groq/issues")


def test_quality_scale_metadata_and_readme_badge_match() -> None:
    root = Path(__file__).resolve().parents[3]
    manifest = json.loads(
        (root / "custom_components" / "groq" / "manifest.json").read_text(
            encoding="utf-8"
        )
    )
    quality = yaml.safe_load((root / "quality_scale.yaml").read_text(encoding="utf-8"))
    readme = (root / "README.md").read_text(encoding="utf-8")

    assert manifest["quality_scale"] == "platinum"
    assert quality["metadata"] == {
        "assessment": "self-assessed",
        "home_assistant_reviewed": False,
        "rules_source": "https://developers.home-assistant.io/docs/core/integration-quality-scale/rules/",
        "rules_last_verified": "2026-07-17",
    }
    assert "Quality scale: Platinum" in readme


def test_strict_typing_gate_is_not_relaxed() -> None:
    """Prevent the self-assessed strict-typing evidence from drifting."""
    root = Path(__file__).resolve().parents[3]
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    mypy = config["tool"]["mypy"]

    assert mypy["strict"] is True
    assert mypy.get("follow_imports") != "skip"
    for option in (
        "disallow_untyped_defs",
        "disallow_incomplete_defs",
        "disallow_untyped_calls",
        "disallow_any_generics",
        "disallow_subclassing_any",
        "warn_return_any",
    ):
        assert mypy.get(option, True) is not False, option
    for override in mypy.get("overrides", []):
        assert not (
            any(module.startswith("homeassistant") for module in override["module"])
            and override.get("ignore_missing_imports")
        )


def test_hacs_minimum_homeassistant_version_is_declared() -> None:
    root = Path(__file__).resolve().parents[3]
    hacs = json.loads((root / "hacs.json").read_text(encoding="utf-8"))

    assert hacs["name"] == "Groq"
    assert hacs["render_readme"] is True
    assert hacs["homeassistant"] == "2026.12.0"
    assert hacs["content_in_root"] is False


def test_translation_domain_matches_component_domain() -> None:
    """Guard against requesting translations for display name 'Groq'."""
    root = Path(__file__).resolve().parents[3]
    component_dir = root / "custom_components" / DOMAIN
    manifest = json.loads((component_dir / "manifest.json").read_text(encoding="utf-8"))

    assert component_dir.name == DOMAIN
    assert manifest["domain"] == DOMAIN
    assert manifest["domain"].islower()
    assert (component_dir / "strings.json").is_file()
    assert (component_dir / "translations" / "en.json").is_file()


def test_service_icons_cover_all_actions() -> None:
    """Ensure every service action has a UI icon translation."""
    root = Path(__file__).resolve().parents[3]
    component_dir = root / "custom_components" / DOMAIN
    icons = json.loads((component_dir / "icons.json").read_text(encoding="utf-8"))
    services = yaml.safe_load(
        (component_dir / "services.yaml").read_text(encoding="utf-8")
    )

    assert set(icons["services"]) == set(services)
    for service_id, icon in icons["services"].items():
        assert icon["service"].startswith("mdi:"), service_id


def _leaf_paths(value: object, prefix: str = "") -> set[str]:
    if isinstance(value, dict):
        paths: set[str] = set()
        for key, item in value.items():
            paths |= _leaf_paths(item, f"{prefix}.{key}" if prefix else key)
        return paths
    return {prefix}


def _leaf_values(value: object, prefix: str = "") -> dict[str, str]:
    if isinstance(value, dict):
        values: dict[str, str] = {}
        for key, item in value.items():
            values.update(_leaf_values(item, f"{prefix}.{key}" if prefix else key))
        return values
    return {prefix: str(value)}


def _placeholders(value: str) -> set[str]:
    return set(re.findall(r"\{[^{}]+\}", value))


# These locales use Home Assistant's English fallback outside the STT controls.
STT_ONLY_LOCALES = frozenset(
    "ar bn ca es-419 fa he hi hr id is ja ko ms pt ru sk sl sr sr-Latn ta th tl tr uk ur vi zh-Hans zh-Hant".split()
)


def test_supported_translation_locales_are_declared() -> None:
    root = Path(__file__).resolve().parents[3]
    translation_dir = root / "custom_components" / DOMAIN / "translations"

    assert {path.stem for path in translation_dir.glob("*.json")} == {
        *STT_ONLY_LOCALES,
        "bg",
        "cs",
        "da",
        "de",
        "el",
        "en",
        "en-AU",
        "en-CA",
        "en-IE",
        "en-NZ",
        "en-US",
        "es",
        "et",
        "fi",
        "fr",
        "hu",
        "it",
        "lt",
        "lv",
        "nb",
        "nl",
        "pl",
        "pt-BR",
        "ro",
        "sv",
    }


def test_form_errors_are_available_in_their_own_flow() -> None:
    """Home Assistant looks up each flow's errors in a separate namespace."""
    component = Path(__file__).resolve().parents[3] / "custom_components" / DOMAIN
    source = json.loads((component / "strings.json").read_text(encoding="utf-8"))
    services = source["config_subentries"]
    assert {
        "invalid_ogg_sample_rate",
        "invalid_sample_rate",
        "invalid_response_format",
        "invalid_speed",
    } <= services["text_to_speech"]["error"].keys()
    assert {
        "invalid_response_format",
        "invalid_request_body_options",
        "browser_search_structured_output",
        "unsupported_browser_search_model",
    } <= services["text_generation"]["error"].keys()
    assert {
        "invalid_auth",
        "cannot_connect",
        "duplicate_api_key",
        "unknown",
    } <= source["options"]["error"].keys()


def test_supported_translations_match_strings_json() -> None:
    root = Path(__file__).resolve().parents[3]
    component_dir = root / "custom_components" / DOMAIN
    source = json.loads((component_dir / "strings.json").read_text(encoding="utf-8"))
    source_paths = _leaf_paths(source)
    source_values = _leaf_values(source)

    translation_files = sorted((component_dir / "translations").glob("*.json"))

    assert translation_files
    for translation_file in translation_files:
        translated = json.loads(translation_file.read_text(encoding="utf-8"))
        translated_paths = _leaf_paths(translated)
        translated_values = _leaf_values(translated)

        if translation_file.stem.split("-")[0] != "en":
            for key in ("name", "description"):
                assert (
                    translated["services"]["transcribe_audio"][key]
                    != source["services"]["transcribe_audio"][key]
                ), translation_file.name

        expected = source_paths
        if translation_file.stem in STT_ONLY_LOCALES:
            expected = {
                key
                for key in source_paths
                if key.startswith(
                    (
                        "config_subentries.speech_to_text.",
                        "entity.stt.",
                        "services.transcribe_audio.",
                        "selector.transcription_format.",
                        "selector.timestamp_granularities.",
                    )
                )
            }
        assert translated_paths == expected, translation_file.name
        assert all(
            value.strip() for value in translated_values.values()
        ), translation_file.name
        for path in translated_paths:
            source_value = source_values[path]
            assert _placeholders(translated_values[path]) == _placeholders(
                source_value
            ), f"{translation_file.name}:{path}"
