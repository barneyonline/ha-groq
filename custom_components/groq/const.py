"""Constants for Groq custom component."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

DOMAIN = "groq"
MAX_AUDIO_UPLOAD_BYTES = 25_000_000
RESPONSE_CHUNKS_PER_YIELD = 256
# Offload TTS preparation once the input spans a full scan block.
TTS_SCAN_BLOCK_CHARS = 64 * 1024
MAX_CONCURRENT_TOOL_CALLS = 8
NESTED_TOOL_SLOT_TIMEOUT = 5
MAX_TOOL_CALLS_PER_ROUND = 64
MAX_TOOL_ARGUMENT_CHARS = 2 * 1024 * 1024
CONF_API_KEY = "api_key"
CONF_MODEL = "model"
CONF_INPUT = "input"
CONF_VOICE = "voice"
CONF_RESPONSE_FORMAT = "response_format"
CONF_SAMPLE_RATE = "sample_rate"
CONF_SPEED = "speed"
CONF_VOCAL_DIRECTIONS = "vocal_directions"
CONF_URL = "url"
UNIQUE_ID = "unique_id"

CONF_BASE_URL = "base_url"
CONF_ADVANCED_OPTIONS = "advanced_options"
CONF_RESET_OPTIONS = "reset_options"
CONF_RESET_SAMPLE_RATE = "reset_sample_rate"
CONF_RESET_SPEED = "reset_speed"
CONF_RESET_TEMPERATURE = "reset_temperature"
TTS_RESET_FIELDS = {
    CONF_RESET_SAMPLE_RATE: CONF_SAMPLE_RATE,
    CONF_RESET_SPEED: CONF_SPEED,
}
CONF_ENABLED_FEATURES = "enabled_features"
CONF_ENTRY_ID = "entry_id"
CONF_PROMPT = "prompt"
CONF_SYSTEM_PROMPT = "system_prompt"
CONF_TEMPERATURE = "temperature"
CONF_MAX_TOKENS = "max_tokens"
CONF_TOP_P = "top_p"
CONF_STOP = "stop"
CONF_SEED = "seed"
RESETTABLE_ADVANCED_TEXT_OPTIONS = (CONF_MAX_TOKENS, CONF_TOP_P, CONF_STOP, CONF_SEED)
RESETTABLE_TEXT_OPTIONS = (CONF_TEMPERATURE, *RESETTABLE_ADVANCED_TEXT_OPTIONS)
RESETTABLE_SERVICE_OPTIONS = (*RESETTABLE_TEXT_OPTIONS, CONF_SAMPLE_RATE, CONF_SPEED)
CONF_SERVICE_TIER = "service_tier"
CONF_REASONING_EFFORT = "reasoning_effort"
CONF_REASONING_FORMAT = "reasoning_format"
CONF_INCLUDE_REASONING = "include_reasoning"
CONF_PROMPT_CACHING = "prompt_caching"
CONF_STREAM = "stream"
CONF_COMPOUND_BUILTIN_TOOLS = "compound_builtin_tools"
CONF_REQUEST_BODY_OPTIONS = "request_body_options"
CONF_SCHEMA = "schema"
CONF_SCHEMA_NAME = "schema_name"
CONF_STRICT = "strict"
CONF_STRUCTURED_OUTPUTS = "structured_outputs"
CONF_IMAGE_URL = "image_url"
CONF_IMAGE_ENTITY_ID = "image_entity_id"
CONF_RESULT_FORMAT = "result_format"
CONF_NAME = "name"
CONF_SERVICE_TYPE = "service_type"
CONF_SUBENTRY_ID = "subentry_id"
CONF_LANGUAGE = "language"

FEATURE_TEXT_GENERATION = "text_generation"
FEATURE_SPEECH_TO_TEXT = "speech_to_text"
FEATURE_TEXT_TO_SPEECH = "text_to_speech"
FEATURE_OCR = "ocr"
FEATURE_IMAGE_RECOGNITION = "image_recognition"
FEATURE_REASONING = "reasoning"
FEATURE_STRUCTURED_OUTPUTS = "structured_outputs"
FEATURE_PROMPT_CACHING = "prompt_caching"

SUPPORTED_FEATURES = (
    FEATURE_TEXT_GENERATION,
    FEATURE_SPEECH_TO_TEXT,
    FEATURE_TEXT_TO_SPEECH,
    FEATURE_IMAGE_RECOGNITION,
)

DEFAULT_ENABLED_FEATURES = (FEATURE_TEXT_TO_SPEECH,)
SETUP_FEATURES = (
    FEATURE_TEXT_GENERATION,
    FEATURE_SPEECH_TO_TEXT,
    FEATURE_TEXT_TO_SPEECH,
    FEATURE_IMAGE_RECOGNITION,
)

FEATURE_LABELS = {
    FEATURE_TEXT_GENERATION: "Text Generation",
    FEATURE_SPEECH_TO_TEXT: "Speech-to-Text",
    FEATURE_TEXT_TO_SPEECH: "Text-to-Speech",
    FEATURE_IMAGE_RECOGNITION: "Image Recognition",
}

FEATURE_SELECT_OPTIONS = [
    {"value": feature, "label": FEATURE_LABELS[feature]}
    for feature in SUPPORTED_FEATURES
]

ORPHEUS_ENGLISH_MODEL = "canopylabs/orpheus-v1-english"
ORPHEUS_ARABIC_MODEL = "canopylabs/orpheus-arabic-saudi"
MODELS = [ORPHEUS_ENGLISH_MODEL, ORPHEUS_ARABIC_MODEL]
VOICES = [
    "autumn",
    "diana",
    "hannah",
    "austin",
    "daniel",
    "troy",
    "abdullah",
    "fahad",
    "sultan",
    "lulwa",
    "noura",
    "aisha",
]
ENGLISH_ORPHEUS_VOICES = [
    "autumn",
    "diana",
    "hannah",
    "austin",
    "daniel",
    "troy",
]
ARABIC_ORPHEUS_VOICES = [
    "abdullah",
    "fahad",
    "sultan",
    "lulwa",
    "noura",
    "aisha",
]
TTS_VOICES_BY_MODEL = {
    ORPHEUS_ENGLISH_MODEL: ENGLISH_ORPHEUS_VOICES,
    ORPHEUS_ARABIC_MODEL: ARABIC_ORPHEUS_VOICES,
}
DEFAULT_MODEL = MODELS[0]
DEFAULT_VOICE = VOICES[0]
RESPONSE_FORMATS = ["wav", "mp3", "flac", "ogg", "mulaw"]
DEFAULT_RESPONSE_FORMAT = RESPONSE_FORMATS[0]
TTS_SAMPLE_RATES = [8000, 16000, 22050, 24000, 32000, 44100, 48000]
# Intersection of Groq's sample rates and the libopus encoder's input rates.
TTS_OGG_SAMPLE_RATES = (8000, 16000, 24000, 48000)
TTS_SAMPLE_RATE_OPTIONS = [
    {"value": sample_rate, "label": f"{sample_rate} Hz"}
    for sample_rate in TTS_SAMPLE_RATES
]
DEFAULT_TTS_SPEED = 1.0
DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_TTS_URL = f"{DEFAULT_BASE_URL}/audio/speech"

QWEN_VISION_MODEL = "qwen/qwen3.8-27b"
MUSE_VISION_MODEL = "meta-models/muse-spark-open"
VISION_MODELS = [QWEN_VISION_MODEL]
DEFAULT_VISION_MODEL = QWEN_VISION_MODEL

# Suggest public models offline. Enterprise models remain available on discovery.
TEXT_MODELS = [
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-safeguard-20b",
    QWEN_VISION_MODEL,
]
DEFAULT_TEXT_MODEL = TEXT_MODELS[0]
DEFAULT_TEXT_TEMPERATURE = 0.2

REASONING_MODELS = {*TEXT_MODELS, MUSE_VISION_MODEL, "qwen/qwen3-32b"}
PROMPT_CACHING_MODELS = {
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-safeguard-20b",
}
STRICT_STRUCTURED_OUTPUTS_MODELS = frozenset(
    {
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b",
        QWEN_VISION_MODEL,
        MUSE_VISION_MODEL,
    }
)
STRUCTURED_OUTPUTS_MODELS = {
    *STRICT_STRUCTURED_OUTPUTS_MODELS,
    "openai/gpt-oss-safeguard-20b",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "qwen/qwen3.6-27b",
}
COMPOUND_MODELS = frozenset({"groq/compound", "groq/compound-mini"})
# Except for Compound these IDs may still be active on enterprise contracts.
RETIRED_MODELS = frozenset(
    {
        *COMPOUND_MODELS,
        "meta-llama/llama-4-scout-17b-16e-instruct",
        "meta-llama/llama-4-maverick-17b-128e-instruct",
        "llama-3.1-8b-instant",
        "llama-3.3-70b-versatile",
        "qwen/qwen3-32b",
        "qwen/qwen3.6-27b",
    }
)
# Legacy service data can still contain an explicit tool allow-list.
COMPOUND_BUILTIN_TOOLS = (
    "web_search",
    "visit_website",
    "browser_automation",
    "code_interpreter",
    "wolfram_alpha",
)
COMPOUND_BUILTIN_TOOLS_REQUIRING_LATEST = (
    "visit_website",
    "browser_automation",
    "wolfram_alpha",
)
REASONING_EFFORT_OPTIONS = [
    {"value": "", "label": "Model default"},
    {"value": "none", "label": "None"},
    {"value": "default", "label": "Default"},
    {"value": "low", "label": "Low"},
    {"value": "medium", "label": "Medium"},
    {"value": "high", "label": "High"},
    {"value": "xhigh", "label": "Extra high"},
]
REASONING_FORMAT_OPTIONS = [
    {"value": "", "label": "Model default"},
    {"value": "hidden", "label": "Hidden"},
    {"value": "raw", "label": "Raw"},
    {"value": "parsed", "label": "Parsed"},
]
SERVICE_TIER_OPTIONS = [
    {"value": "", "label": "Groq default"},
    {"value": "auto", "label": "Auto"},
    {"value": "on_demand", "label": "On demand"},
    {"value": "flex", "label": "Flex"},
    {"value": "performance", "label": "Performance"},
]

STT_MODELS = [
    "whisper-large-v3-turbo",
    "whisper-large-v3",
]
DEFAULT_STT_MODEL = "whisper-large-v3-turbo"
# List the default locale first within each language for regional fallback.
STT_LANGUAGE_OPTIONS = [
    {"value": "ar-SA", "label": "Arabic (Saudi Arabia) — العربية (السعودية)"},
    {"value": "bn-BD", "label": "Bengali — বাংলা"},
    {"value": "bg-BG", "label": "Bulgarian — Български"},
    {"value": "ca-ES", "label": "Catalan — Català"},
    {"value": "zh-CN", "label": "Chinese (China) — 中文（中国）"},
    {"value": "zh-SG", "label": "Chinese (Singapore) — 中文（新加坡）"},
    {"value": "zh-TW", "label": "Chinese (Taiwan) — 中文（台灣）"},
    {"value": "hr-HR", "label": "Croatian — Hrvatski"},
    {"value": "cs-CZ", "label": "Czech — Čeština"},
    {"value": "da-DK", "label": "Danish — Dansk"},
    {"value": "nl-NL", "label": "Dutch (Netherlands) — Nederlands (Nederland)"},
    {"value": "nl-BE", "label": "Dutch (Belgium) — Nederlands (België)"},
    {"value": "en", "label": "English"},
    {"value": "en-AU", "label": "English (Australia)"},
    {"value": "en-CA", "label": "English (Canada)"},
    {"value": "en-IN", "label": "English (India)"},
    {"value": "en-IE", "label": "English (Ireland)"},
    {"value": "en-NZ", "label": "English (New Zealand)"},
    {"value": "en-ZA", "label": "English (South Africa)"},
    {"value": "en-GB", "label": "English (United Kingdom)"},
    {"value": "en-US", "label": "English (United States)"},
    {"value": "et-EE", "label": "Estonian — Eesti"},
    {"value": "tl-PH", "label": "Filipino — Tagalog"},
    {"value": "fi-FI", "label": "Finnish — Suomi"},
    {"value": "fr-FR", "label": "French (France) — Français (France)"},
    {"value": "fr-BE", "label": "French (Belgium) — Français (Belgique)"},
    {"value": "fr-CA", "label": "French (Canada) — Français (Canada)"},
    {"value": "fr-CH", "label": "French (Switzerland) — Français (Suisse)"},
    {"value": "de-DE", "label": "German (Germany) — Deutsch (Deutschland)"},
    {"value": "de-AT", "label": "German (Austria) — Deutsch (Österreich)"},
    {"value": "de-CH", "label": "German (Switzerland) — Deutsch (Schweiz)"},
    {"value": "el-GR", "label": "Greek — Ελληνικά"},
    {"value": "he-IL", "label": "Hebrew — עברית"},
    {"value": "hi-IN", "label": "Hindi — हिन्दी"},
    {"value": "hu-HU", "label": "Hungarian — Magyar"},
    {"value": "is-IS", "label": "Icelandic — Íslenska"},
    {"value": "id-ID", "label": "Indonesian — Bahasa Indonesia"},
    {"value": "it-IT", "label": "Italian — Italiano"},
    {"value": "ja-JP", "label": "Japanese — 日本語"},
    {"value": "ko-KR", "label": "Korean — 한국어"},
    {"value": "lv-LV", "label": "Latvian — Latviešu"},
    {"value": "lt-LT", "label": "Lithuanian — Lietuvių"},
    {"value": "ms-MY", "label": "Malay — Bahasa Melayu"},
    {"value": "nb-NO", "label": "Norwegian Bokmål — Norsk bokmål"},
    {"value": "fa-IR", "label": "Persian — فارسی"},
    {"value": "pl-PL", "label": "Polish — Polski"},
    {"value": "pt-PT", "label": "Portuguese (Portugal) — Português (Portugal)"},
    {"value": "pt-BR", "label": "Portuguese (Brazil) — Português (Brasil)"},
    {"value": "ro-RO", "label": "Romanian — Română"},
    {"value": "ru-RU", "label": "Russian — Русский"},
    {"value": "sr-RS", "label": "Serbian — Српски / Srpski"},
    {"value": "sk-SK", "label": "Slovak — Slovenčina"},
    {"value": "sl-SI", "label": "Slovenian — Slovenščina"},
    {"value": "es-ES", "label": "Spanish (Spain) — Español (España)"},
    {"value": "es-AR", "label": "Spanish (Argentina) — Español (Argentina)"},
    {"value": "es-CL", "label": "Spanish (Chile) — Español (Chile)"},
    {"value": "es-CO", "label": "Spanish (Colombia) — Español (Colombia)"},
    {"value": "es-MX", "label": "Spanish (Mexico) — Español (México)"},
    {"value": "es-US", "label": "Spanish (United States) — Español (Estados Unidos)"},
    {"value": "sv-SE", "label": "Swedish — Svenska"},
    {"value": "ta-IN", "label": "Tamil — தமிழ்"},
    {"value": "th-TH", "label": "Thai — ไทย"},
    {"value": "tr-TR", "label": "Turkish — Türkçe"},
    {"value": "uk-UA", "label": "Ukrainian — Українська"},
    {"value": "ur-PK", "label": "Urdu — اردو"},
    {"value": "vi-VN", "label": "Vietnamese — Tiếng Việt"},
]
STT_LANGUAGES = [option["value"] for option in STT_LANGUAGE_OPTIONS]
DEFAULT_STT_LANGUAGE = "en-US"
# Groq limits the prompt to 224 tokens and publishes no character limit. Four
# characters per token is an estimate; only Groq can count the tokens exactly.
MAX_STT_PROMPT_LENGTH = 896

VOCAL_DIRECTION_NONE = "__none__"
VOCAL_DIRECTION_OPTIONS = [
    {"value": VOCAL_DIRECTION_NONE, "label": "None"},
    {"value": "cheerful", "label": "Cheerful"},
    {"value": "friendly", "label": "Friendly"},
    {"value": "warm", "label": "Warm"},
    {"value": "professional", "label": "Professional"},
    {"value": "calm", "label": "Calm"},
    {"value": "excited", "label": "Excited"},
    {"value": "whisper", "label": "Whisper"},
    {"value": "dramatic", "label": "Dramatic"},
]

CONF_NORMALIZE_AUDIO = "normalize_audio"
CONF_ENABLE_LONG_TTS = "enable_long_tts"
CONF_CACHE_SIZE = "cache_size"
CONF_PROTECT_FREE_TIER = "protect_free_tier"
DEFAULT_CACHE_SIZE = 256
DEFAULT_PROTECT_FREE_TIER = True
DEFAULT_SYSTEM_PROMPT = (
    "You are a voice assistant for Home Assistant. Answer in plain text. "
    "Keep it simple and to the point."
)

GROQ_FREE_TIER_LIMITS = {
    ORPHEUS_ENGLISH_MODEL: {
        "requests_per_minute": 10,
        "requests_per_day": 100,
        "tokens_per_minute": 1200,
        "tokens_per_day": 3600,
    },
    ORPHEUS_ARABIC_MODEL: {
        "requests_per_minute": 10,
        "requests_per_day": 100,
        "tokens_per_minute": 1200,
        "tokens_per_day": 3600,
    },
}


def tts_sample_rates(output_format: str | None) -> Sequence[int]:
    """Return rates supported by both Groq and the local playback encoder."""
    return TTS_OGG_SAMPLE_RATES if output_format == "ogg" else TTS_SAMPLE_RATES


def normalize_enabled_features(
    enabled_features: Any,
    *,
    default: tuple[str, ...] = DEFAULT_ENABLED_FEATURES,
) -> list[str]:
    """Return known feature ids in stable order.

    Missing values are treated as the migration/default case. An explicit empty
    list remains empty so users can disable all optional feature surfaces.
    """
    if enabled_features is None:
        return list(default)

    if isinstance(enabled_features, str):
        requested = {enabled_features}
    else:
        try:
            requested = set(enabled_features)
        except TypeError:
            return list(default)

    return [feature for feature in SUPPORTED_FEATURES if feature in requested]


def entry_value(entry: Any, key: str, default: Any = None) -> Any:
    """Return effective account configuration with options taking precedence."""
    return entry.options.get(key, entry.data.get(key, default))


def enabled_features_from_entry(entry: Any) -> list[str]:
    """Return primary features enabled by effective options and service subentries."""
    configured = entry_value(entry, CONF_ENABLED_FEATURES)
    enabled = set(normalize_enabled_features(configured, default=()))
    enabled.update(
        service_type
        for subentry in (getattr(entry, "subentries", None) or {}).values()
        if isinstance((data := getattr(subentry, "data", {})), Mapping)
        and isinstance((service_type := data.get(CONF_SERVICE_TYPE)), str)
    )
    if configured is None and all(
        entry_value(entry, key) for key in (CONF_URL, CONF_MODEL, CONF_VOICE)
    ):
        enabled.add(FEATURE_TEXT_TO_SPEECH)
    return [feature for feature in SUPPORTED_FEATURES if feature in enabled]


def voice_options_for_model(model: str | None) -> list[str]:
    """Return valid Orpheus voices for a TTS model."""
    if not model:
        return list(VOICES)
    if model in TTS_VOICES_BY_MODEL:
        return list(TTS_VOICES_BY_MODEL[model])
    model_id = model.lower()
    if "arabic" in model_id or "saudi" in model_id:
        return list(ARABIC_ORPHEUS_VOICES)
    if "orpheus" in model_id:
        return list(ENGLISH_ORPHEUS_VOICES)
    return list(VOICES)


def _stt_locale_parts(language: str) -> tuple[str, str]:
    """Normalise language aliases and extract the region or script."""
    base, _, suffix = language.lower().replace("_", "-").partition("-")
    return {"no": "nb", "fil": "tl", "iw": "he"}.get(base, base), suffix


def stt_language_default(language: str | None, country: str | None = None) -> str:
    """Prefer an explicit locale, then the HA country, then the language default."""
    if not language:
        return DEFAULT_STT_LANGUAGE
    base, suffix = _stt_locale_parts(language)
    first_subtag = suffix.partition("-")[0]
    if base == "zh" and first_subtag == "hant":
        return "zh-TW"
    region = suffix.split("-")[-1].upper()
    for candidate in (region, (country or "").upper()):
        locale = f"{base}-{candidate}"
        if first_subtag == "hans" and locale == "zh-TW":
            continue
        if locale in STT_LANGUAGES:
            return locale
    for supported_language in STT_LANGUAGES:
        if supported_language.split("-", 1)[0] == base:
            return supported_language
    return DEFAULT_STT_LANGUAGE


def stt_language_hint(language: str) -> str:
    """Convert Home Assistant locales and custom action hints to Whisper codes."""
    base, _ = _stt_locale_parts(language)
    return "no" if base == "nb" else base
