# Groq API review · 12 December 2026

Reviewed checkout `e16ea3b` against GroqCloud documentation. This is a static review with an isolated model discovery check. Account permissions, live responses and Home Assistant pipelines remain unverified.

## First release · restore model compatibility

1. **Restore camera analysis and OCR.** [Groq's vision guide](https://console.groq.com/docs/vision) lists Qwen 3.8 and limited-access Muse Spark Open. [Groq's catalogue](https://console.groq.com/docs/models) classifies both as preview. Use `qwen/qwen3.8-27b` as the preferred vision model when available. Keep GPT-OSS 20B as the default for text. Consolidate the two Scout defaults in [const.py](../custom_components/groq/const.py) and [model_registry.py](../custom_components/groq/model_registry.py). Refresh the fallback catalogue and [action selectors](../custom_components/groq/services.yaml) together. Test that they stay aligned.
2. **Respect account access.** [Groq's deprecations](https://console.groq.com/docs/deprecations) cover Scout and Qwen 3 32B in July, Llama 3.1 8B and 3.3 70B in August, and Qwen 3.6 in September 2026 for Free and Developer accounts. Preserve working enterprise selections. Remove retired defaults and stale suggestions, including Maverick which is absent from the current vision guide. Use [discovery](../custom_components/groq/config_flow.py) for new selections. A failed catalogue request alone should never invalidate saved settings.
3. **Retire Compound configuration.** [Groq's changelog](https://console.groq.com/docs/changelog) confirms both Compound systems shut down on 21 September 2026. Remove new setup options and update the [user guide](user-guide.md). Offer a service-specific repair for old settings. Suggest GPT-OSS 20B or 120B for text with optional [browser search](https://console.groq.com/docs/tool-use/overview). Require an explicit choice before enabling external search. There is no direct replacement for the whole tool set.
4. **Explain failures in Repairs.** [api.py](../custom_components/groq/api.py) recognises two permission codes and otherwise checks message fragments. Test code-only errors for `model_decommissioned`, `model_not_found` and `model_terms_required` from the [changelog](https://console.groq.com/docs/changelog). Distinguish changing model, checking access and accepting terms. A model-specific 403 can otherwise trigger account reauthentication.

### Reproducing the discovery gap

In an isolated Python check using the repository registry and a stand-in for the Home Assistant feature enum, I passed each ID alone to `model_from_api` and queried a registry with built-ins disabled, matching successful discovery in [config_flow.py](../custom_components/groq/config_flow.py).

| ID | Current inferred capabilities | Vision choices |
| --- | --- | --- |
| `qwen/qwen3.6-27b` | Text, structured outputs, tools, vision | 1 |
| `qwen/qwen3.8-27b` | Text only | 0 |
| `meta-models/muse-spark-open` | Text only | 0 |

Explicit image metadata can change this result. With only sparse entries for the new models, image setup can abort with `no_compatible_models`. Add tests for sparse and rich records, inactive models, discovery failure and existing enterprise entries.

## Next release · improve automation reliability

- **Apply model-specific image limits.** [Qwen 3.8](https://console.groq.com/docs/model/qwen/qwen3.8-27b) accepts three images. [Groq's vision guide](https://console.groq.com/docs/vision) gives a 20 MB request limit for image URLs and counts 2,048 tokens per Qwen image. [attachments.py](../custom_components/groq/attachments.py) allows four images and 20 MiB of source data. Check the encoded payload including history, base64 and prompt overhead. Test three versus four images and near-limit requests. Update the [README](../README.md). Three images alone consume 6,144 of the [published 8,000 free tokens per minute](https://console.groq.com/docs/rate-limits).
- **Separate strict and best-effort schema support.** [AI Task](../custom_components/groq/ai_task.py) requests strict mode for HA structures on any structured model and can retry some errors. [Groq](https://console.groq.com/docs/structured-outputs) lists Safeguard as best-effort only. Use strict mode for compatible schemas on GPT-OSS 20B/120B and Qwen 3.8. Validate required fields and closed objects, retain local validation and keep structured requests separate from streaming and tools.
- **Document a structured camera example.** Use the existing AI Task attachment and schema paths to return package presence and count from a doorbell snapshot. Test a real image with strict output before advertising the combination. [Qwen supports parallel function calls](https://console.groq.com/docs/tool-use/overview) and [adjustable reasoning](https://console.groq.com/docs/reasoning), so also test it separately for multi-device Assist commands. Keep the integration's existing execution limits.

### Speech

- **Make speech settings model-specific.** [Groq’s Orpheus guide](https://console.groq.com/docs/text-to-speech/orpheus) supports vocal directions only in English. `flow_schemas.py:511` offers the field for both models and `tts.py:647–727` builds the bracketed prefix independently of the model. `tts.py:537,619` also advertises both languages with English as the default on every entity. Derive the advertised and default language from the configured model so Assist offers the right voice. Hide the selector for Saudi Arabic and suppress saved or per-call directions before splitting text. Validate per-call voice overrides against the effective model too. Test switching models, a 200-character Arabic message and English Long TTS.
- **Verify native audio output before changing it.** The [API reference](https://console.groq.com/docs/api-reference) lists five formats, sample rate and speed, while the [model guide](https://console.groq.com/docs/text-to-speech/orpheus) says WAV only. `tts.py:750–758,864–894` trusts the requested format for direct playback. Check response bytes and sample rate on both models with short non-sensitive samples. If Groq returns WAV for a different requested format, convert those bytes locally or give a clear error when ffmpeg is missing. Preserve working native output and avoid a second paid request.
- **Keep the current Whisper models.** Both are supported. Turbo remains the low-latency transcription default and V3 handles English translation. The recorded-audio action already covers timestamps. If longer recordings are needed, add bounded overlapping chunks with transcript deduplication to that action first. Keep Assist lightweight and respect the [25 MB direct upload limit](https://console.groq.com/docs/speech-to-text).
