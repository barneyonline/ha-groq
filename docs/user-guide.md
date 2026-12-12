# Groq user guide

[README](../README.md) · [Project wiki](https://github.com/barneyonline/ha-groq/wiki)

This guide contains the full configuration, action, usage and troubleshooting reference.

- [Supported functionality](#supported-functionality)
- [Installation](#installation)
- [Requirements](#requirements)
- [Configuration](#configuration)
- [Speech transcription and translation](#speech-transcription-and-translation)
- [Usage sensors](#usage-sensors)
- [Streaming and browser search](#streaming-and-browser-search)
- [Known limitations](#known-limitations)
- [Troubleshooting](#troubleshooting)
- [Removal](#removal)
- [Useful links](#useful-links)

Groq is a cloud API service for fast language, speech, and vision models. This Home Assistant custom integration connects a Groq account to Assist, AI Tasks, speech-to-text, text-to-speech, image analysis, and response actions.

> [!IMPORTANT]
> This is an unofficial community project. It is not affiliated with, endorsed by, or supported by Groq.
>
> Feature availability, model availability, rate limits, token limits, and billing behavior are controlled by Groq and can vary by account, project, and model.

The Platinum quality-scale label is a repository self-assessment against the current Home Assistant integration quality rules. As a custom integration, ha-groq is not reviewed, security audited, maintained, or supported by the Home Assistant project. The rule-by-rule evidence is tracked in [`quality_scale.yaml`](../quality_scale.yaml).

## Supported Functionality

This integration supports Groq cloud accounts. It does not discover or control physical devices.

Supported Home Assistant platforms:

- `conversation`: Assist conversation agents backed by configured Groq text generation services.
- `ai_task`: data generation tasks for services and automations that need structured output.
- `stt`: speech-to-text entities for Home Assistant voice pipelines.
- `tts`: text-to-speech entities for `tts.speak`.
- `sensor`: optional usage diagnostics on Text Generation and Image Recognition devices.

Provided response actions:

- `groq.generate_text`: generate a text response.
- `groq.generate_structured`: generate JSON or schema-shaped output.
- `groq.analyze_image`: ask a question about a camera image, media image, local image, or image URL.
- `groq.extract_text_from_image`: OCR-style text extraction from an image.
- `groq.transcribe_audio`: transcribe a local or media-source audio file, optionally returning timestamps and speech-quality metadata.
- `groq.translate_audio`: translate recorded speech into English using Whisper Large V3.
- `groq.clear_cache`: clear the local response cache for a Groq account.
- `groq.list_models`: list models visible to a Groq account.

Camera inputs honor the invoking Home Assistant user's entity read permissions.
Media-source and direct local-path inputs are restricted to administrators because
they are resolved with Home Assistant process privileges. Assist and AI Task
requests share one image budget across current input and retained history.
Qwen 3.8 accepts three images, Muse Spark Open accepts five and other models
default to four. Each attachment can be up to 10 MiB. The integration checks
the 20 MB request limit after encoding, including text and history. Base64
expansion leaves less than 15 MB for source images. Current images take priority, followed
by the most recent history. A historical message keeps its text when its images
would exceed the remaining budget. The integration checks the attachment count
first and validates file metadata before reading image data.

The integration does not provide custom automation triggers or conditions. Use standard Home Assistant entity, event, template, and other built-in automation triggers and conditions with Groq entities and actions.

Each configured Groq service creates its own Home Assistant device and the relevant entity for that platform. Text generation services can create Assist and AI Task entities. Speech-to-text and text-to-speech services create STT and TTS entities.

## Installation

### Marketplace

1. Open **Settings → Marketplace**.
2. Search for Groq under **Integrations** and install it.
3. Restart Home Assistant if prompted.
4. Go to **Settings → Devices & services → Add integration → Groq**.

[![Open Groq in the Home Assistant Marketplace](https://my.home-assistant.io/badges/marketplace_repository.svg)](https://my.home-assistant.io/redirect/marketplace_repository/?owner=barneyonline&repository=ha-groq&category=integration)

### Manual

1. Copy `custom_components/groq` into your Home Assistant `custom_components` directory.
2. Restart Home Assistant.
3. Go to Settings -> Devices & services -> Add integration -> Groq.

## Requirements

- Home Assistant `2026.12.0` or newer.
- A Groq API key from [Groq Console](https://console.groq.com/).
- Network access from Home Assistant to `https://api.groq.com`.
- Optional: `ffmpeg` on the Home Assistant host if you enable TTS audio normalization, Long TTS, or processed playback conversion.

This integration does not use Home Assistant application credentials or OAuth. Groq API keys act as account or project credentials. Use separate Groq keys when you want separate projects, billing pools, environments, or rate-limit isolation.

## Configuration

You can add more than one Groq account. The integration prevents adding the same API key twice.

Initial account setup asks for:

- Name: friendly name for this Groq account in Home Assistant.
- Groq API key: secret key used for Groq API requests. The key is stored by Home Assistant and redacted from diagnostics.

After adding an account, open the Groq integration page and add one or more services:

- Text Generation: name, model, system prompt, temperature, free-tier protection, and optional additional request options.
- Speech-to-Text: name, model, language hint, optional vocabulary and context, and free-tier protection.
- Text-to-Speech: name, model, voice, output format, optional sample rate, optional speed, optional English vocal directions, optional audio normalization, optional Long TTS, and free-tier protection.
- Image Recognition: name, model, system prompt, local response cache, and free-tier protection.

Additional Text Generation options include max completion tokens, top P, stop sequences, seed, service tier, streaming, reasoning options, local response caching, structured output schema, strict schema mode, and additional Groq request body options.

When reconfiguring Text Generation, select **Use default temperature** to let the model choose its temperature. Under additional request options, use **Restore defaults for** to remove saved values for max completion tokens, top P, seed or stop sequences. A reset takes precedence over values on the same form, including matching additional request body options. Generation actions inherit these settings from the service or, if unset, the account. Explicit action values for these fields override saved body options. Enter one stop sequence per line. In a YAML action, pass a list for multiple sequences. An explicit string is one sequence, including any line breaks.

Under Text-to-Speech, select **Use default sample rate** or **Use default speed** to clear a saved override. If your account still provides speech without a separate Text-to-Speech service, these reset controls appear in the account options. OGG accepts 8000, 16000, 24000 or 48000 Hz. If you override another format with OGG for one announcement, Home Assistant keeps the service’s sample rate. Supply a compatible rate such as `sample_rate: 48000` in the same call if needed. If a service inherits an incompatible account rate, choose a supported rate or select **Use default sample rate** during setup. An older OGG service with an incompatible saved rate uses the default until you reconfigure it. MULAW samples are delivered in a WAV container so Home Assistant can read the sample rate during conversion. After a reset, native MULAW requests use 8000 Hz because the raw audio has no rate header. Other formats omit the sample rate.

Schema Name, Schema and Strict appear while Structured Outputs is enabled for a compatible model. Disabling Structured Outputs preserves the saved schema, name and strictness for reuse. Switching to a model without Structured Outputs support clears those settings.

Include Reasoning appears when Reasoning Format is set to **Model default**. Selecting an explicit format hides the toggle and preserves its saved setting for when you return to **Model default**.

[View the advanced Text Generation form in Home Assistant 2026.11.](images/text-generation-advanced-ha-2026-11.png)

Local response caching is opt-in per configured service. Disabling it for one service remains effective when another service enables caching. Matching text and vision cache misses share any Groq request already in flight. Responses expire and share a 16 MiB serialized-content budget per account, with a 1 MiB limit per response. Large cache operations wait for one of eight executor slots in the loaded account runtime. Speech audio caches share a separate 64 MiB account budget in addition to their configured item limits. These caches are local to Home Assistant and are distinct from Groq's provider-side prompt caching.

For Image Recognition, the cache compares the captured image or file contents. For remote images the cache uses the URL. Leave caching off if an image changes at the same URL and every call needs a fresh result.

Explicit action arguments override service defaults. Omitted structured-output fields inherit the configured schema name and strictness. Structured results are validated locally before being returned or cached, including JSON fallback for models without native schema output. AI Task text and object selectors with multiple values return lists.

### Choosing a replacement model

Groq retired Compound and Compound Mini. For a text service, try GPT-OSS 20B
or 120B and enable browser search separately if you need it. Review any
advanced request options saved for Compound before using another model.
For image recognition or an Assist agent with photos, select Qwen 3.8 27B
(`qwen/qwen3.8-27b`, preview) when available. Each image uses 2,048 input
tokens on this model. To use Home Assistant tools with images, select the
appropriate tool set in the Text Generation service and expose only the
entities you want Assist to control.

After successful model discovery at setup or a `groq.list_models` refresh,
check **Settings → System → Repairs** for services using retired models.
Existing selections remain unchanged, including legacy models still available
to enterprise accounts. Reconfigure the affected service and review any
model overrides in your automations. See [Groq's model lifecycle](https://console.groq.com/docs/deprecations).

### Structured camera analysis

These examples use Qwen 3.8 preview. They have been tested with simulated
Groq responses. Confirm the results with your account before relying on
this combination in automations.

For a Text Generation service with an AI Task entity, use the
[Home Assistant Generate data action](https://www.home-assistant.io/integrations/ai_task/).
Choose your entity and camera. The action returns the fields in `delivery.data`.

```yaml
action: ai_task.generate_data
data:
  entity_id: ai_task.groq
  task_name: delivery
  instructions: Check for delivery parcels and count them.
  attachments:
    - media_content_id: media-source://camera/camera.front_door
      media_content_type: image/jpeg
  structure:
    present:
      required: true
      selector:
        boolean:
    parcel_count:
      required: true
      selector:
        number:
          min: 0
          max: 100
          step: 1
response_variable: delivery
```

With an Image Recognition service configured for Qwen 3.8, replace the service
and camera IDs below. The condition uses the validated parcel count.

```yaml
sequence:
  - action: groq.analyze_image
    data:
      service_id: YOUR_IMAGE_SERVICE_ID
      camera_entity_id: camera.front_door
      prompt: Count visible delivery parcels at the door.
      schema_name: delivery
      strict: true
      schema:
        type: object
        properties:
          parcel_count:
            type: integer
        required: [parcel_count]
        additionalProperties: false
    response_variable: delivery
  - condition: template
    value_template: "{{ delivery.data.parcel_count > 0 }}"
  - action: persistent_notification.create
    data:
      message: "Possible delivery of {{ delivery.data.parcel_count }} parcels."
```

Without a schema, the action continues to return text. Strict schemas require
every property to be required and every object to set `additionalProperties`
to false. Use best-effort mode for optional properties or Safeguard text
requests. The integration validates the result locally in either mode.
Validation checks the response structure. A camera interpretation can still be wrong.

### Home Assistant tools in Assist

In the Text Generation service, choose which tool sets its Assist agent can use.

- **Device control** lets Assist control exposed entities. Use it for shared
  pipelines, including voice satellites and non-admin users.
- **Home Assistant (admin only)** adds management tools for setup and
  troubleshooting. Use it on a dedicated agent that you access as an
  administrator. Selecting it alongside **Device control** requires an
  administrator for the entire agent. A voice satellite without a signed-in
  user or a non-admin user will get a conversation error.

Clear the selection to disable Home Assistant tools and keep the other Text
Generation settings.

## Speech transcription and translation

Select one of the 44 transcription languages
in the Groq Speech-to-Text service. Match it to the Assist pipeline because
the saved service language overrides the pipeline language. For multilingual
households, configure a separate service for each spoken language.

The `groq.transcribe_audio` action offers the same choices. Its optional
`language` field overrides the service for that recording. For example,
Catalan (`ca-ES`) sends `ca`, Brazilian Portuguese (`pt-BR`) sends `pt`,
and Norwegian Bokmål (`nb-NO`) sends `no` to Whisper.

Use **Vocabulary and context** in the Speech-to-Text service for names and terms
Whisper should spell correctly, for example
`The conversation is about Home Assistant, Zigbee, and Philips Hue.` Write it in the
language you speak and keep it short: Groq reads at most 224 tokens, and the form
accepts up to 896 characters as an estimate of that limit. The text is a hint that
guides spelling and style, not a command or a guaranteed word list. Do not list
commands: Whisper can output words from this text during silence or unclear speech,
and Assist may then act on them. Assist pipelines
and `groq.transcribe_audio` use it automatically. A `prompt` in the action replaces
it for that call, and an empty `prompt` sends none. `groq.translate_audio` ignores
the saved text because Groq expects translation prompts in English; pass an English
`prompt` in the action instead.

### Long recordings

For a local file up to 64 MiB and 30 minutes, use the following action.
Home Assistant needs local ffmpeg. It decodes audio locally before sending
overlapping ten-minute WAV chunks to Groq in order. Overlap can increase
cost, and the merged transcript may repeat or omit words at boundaries.
Use the default JSON format without timestamps. This option applies only
to transcription of recordings.

```yaml
action: groq.transcribe_audio
data:
  service_id: YOUR_STT_SERVICE_ID
  audio_path: /config/www/recording.m4a
  long_recording: true
response_variable: transcript
```

### Timestamps and translation

Existing `groq.transcribe_audio` calls keep their text response. Select
`response_format: verbose_json` to also return the provider's detected language,
duration, segments, and words when supplied. `timestamp_granularities` accepts
`word`, `segment`, or both and requires `verbose_json`. Segment metadata includes
`avg_logprob`, `compression_ratio`, and `no_speech_prob`; these are diagnostic
indicators, not guarantees of recognition accuracy. The Assist STT pipeline
continues to receive plain text.

```yaml
action: groq.transcribe_audio
data:
  service_id: YOUR_STT_SERVICE_ID
  audio_path: /config/www/recording.wav
  response_format: verbose_json
  timestamp_granularities:
    - word
    - segment
response_variable: transcript
```

`groq.translate_audio` uses the selected STT service's account and rate-limit
protection but defaults to `whisper-large-v3`, even when that service normally uses
Turbo. Translation produces English text only; it does not accept a language
selector or timestamp options. Both audio actions retain the existing administrator
and allowed-path restrictions. The default upload ceiling is 25 MB including any WAV header.

```yaml
action: groq.translate_audio
data:
  service_id: YOUR_STT_SERVICE_ID
  audio_path: /config/www/recording.wav
response_variable: translation
```

## Usage sensors

Text Generation and Image Recognition devices have seven diagnostic sensors,
disabled by default. Enable the ones you want from the device's entity list:
successful generation requests, last input/output/total tokens, last cached input
tokens, last response time, and last provider cache hit rate.

Measurements cover only completed generation requests made by this integration,
including Assist tool rounds, AI Tasks, and image actions. They do not represent
organization-wide usage, billed cost, or STT/TTS usage. Local response-cache hits
make no request and do not increment the counter. Groq provider cache hits still
count as requests. Counters reset on integration reload or Home Assistant restart;
missing provider measurements remain unknown. Updates are pushed without polling
or extra API calls, and sensors retain no prompts, responses, or source URLs.

The response-time sensor uses Groq’s reported processing time. For elapsed time
inside the integration, download the account diagnostics and open
`summary.operation_timings`. Each operation shows its attempt count, last
duration and longest duration in seconds since setup.

Timing covers Assist, AI Tasks, speech recognition and synthesis, plus six
actions — `generate_text`, `generate_structured`, `analyze_image`,
`extract_text_from_image`, `transcribe_audio` and `translate_audio`.
Account maintenance actions (`clear_cache` and `list_models`, including
manual refreshes) do not produce timings.

Action timing begins once the integration selects an account. Earlier routing errors
are excluded. Timings include failures and cancellations after selection,
local cache hits, network waits and local work such as audio conversion.
Assist timing includes tool rounds. Speech recognition includes
receiving the input stream. Speech synthesis ends before playback. Calls handled
entirely by Home Assistant’s own cache never reach the integration.

Timing data is grouped by operation across the account and contains no request
content. To check for repeated setup, look at `summary.setup`. It shows how
many times setup started and completed, plus the last start time in UTC.
These counts include retries and reloads. They reset when Home Assistant
restarts or the account is removed.

The `setup_catalogue` measurement covers discovery for the loaded runtime.
Earlier failed attempts count toward `summary.setup`, but their individual
durations are discarded. The integration allows eight seconds for this check
during setup. If it times out, Home Assistant retries setup automatically.
Normal requests keep their existing timeouts.

Renaming a usage sensor updates its entity ID in place and preserves its
measurements and update subscription. Updates stop when Home Assistant unloads
the sensor or its account.

## Streaming and browser search

Streaming Assist now works with Home Assistant tools enabled. Text arrives while
Groq generates it; local tool calls execute only after the full response has
arrived and the complete arguments and exposed tool names have been validated.
Assist and AI Task cap each round at 64 local tool calls and 2,097,152 total
JSON argument characters. Each Groq account runs up to eight tool calls
across all concurrent turns. A nested call can report that the account is busy
when its inherited tool context indicates a wait cycle or when a slot stays
unavailable for five seconds. A custom tool that starts a turn in the background
can pass along that context while it holds a slot.
Assist and AI Task reject the entire batch when a response reports truncation or a tool call has missing or malformed arguments. A tool with no parameters still needs an empty JSON object as its arguments.
The last round is reserved for an answer. Provider-side browser search remains
available on that round when enabled.

For GPT-OSS 20B and 120B, enable **Browser search** in a Text
Generation service's additional options. It is off by default. `groq.generate_text`
also accepts a `browser_search` boolean to override the service default. Browser
search can coexist with exposed HA tools on compatible models, but cannot be used
with structured output or a structured AI Task. Searches bypass the local response
cache. Groq may charge for server-side tools and browsing can increase latency.

Text action responses include `citations`, a list of `{url, title}` source objects
when Groq supplies annotations or search results. The same sources are retained
in Assist conversation trace metadata, including streamed responses. Source URLs
are not added to spoken replies.

## Rate-limit diagnostics

Download account diagnostics to inspect `summary.rate_limits`. The latest
reported quota headers may come from different services over time. HTTP 429
counts since setup distinguish input and output tokens per minute when Groq
identifies the limit. Other rejections are grouped under `other`. A combined
token allowance does not establish separate input and output quotas.

## Known Limitations

- This is a cloud integration and will not work without internet access to Groq.
- Groq can change model availability, limits, and request option support outside this integration.
- Some additional options work only on models that support them. The setup flow validates known model capabilities where possible.
- TTS input is limited by Groq Orpheus model limits. Enable the Long TTS option to split longer announcements and stitch them with `ffmpeg`; this uses more CPU and more Groq request quota. Processed audio output is limited to 64 MiB. Concurrent Long TTS announcements share a 250 MiB temporary file budget per Groq entry. Up to 32 distinct requests can wait for a speech worker. Identical requests share one queue slot. Requests that exceed either limit fail locally. Without Long TTS, overly long requests are blocked locally.
- Each Orpheus service advertises its configured language in Assist. Saudi Arabic voices ignore vocal directions. The available format settings are WAV, MP3, FLAC, OGG and MULAW. Groq’s Orpheus guide only guarantees WAV. The integration requests the selected format for single-part announcements. If the response has a recognizable header for a different format or the WAV sample rate differs from the one requested, local ffmpeg converts that response without another Groq request. When audio normalization or Long TTS is enabled, the integration asks Groq for WAV chunks and uses `ffmpeg` to normalize, stitch, or convert the final playback output.
- TTS sample rate and speed are optional. Leave sample rate unset to use Groq's model default or the integration's playback profile; use speed `1.0` for normal playback.
- Long TTS, audio normalization, and playback conversion need `ffmpeg` and use extra CPU.
- This integration does not discover devices. It supports Groq cloud accounts and user-created Groq service entries.

## Troubleshooting

- Invalid API key: create or copy a fresh key from Groq Console, then reauthenticate the Groq integration entry.
- If setup reports a registry conflict, review the Groq devices and entities under **Settings → Devices & services**. Check which service owns each conflicting record before removing any stale entries. Reload the account once the conflict is resolved.
- Cannot connect: check Home Assistant network/DNS access to `api.groq.com` and the [Groq status page](https://groqstatus.com/).
- Model missing: use `groq.list_models` to see models visible to the selected account, or choose a known compatible model.
- Service actions: select a service in Home Assistant to store its stable `service_id`. Physical subentry IDs take precedence over legacy IDs, followed by display names. A name must match exactly one service of the requested type within the selected account, or across all loaded accounts if `config_entry_id` is omitted. Provide `config_entry_id` for account-level actions such as clearing the cache or listing models.
- Rate-limit errors: wait for Groq's reset window, lower automation frequency, choose a smaller model, or use separate Groq projects/keys where appropriate. The free-tier guard is a conservative local estimate; it does not know all organization-wide usage.
- Model permission errors: check Groq organization/project model permissions. Known permission restrictions create a model-specific repair rather than asking you to replace a working account key. Repairs clear after matching successful requests or removal of obsolete configuration.
- TTS audio processing fails: install `ffmpeg` on the Home Assistant host, choose direct single-part playback without audio normalization, or disable Long TTS.
- Local image or audio file fails: direct paths and media-source inputs require an administrator, and direct paths must also be allowed by Home Assistant `allowlist_external_dirs`.
- Diagnostics: download diagnostics from the integration page. API keys, endpoint URLs, and prompt fields are redacted.

Repair notices for configured services and models retain their ignored status
across account reloads. A matching successful request or removal of the affected
configuration clears the notice. During account setup or reload, Groq also
clears model access notices when a request override differs from the service's
configured model. Groq clears an account-level notice if the model is absent
from the account configuration. Deleting a service
also removes repairs linked to that service. Groq checks stored repairs for deleted
services at startup, even when the provider is offline. Disabling an account hides
its notices, and removing the account deletes them. Existing notices gain
ownership when Groq loads, including notices for disabled accounts.
When every account is already disabled at startup, Home Assistant skips loading
Groq. Legacy notices then gain ownership the next time Groq loads.

## Removal

1. Go to Settings -> Devices & services -> Groq.
2. Delete any Groq service entries you no longer want.
3. Delete the Groq account entry.
4. Restart Home Assistant if you plan to remove the custom integration files.
5. If installed through the Marketplace, uninstall Groq there. For a manual install, delete `custom_components/groq`.

Removing the integration stops future Groq API calls from Home Assistant. It does not delete Groq projects, keys, billing data, or logs in Groq Console.

## Useful Links

- [Project Wiki](https://github.com/barneyonline/ha-groq/wiki)
- [Groq Console](https://console.groq.com/)
- [Groq status page](https://groqstatus.com/)
- [Groq API reference](https://console.groq.com/docs/api-reference)
- [Architecture notes](architecture.md)
