# Changelog

All notable changes to this project will be documented in this file.

## v2.5.2 - 2026-12-26

### 🐛 Bug fixes

- Stop requesting additional model details when Groq rate-limits a refresh. (#111)
- Check for an active free-tier cooldown before queuing, reading or decoding a long recording and before preparing each WAV chunk. (#111, #112)
- Process large citation lists off the Home Assistant event loop, including streamed replies. (#112)
- Reduce memory use for large audio files by sending input to FFmpeg in 64 KiB chunks. (#111)

### 🔄 Other changes

- Bump the integration manifest version to `2.5.2`.

## v2.5.1 - 2026-12-13

### 🔧 Improvements

- Show attempt counts and elapsed times for model discovery, generation, Assist, AI Tasks and speech operations in account diagnostics. (#109)
- Track setup attempts, completions and the last start time across reloads in account diagnostics. (#109)
- Limit model discovery during setup to eight seconds before Home Assistant retries. (#109)

### 🐛 Bug fixes

- Preserve cached responses and usage measurements when changing only the Home Assistant entry title. (#109)

### 🔄 Other changes

- Bump the integration manifest version to `2.5.1`.

## v2.5.0 - 2026-12-12

### 🚧 Breaking changes

- Require Home Assistant 2026.12.0 or newer. Upgrade Home Assistant before updating Groq. (#106)
- Prefer Qwen 3.8 27B for vision and remove retired models from new public suggestions. Existing services keep their model. Review Repairs for unavailable selections, including Compound, and choose a replacement. Browser search requires GPT-OSS 20B or 120B. (#105)
- Count current and historical images together. Qwen 3.8 accepts three and Muse Spark Open accepts five. Encoded image requests must fit in 20 MB. (#105)
- Match Orpheus Assist languages and voices to the selected model. Apply vocal directions only to English. Convert unexpected WAV responses with ffmpeg before playback. (#105)
- Limit direct transcription and translation uploads to 25 MB, including WAV headers. (#105)

### ✨ New features

- Use Qwen 3.8 with images and Home Assistant tools in Assist. Request validated structured results from `groq.analyze_image` with an optional JSON schema. (#105)
- Transcribe recordings up to 64 MiB and 30 minutes with the optional `long_recording` setting and local ffmpeg. (#105)
- Add Catalan (`ca-ES`) to Speech-to-Text configuration and action language options so Groq can be selected in Catalan Assist pipelines. Preserve Catalan locale defaults and send the `ca` language hint to Groq. (#102)
- Expand Speech-to-Text to 44 languages and 66 locale choices in Assist, setup and `groq.transcribe_audio`. New services match regional settings such as Australian English and Brazilian Portuguese. Existing services keep their selected language. (#103)
- Localise speech recognition fields and transcription controls in 28 additional locale files, with English fallback elsewhere. Translate the transcription action in 19 existing locales and show native language names alongside English. (#103)

### 🔧 Improvements

- Limit each account to two concurrent FFmpeg processes and 32 waiting jobs. Additional jobs fail while the queue is full. (#104)
- Reduce memory use for cached inline images and skip repeated validation of duplicate citations. (#104)
- Skip complete models during detail refresh and stop starting requests when authentication fails. (#104)
- Validate strict schema compatibility before sending requests and support best-effort AI Task output where needed. (#105)
- Distinguish model terms, permissions and retirement in Repairs. Report input and output token throttling in diagnostics when Groq identifies the limit. (#105)

### 🐛 Bug fixes

- Reject incomplete or malformed batches before Assist or AI Task runs any Home Assistant tools. Preserve multiple text and object values and custom choices in structured AI Tasks. (#107)
- Accept Home Assistant media picker selections in image analysis, OCR, transcription and translation. Resolve service IDs before names and reject ambiguous names. (#107)
- Apply saved multiline stop sequences consistently, report invalid response formats during validation and let users reset saved generation options. (#107)
- Honor local caching on supported discovered text models and let Image Recognition services opt in independently. Keep speech-only model capabilities out of chat suggestions. (#107)
- Restore usage sensors and action choices for services with missing legacy identifiers while retaining existing Assist and AI Task entity IDs. (#107)
- Preserve MULAW playback speed, validate OGG sample rates and allow saved sample rates to be reset. Reject empty speech responses before caching them. (#107)

### 🔄 Other changes

- Bump the integration manifest version to `2.5.0`.

## v2.4.2 - 2026-12-11

### ✨ New features

- Add Polish (`pl-PL`) to Speech-to-Text configuration and action language options so Groq can be selected in Polish Assist pipelines. Preserve Polish locale defaults and send the `pl` language hint to Groq. (#100)

### 🔄 Other changes

- Bump the integration manifest version to `2.4.2`.

## v2.4.1 - 2026-12-05

### 🔧 Improvements

- Let matching text or vision cache misses share an in-flight Groq request. (#98)
- Share eight Home Assistant tool slots across concurrent Assist and AI Task turns on each Groq account. Bound nested waits so queued scripts can finish under contention. (#98)
- Reuse the system prompt index across chat turns and reject oversized requests without fully encoding their prompts or schemas. (#98)

### 🔄 Other changes

- Bump the integration manifest version to `2.4.1`.

## v2.4.0 - 2026-11-28

### 🚧 Breaking changes

- Limit each Assist and AI Task round to 64 Home Assistant tool calls and 2,097,152 total JSON argument characters. Run up to eight tool calls concurrently. (#96)

### ✨ New features

- Link service-specific model-access repairs to their Groq service in Home Assistant 2026.12. Deleting the service clears its repairs. (#94)

### 🐛 Bug fixes

- Preserve dismissed model-access repairs when an in-flight request succeeds while its Groq account is being disabled. (#95)
- Require a loaded account for Groq actions. Let text requests already sent to Groq finish after unload and keep their late results from updating local usage, caches, or repairs. (#96)

### 🔧 Improvements

- Label the admin-only Home Assistant tool set in Assist configuration and document which tool sets work in shared voice pipelines. (#94)
- Move large tool arguments and response-cache work off the event loop. Cap individual cached responses at 1 MiB and bypass large cache operations when eight are in progress. (#96)

### 🔄 Other changes

- Add compatibility testing for Home Assistant 2026.12 while retaining the 2026.11.0 minimum. (#94)
- Bump the integration manifest version to `2.4.0`.

## v2.3.1 - 2026-11-27

### ✨ New features

- Add Hungarian (`hu-HU`) to Speech-to-Text setup, Assist and `groq.transcribe_audio`. Send `hu` as the language hint to Groq. (#91)

### 🔄 Other changes

- Bumped the integration manifest version to `2.3.1`.

## v2.3.0 - 2026-11-22

### 🚧 Breaking changes

- Raise the minimum supported Home Assistant version to `2026.11.0`. (#88)
- Limit each Assist and AI Task request to four images and 20 MiB of attachments across current input and retained conversation history. Current attachments take priority over history. (#87)

### 🐛 Bug fixes

- Honor Home Assistant target exclusions for Groq image actions, including directly listed cameras. (#89)
- Cancel outstanding tools when an Assist turn is cancelled, prevent queued tools from starting after cancellation, and reserve the last round for an answer. (#87)

### 🔧 Improvements

- Reuse prepared images and reduce event-loop work during large JSON operations and buffered streaming. (#87)
- Use native conditional form fields for structured output and reasoning options. Preserve saved values when fields are hidden. (#88)
- Use Home Assistant's translated error when a Groq platform fails to unload. (#88)
- Install Groq from the Home Assistant Marketplace using the button in the README's setup steps. (#88)
- Link repair notices to their Groq accounts and preserve the ignored status of existing notices. Remove stale notices when repairs are refreshed. (#74)
- Preserve usage sensor measurements and update subscriptions during entity ID renames. (#74)

### 🔄 Other changes

- Bumped the integration manifest version to `2.3.0`.

## v2.2.3 - 2026-11-14

### 🚧 Breaking changes

- None

### ✨ New features

- None

### 🐛 Bug fixes

- Use the current Assist system prompt on each tool-call round. (#85)
- Keep temporary speech files counted against the storage limit across integration reloads until cleanup succeeds. (#85)
- Avoid retrying audio requests after a response has started. (#85)

### 🔧 Improvements

- Scan streamed response bytes once for line boundaries, process large JSON bodies off the event loop, and reuse serialized tool results. (#85)
- Limit concurrent and queued speech requests, share work for identical requests and ffmpeg probes, and reject oversized speech text sooner. (#85)

### 🔄 Other changes

- Bumped the integration manifest version to `2.2.3`.

## v2.2.2 - 2026-11-13

### 🚧 Breaking changes

- None

### ✨ New features

- None

### 🐛 Bug fixes

- Wait for pending model requests to finish cleaning up when a refresh is abandoned or the integration unloads. Cancel outstanding detail requests if an unexpected error aborts the refresh. (#83)
- Clean up ffmpeg processes and temporary audio files when speech generation fails, times out or is cancelled. (#83)
- Give Assist tools their own copy of call arguments so changes made by a tool do not alter the conversation record. (#83)

### 🔧 Improvements

- Reduce memory use for long text-to-speech announcements by writing each audio chunk to a temporary file as it arrives. Use a single audio buffer for WAV transcription. (#83)
- Share one fetch across overlapping model refreshes and stagger retries after transient audio request failures. (#83)
- Process only the retained conversation history for Assist and AI tasks, and skip assembling the full response for text-only streams. (#83)

### 🔄 Other changes

- Bumped the integration manifest version to `2.2.2`.

## v2.2.1 - 2026-11-10

### 🚧 Breaking changes

- None

### ✨ New features

- None

### 🐛 Bug fixes

- Avoid serializing discarded conversation tool data before applying the existing history limit. (#81)
- Assemble fragmented streamed tool calls without repeatedly copying earlier fragments, preserving validation before execution. (#81)
- Count every attempted TTS HTTP request, including retries, toward local free-tier protection. Cached speech adds no local usage, and shared synthesis counts once per HTTP attempt. (#81)
- Release streamed responses promptly when streams finish, close, fail or are cancelled, including when Assist stops consuming them early. (#81)

### 🔧 Improvements

- None

### 🔄 Other changes

- Bumped the integration manifest version to `2.2.1`.

## v2.2.0 - 2026-11-07

### 🚧 Breaking changes

- None

### ✨ New features

- Add an optional Vocabulary and context field to Speech-to-Text services, so Whisper can spell names and specialist terms correctly in Assist and `groq.transcribe_audio`. Allow action-level overrides and clearing saved prompts; keep translation prompts separate. (#78)

### 🐛 Bug fixes

- None

### 🔧 Improvements

- None

### 🔄 Other changes

- Add the AI and voice Marketplace category. (#63)
- Refresh the README with light and dark banners, a concise feature overview, Home Assistant screenshots and an expandable gallery. Preserve the detailed reference in `docs/user-guide.md` alongside links to the wiki. (#69, #70)
- Make the Docker test environment reproducible with digest-pinned Python, matched Home Assistant dependencies, reusable containers and cloud startup hooks. (#67, #76)
- Strengthen CI warning checks and repair lifecycle test fixtures; fix Codecov source inventory, processed reporting and fork pull request attribution. (#68, #75, #79)
- Simplify maintenance to source repository workflows and add isolated release-candidate packaging and release-asset verification.
- Update Black to `26.10.1`. (#66)
- Bumped the integration manifest version to `2.2.0`.

## v2.1.0 - 2026-10-24

### 🚧 Breaking changes
- Raise the minimum supported Home Assistant version to `2026.10.0`.

### ✨ New features
- Show Schema Name, Schema and Strict only when Structured Outputs is enabled on Home Assistant 2026.11 and newer. Preserve saved values when disabled, retain model-capability filtering, and keep the unconditional form on older supported versions.

### 🐛 Bug fixes
- None

### 🔧 Improvements
- Use Home Assistant's current Assist and tool-result APIs and migrate config forms, actions and AI task schemas to Probatio; remove obsolete compatibility paths and their tests.
- Cache packaged action descriptions, reuse service options across matching actions, and avoid buffering streamed Assist text twice.

### 🔄 Other changes
- Align both Docker test environments with Home Assistant `2026.10.0` and pytest helper `0.13.371`.
- Bumped the integration manifest version to `2.1.0`.

## v2.0.3 - 2026-10-04

### 🚧 Breaking changes
- None

### ✨ New features
- None

### 🐛 Bug fixes
- Add Romanian (`ro-RO`) to Speech-to-Text configuration and action language options so Groq can be selected in Romanian Assist pipelines. Preserve Romanian locale defaults and send the `ro` language hint to Groq. (#60, fixes #59)

### 🔧 Improvements
- None

### 🔄 Other changes
- Bumped the integration manifest version to `2.0.3`.

## v2.0.2 - 2026-10-01

### 🚧 Breaking changes
- None

### ✨ New features
- None

### 🐛 Bug fixes
- None

### 🔧 Improvements
- Match the streaming test double to Home Assistant's tool-result contract, restoring compatibility checks against Home Assistant 2026.10. (#57)
- Avoid duplicate GitHub Actions checks for release pull requests while retaining pull-request and main-branch checks. (#56)

### 🔄 Other changes
- Bumped the integration manifest version to `2.0.2`.

## v2.0.1 - 2026-09-27

### 🚧 Breaking changes
- Raise the minimum supported Home Assistant version to `2026.9.0`.

### ✨ New features
- None

### 🐛 Bug fixes
- None

### 🔧 Improvements
- Support Home Assistant 2026.10 tool results in Assist and AI tasks, preserving tool failure status without accessing deprecated chat-log properties. Retain Home Assistant 2026.9 compatibility.
- Add a translated defensive error to Groq's migration handler for unsupported configuration versions. Home Assistant 2026.9 rejects these versions before calling the handler, so normal setup continues to show Home Assistant's own error.

### 🔄 Other changes
- Bumped the integration manifest version to `2.0.1`.

## v2.0.0 - 2026-09-05

### 🚧 Breaking changes
- None

### ✨ New features
- Add optional transcription timestamps and speech-quality metadata, plus a separate English audio translation action using Whisper Large V3.
- Add disabled-by-default diagnostic sensors for generation request counts, token usage, response time, and provider cache hits.
- Stream Assist responses with Home Assistant tools enabled, validating complete calls before execution.
- Add opt-in GPT-OSS browser search and normalized source citations in text actions and Assist traces.

### 🐛 Bug fixes
- Accept nullable streamed tool fragments, retain browser source URLs and Compound usage breakdowns, and report invalid request-body values in the configuration form.
- Preserve credentials and advanced options when saving account/service forms, honor cleared Assist control, and migrate immutable HA entry data correctly.
- Respect active/discovered models, per-service cache opt-outs, explicit reasoning overrides and configured structured-output defaults.
- Validate all structured results and tool arguments; retain HA context consistently across AI Task paths and avoid loading discarded historic attachments.
- Classify model-permission and streaming errors correctly, parse composite rate-limit resets and clear only matching recoverable repair issues.
- Prevent nested cached-response mutation and clean up audio resources even when cancellation interrupts file preparation.

### 🔧 Improvements
- Scope speech-cache credential fingerprints to each client with a random HMAC context while preserving credential isolation and cache reuse.
- Bound cache content, media reads and ffmpeg output; share identical concurrent speech requests with cancellation and unload ownership.
- Consolidate chat, schema, request-option and media helpers and remove redundant production code and obsolete tests.
- Add real HA lifecycle, flow, registry, service and ChatLog regressions; verify both HA 2026.6.0 and 2026.9.0 with matched dependencies.
- Check strict typing against installed HA source and provide deterministic runtime/performance measurements and current architecture documentation.

### 🔄 Other changes
- Bumped the integration manifest version to `2.0.0`.

## v1.4.4 - 2026-09-03

### 🚧 Breaking changes
- None

### ✨ New features
- None

### 🐛 Bug fixes
- Restored Groq setup on Home Assistant 2026.9 by using Probatio's OpenAPI serializer, while retaining the legacy serializer as a fallback for older supported releases.

### 🔧 Improvements
- None

### 🔄 Other changes
- Bumped the integration manifest version to `1.4.4`.

## v1.4.3 - 2026-08-15

### 🚧 Breaking changes
- None

### ✨ New features
- None

### 🐛 Bug fixes
- Reloaded Groq automatically when service subentries are added or changed so new Assist conversation, speech-to-text, and text-to-speech entities appear immediately in voice assistant pipelines. (#41)

### 🔧 Improvements
- None

### 🔄 Other changes
- Bumped the integration manifest version to `1.4.3`.

## v1.4.2 - 2026-08-15

### 🚧 Breaking changes
- None

### ✨ New features
- None

### 🐛 Bug fixes
- Enforced caller permissions for camera and local media access, bounded attachment and provider-response memory use, disabled provider redirects, and redacted endpoint URLs from diagnostics. (#42)

### 🔧 Improvements
- Added precise Groq TTS API, synthesis, and post-processing timings, and expanded performance tooling to measure import overhead and both steady-state and expired-history rate-limit checks. (#43)

### 🔄 Other changes
- Pinned GitHub Actions and Home Assistant development/runtime images to immutable revisions. (#42)
- Bumped the integration manifest version to `1.4.2`.

## v1.4.1 - 2026-08-06

### 🚧 Breaking changes
- None

### ✨ New features
- None

### 🐛 Bug fixes
- Advertised Home Assistant control support for Groq Assist agents when an LLM API is configured, removing the incorrect "This assistant cannot control your home" warning. (#38)

### 🔧 Improvements
- Aligned configuration, diagnostics, translations, and documentation terminology with current Home Assistant guidelines. (#39)

### 🔄 Other changes
- Pinned the Home Assistant development test image and matching test dependencies for reproducible local and CI checks. (#38)
- Bumped the integration manifest version to `1.4.1`.

## v1.4.0 - 2026-07-17

### 🚧 Breaking changes
- None

### ✨ New features
- None

### 🐛 Bug fixes
- Started Home Assistant reauthentication when Groq rejects credentials during runtime requests, while avoiding duplicate reauthentication flows during config entry setup. (#36)
- Propagated TTS task cancellation and stopped hung ffmpeg processes after a bounded timeout. (#36)

### 🔧 Improvements
- Registered Groq cloud-service entities as Home Assistant service devices. (#36)
- Translated runtime, API, attachment, structured-output, and ffmpeg errors with stable Home Assistant translation keys. (#36)
- Applied the typed Groq config entry across the integration and enabled the complete strict mypy rule set for local code. (#36)
- Made the quality-scale claim explicitly self-assessed, aligned its rule catalog with current Home Assistant guidance, and validated evidence against manifest dependencies. (#36)

### 🔄 Other changes
- Expanded regression coverage for runtime reauthentication, service-device metadata, translated exceptions, ffmpeg cancellation and timeout cleanup, strict typing, and quality-scale evidence. (#36)
- Bumped the integration manifest version to `1.4.0`.

## v1.3.2 - 2026-07-06

### 🚧 Breaking changes
- None

### ✨ New features
- Added expanded Groq TTS controls for playback format, sample rate, and speed, with direct native Groq output used for single-part unprocessed requests. (#31)

### 🐛 Bug fixes
- None

### 🔧 Improvements
- Kept ffmpeg handling for normalization, Long TTS stitching, and WAV compatibility repair while allowing compatible unprocessed TTS requests to use Groq's native output format directly. (#31)
- Added Indonesian (`id-ID`) to STT language hint selectors so it is available when configuring STT services and calling the `groq.transcribe_audio` action. (#33)

### 🔄 Other changes
- Updated README guidance, translations, diagnostics, and regression coverage for expanded TTS controls and STT language option parity. (#31, #33)
- Bumped the integration manifest version to `1.3.2`.

## v1.3.1 - 2026-06-28

### 🚧 Breaking changes
- Groq response actions now require explicit target selection: service-level actions require `service_id`, and account-level actions require `config_entry_id`, preventing automations from silently changing behavior as accounts or configured services are added. (#29)

### ✨ New features
- Added support for the Groq `qwen/qwen3.6-27b` vision model and improved dynamic vision model discovery from Groq model metadata. (#26)

### 🐛 Bug fixes
- Replaced implicit single-account or single-service action fallback behavior with explicit action validation so service calls fail clearly when the required target is missing. (#29)

### 🔧 Improvements
- Refreshed discovered model handling so successful Groq `/models` refreshes replace stale built-ins, allowing newly visible models to appear and removed models to stop passing runtime validation. (#26)
- Moved Groq service action names and descriptions from `services.yaml` into integration translations in line with current Home Assistant guidance. (#27)
- Added Material Design Icons for every Groq service action so Home Assistant can show action-specific icons in the UI. (#28)

### 🔄 Other changes
- Updated README guidance for explicit Groq service and account action selection. (#29)
- Expanded regression coverage for dynamic model registry behavior, service translation metadata, service icons, and explicit action target validation. (#26, #27, #28, #29)
- Bumped the integration manifest version to `1.3.1`.

## v1.3.0 - 2026-06-25

### 🚧 Breaking changes
- Raised the minimum supported Home Assistant version to `2026.6.0` to match the patched floor for CVE-2026-54317 / GHSA-x84v-g949-293w. (#23)

### ✨ New features
- None

### 🐛 Bug fixes
- Fixed repairs platform registration by adding an aborting repair flow for non-fixable Groq issues. (#22)

### 🔧 Improvements
- None

### 🔄 Other changes
- Updated installation documentation now that Groq is available as a default HACS repository. (#24)
- Expanded regression coverage for repairs platform fix-flow registration. (#22)
- Bumped the integration manifest version to `1.3.0`.

## v1.2.3 - 2026-06-08

### 🚧 Breaking changes
- None

### ✨ New features
- None

### 🐛 Bug fixes
- Fixed TTS vocal direction option handling so users can clear defaults, select explicit None, and avoid storing or speaking invalid sentence-length directions. (#19)
- Fixed the Home Assistant 2026.6 config-entry reload deprecation by replacing update-listener reload behavior with explicit reload paths from config and options flows. (#20)

### 🔧 Improvements
- None

### 🔄 Other changes
- Expanded regression coverage for TTS vocal direction validation and Home Assistant config-entry reload behavior. (#19, #20)
- Bumped the integration manifest version to `1.2.3`.

## v1.2.2 - 2026-05-30

### 🚧 Breaking changes
- None

### ✨ New features
- None

### 🐛 Bug fixes
- Fixed MP3 TTS playback on HomePod and Apple TV targets by converting MP3 output with a HomePod-tested 44.1 kHz mono 128 kbps profile. (#17)

### 🔧 Improvements
- None

### 🔄 Other changes
- Added regression coverage for the HomePod-safe MP3 ffmpeg conversion profile. (#17)
- Bumped the integration manifest version to `1.2.2`.

## v1.2.1 - 2026-05-30

### 🚧 Breaking changes
- None

### ✨ New features
- None

### 🐛 Bug fixes
- Fixed HomePod and Apple TV TTS playback by validating Groq WAV output before serving it directly and rewriting malformed, non-WAV, or non-16-bit PCM WAV payloads through the ffmpeg WAV compatibility profile. (#15)

### 🔧 Improvements
- Optimized prompt cache expiry handling with heap-backed expiry bookkeeping and stale-entry compaction, avoiding full-cache scans on cache hits. (#14)
- Deferred Home Assistant camera and media-source helper imports until service paths need them, reducing import-time overhead during service registration. (#14)

### 🔄 Other changes
- Expanded tests for prompt-cache stale expiry compaction and TTS WAV compatibility handling. (#14, #15)
- Bumped the integration manifest version to `1.2.1`.

## v1.2.0 - 2026-05-17

### 🚧 Breaking changes
- None

### ✨ New features
- Added opt-in Compound built-in tool controls with validation for dedicated options and raw `compound_custom.tools.enabled_tools` payloads. (#10)
- Added optional Long TTS announcements that split long Orpheus text into Groq-sized chunks, synthesize them sequentially, and stitch the result with ffmpeg. (#11)
- Added selectable TTS playback output formats, keeping Groq Orpheus requests in WAV while allowing local ffmpeg conversion to MP3 or FLAC for speaker compatibility. (#12)

### 🐛 Bug fixes
- Handled Groq TTS request timeouts as expected network failures with clearer unavailable-state and Home Assistant error reporting. (#8)
- Preflighted ffmpeg before spending Groq quota for converted TTS output and kept missing-ffmpeg repair issues aligned with the configured audio processing state. (#12)

### 🔧 Improvements
- Migrated TTS synthesis into the shared `GroqApiClient`, removing the standalone TTS engine and reusing the common HTTP session, rate-limit, and network-error paths. (#9)
- Tightened dynamic TTS model capability inference so unsupported TTS-looking models are not offered in voice/model pickers. (#9)
- Sent explicit empty Compound tool allow-lists by default and `Groq-Model-Version: latest` only when latest-only Compound tools are enabled. (#10)
- Disabled Long TTS and audio normalization options when ffmpeg is unavailable, and validated Long TTS batches before sending partial requests. (#11)

### 🔄 Other changes
- Updated README, architecture notes, quality-scale metadata, translation strings, and TTS benchmark helpers for the new TTS and Compound tool behavior. (#9, #10, #11, #12)
- Expanded tests for TTS timeout handling, shared API-client synthesis, Compound tools, Long TTS chunking/stitching, TTS output conversion, diagnostics, translations, and coverage paths. (#8, #9, #10, #11, #12)
- Bumped the integration manifest version to `1.2.0`.

## v1.1.0 - 2026-05-16

### 🚧 Breaking changes
- None

### ✨ New features
- Added Home Assistant AI Task support for Groq text and structured data generation. (#5)
- Added Home Assistant LLM tool-calling support for Assist and AI Tasks, including tool request/result conversion and guardrails for unsupported models. (#5)
- Added multimodal attachment handling for supported Assist and AI Task image inputs. (#5)

### 🐛 Bug fixes
- Hardened Groq service input validation, reserved request-body option handling, and Assist context handling. (#3)

### 🔧 Improvements
- Improved Groq API and TTS request performance by preloading Home Assistant's shared aiohttp session helper and reusing the managed session. (#6)
- Added expanded translation coverage for Bulgarian, Danish, English regional variants, Spanish, Estonian, Finnish, French, Hungarian, Italian, Lithuanian, Latvian, Norwegian Bokmal, Dutch, Polish, Brazilian Portuguese, Romanian, and Swedish. (#4)
- Updated README documentation for AI Tasks, image/audio workflows, and current Home Assistant development expectations. (#2)

### 🔄 Other changes
- Added a TTS rate-limit benchmark helper for local performance checks. (#6)
- Declared the `jsonschema` runtime dependency required for AI Task structured output validation. (#5)
- Expanded tests for AI Tasks, tool calls, translation coverage, manifest metadata, rate-limit handling, and preload fallbacks. (#3, #4, #5, #6)
- Bumped the integration manifest version to `1.1.0`.

## v1.0.2 - 2026-05-12

### 🚧 Breaking changes
- None

### ✨ New features
- None

### 🐛 Bug fixes
- None

### 🔧 Improvements
- None

### 🔄 Other changes
- Bumped the integration manifest version to `1.0.2`.

## v1.0.1 - 2026-05-12

### 🚧 Breaking changes
- None

### ✨ New features
- None

### 🐛 Bug fixes
- Improved config flow handling so API keys are no longer hashed during validation.

### 🔧 Improvements
- Added Home Assistant brand assets, including dark-theme and high-resolution icon and logo variants.

### 🔄 Other changes
- None

## v1.0.0 - 2026-05-10

### 🚧 Breaking changes
- None

### ✨ New features
- Added the initial Groq Home Assistant custom integration with config flow support.
- Added Groq-backed Assist conversation, text generation, structured generation, image analysis, speech-to-text, and text-to-speech services.
- Added service subentries, diagnostics, repair flows, runtime helpers, model registry, feature registry, prompt caching, and rate-limit handling.
- Added Home Assistant metadata, HACS metadata, integration icons, translations, and documentation.

### 🐛 Bug fixes
- Fixed HACS display metadata, validation metadata, hassfest checks, pre-commit failures, and CI environment checks.

### 🔧 Improvements
- Tuned setup key validation, default service configuration, and Groq service configuration.
- Uplifted the integration quality-scale metadata.
- Simplified README content and added security, contribution, architecture, and API documentation.

### 🔄 Other changes
- Added repository automation, issue templates, release workflows, quality-scale validation, Docker test harnesses, strict typing checks, and pytest coverage.
- Bumped pytest in the Docker development requirements. (#1)
