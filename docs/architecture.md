# Groq integration architecture

The integration exposes Groq cloud capabilities through Home Assistant config
entries, service subentries, native voice/AI platforms and response actions. It
makes requests on demand; it has no periodic polling coordinator.

## Account, service and runtime ownership

One config entry stores account credentials and an API base URL. Users add
service subentries for text generation, speech-to-text, text-to-speech or image
recognition. A text-generation subentry supplies both a conversation entity for
Assist and an AI Task entity. Image recognition/OCR uses response actions.

`types.GroqConfigEntry` binds the entry to `runtime.GroqRuntimeData`. That runtime
owns one shared `GroqApiClient`, model/feature registries, cooldown tracking,
response cache and indexed service configuration. Services select their target by
subentry identity; account actions select the config entry. Entity/device IDs are
stable and associated with the matching HA config subentry.

The physical subentry ID keys usage, local responses and action selectors.
Actions try that ID first, then a unique legacy alias, then a unique display
name. Setup updates registry identifiers owned by the corresponding subentry
before it adds entities. It moves chained identifiers in dependency order and
breaks a swap with a temporary ID. Existing entity IDs and device records stay
in place. If an identifier still belongs to a different service, setup stops
before Home Assistant can reassign that record during entity registration.
Concurrent account setups reserve their entity IDs until platform registration
finishes and release the reservations even if setup fails or is cancelled.
Repair reconciliation also checks historical aliases and null IDs
so previous dismissals remain attached to the original service.

The runtime also shares the entry's tool-slot pool across reloads. The client
retains the pool while its tools are active. The tool admission module controls
how slots are acquired and released.

Account option values override entry data. Service settings override account
settings, and explicitly supplied action fields override service defaults. An
explicit false or empty selection is different from an omitted field. Clearing
Assist's selected API disables that control capability while preserving hidden
advanced settings. A blank account API-key submission preserves effective
credentials and unrelated options.

Resetting a service option clears matching saved request body fields, including
both completion token aliases. When an older account would otherwise restore
the setting, the service keeps an explicit null to suppress inheritance.

Legacy account-level TTS settings remain supported. Entry minor version 2 migrates
legacy stable identifiers using HA's immutable data mapping contract, without
changing an existing identifier or trying to downgrade a newer schema version.

## Module boundaries

```mermaid
flowchart TD
    F[config_flow and flow_schemas] --> M[model_registry and feature_registry]
    E[Config entry lifecycle] --> R[Typed entry runtime]
    R --> A[Groq API client]
    R --> M
    R --> C[Response cache and rate limiter]
    P[Conversation, AI Task, STT, TTS] --> R
    S[Response services] --> R
    P --> H[Chat, text options, schema and media helpers]
    S --> H
    A --> G[Groq HTTPS API]
    E --> I[Owned repair issues]
    A --> I
```

| Module | Responsibility |
| --- | --- |
| `__init__.py` | Integration services, entry setup, platform forwarding, reload, unload and migration |
| `config_flow.py`, `flow_schemas.py` | Account/subentry forms, input preservation and model-aware validation |
| `const.py`, `subentries.py` | Shared constants, value precedence and service identity extraction |
| `runtime.py`, `types.py` | Typed entry runtime and shared object construction |
| `model_registry.py`, `feature_registry.py` | Model activity/capabilities and enabled HA platforms/actions |
| `api.py` | Async HTTP, payload models, response normalization and speech request ownership |
| `rate_limit.py`, `prompt_cache.py` | Provider cooldowns and bounded local response storage |
| `conversation.py`, `ai_task.py` | HA platform entrypoints and platform-specific result handling |
| `chat.py` | Shared ChatLog, attachment/history and tool-call adaptation |
| `json_utils.py` | Shared size estimates for selecting inline or executor JSON encoding |
| `tool_tasks.py`, `tool_admission.py` | Ownership, cancellation, and account-wide admission of Home Assistant tool batches |
| `text_generation.py`, `structured.py` | Effective generation options, request checks and local schema validation |
| `services.py` | Authorized action target resolution, response actions and dynamic descriptions |
| `attachments.py` | Authorized bounded media reads and attachment conversion |
| `stt.py`, `tts.py`, `audio_files.py`, `long_recording.py` | Speech platforms and cancellation-safe bounded ffmpeg I/O/files |
| `entity.py`, `diagnostics.py`, `repairs.py` | Device identity, redacted diagnostics and recoverable owned issues |

## Lifecycle

`async_setup` registers integration-level response actions once. Entry setup creates
runtime objects, validates credentials/connectivity by discovering models, then
forwards only the platforms required by configured services. An account without
services creates no service entities. Authentication failure raises the HA auth
exception. Temporary connectivity failures and the eight-second catalogue
deadline raise `ConfigEntryNotReady` so Home Assistant schedules the retry.

An unload-bound entry update listener reloads changed configuration. Metadata
updates such as entry title changes refresh the action choices in place when the
client still matches the current configuration. Unload first
unloads the platforms, then clears the local response cache, retires the
client, drains owned speech tasks and refreshes service target descriptions.
Text already sent to Groq can still return to its caller. Retirement clears
usage measurements and prevents late responses from updating usage, the cache
or repairs. New service calls require a loaded entry, and tool calls check the
client before dispatch. Shared HA aiohttp sessions belong to HA. Account removal
and service changes reconcile owned repair issues.

Successful discovery is authoritative for the local catalogue: inactive models and
features with no matching models are not offered as if discovery failed. Built-in
metadata remains the fallback when discovery is unavailable. Catalogue visibility
does not prove permission to execute a model; inference access is checked by actual
requests.

## Generation and tool execution

Assist and AI Task consume HA ChatLog through the shared adapter. History is
trimmed before loading attachments, keeping complete tool exchanges, and converted
attachments are reused within one turn. System instruction positions are reused
across turns in the same HA chat log. The current input has first claim on the
request's attachment budget. Before dispatch through HA's LLM API, the integration
checks that tool arguments are JSON objects, call IDs are valid and function names
are exposed in the request. The integration cancels and drains its tool tasks when
a turn is interrupted. Each account runs up to eight tool calls across its Assist
and AI Task turns. Nested calls return a busy result if their inherited tool
context indicates a wait cycle or if a slot stays unavailable for five seconds.
The timeout covers dependencies outside the integration, such as queued HA
scripts. A detached turn started by a custom tool can inherit the same context
while the parent holds its slot. The final completion in the tool loop is
reserved for an answer.

No-tool AI Task calls also use the prepared HA context and record final assistant
content. Task-provided structure takes precedence over a configured service schema.
Native structured output, tool-assisted generation and JSON fallback share local
schema validation before a result is returned or cached. The validator does not
fetch remote schema references. Large JSON decoding uses the HA executor so other
callbacks can run while the job is pending. The standard decoder can still hold
Python's GIL during parsing.

Request options and capability checks use the same resolved precedence. Context
estimation considers text, tools and schemas without treating base64 image bytes
as text tokens. It is a heuristic; provider context enforcement remains authoritative.
Image count and byte limits apply independently.

Home Assistant LLM tools use Probatio schemas, so tool descriptions use its
OpenAPI serializer directly. Config forms, action validation and AI task output
structures also use Probatio.

Home Assistant's visibility markers control which Structured Outputs and
reasoning fields are shown. Home Assistant strips hidden fields before
validation. The integration merges visible edits into the saved options and
retains edited conditional values across validation retries.

## Network failures and repairs

The shared client uses HA's aiohttp session, bounded response reads, explicit
request/stream timeouts and disabled redirect following. JSON, SSE and binary-audio
paths share HTTP error classification while retaining their different successful
response formats. Non-JSON HTTP failures still preserve rate-limit and availability
behavior; invalid stream content becomes a controlled integration error.

HTTP 401 initiates reauthentication. Documented organization/project model
permission errors use a scoped model-access issue instead of account reauth.
Unexpected 403 responses follow the client's explicit authentication fallback.
Only bounded classification metadata is retained in API errors; arbitrary provider
messages or payloads are not copied into routine logs.

Repairs carry account/service/model ownership. Success clears the matching access
issue, and changing/removing configuration clears obsolete issues without clearing
another account's active failure. Listing models alone does not clear inference
permission failures. Availability logging describes recovery on the next request;
it does not promise replay of arbitrary failed generation/tool operations.

## Resource and cancellation limits

Local response caching is opt-in for each eligible service. An explicit service
opt-out wins over another service enabling the feature. Cached JSON is serialized
so a caller cannot mutate a future response through nested dictionaries or lists.
Matching cache misses share any generation already in flight. Callers retain independent
cancellation and response objects. Large key hashes and response copies share the
loaded account runtime's executor allowance with cache reads and writes.
TTL expiry occurs before capacity eviction. Item limits are supplemented by a
16 MiB budget for serialized responses and keys per account runtime. This bounds
stored content; it is not a precise limit on Python object/process memory.

Speech caching preserves per-service namespaces and item settings, with a 64 MiB
account-wide budget for audio and keys. Oversized items are returned without being
cached. Identical concurrent speech requests share a bounded owned task; cancellation
of one waiter leaves another waiter intact, while the last cancellation or entry
unload cancels and drains the work. Unrelated speech requests may run concurrently,
up to eight owned synthesis tasks. Each account shares two FFmpeg slots across
probes, conversion and stitching, with up to 32 waiting jobs. A running process holds its slot through cleanup,
including when an account reloads. Each account admits one long recording at a
time before reading the file, with up to 32 waiting jobs. Decoding reserves the
input size against the shared 250 MiB temporary storage budget. Sequential
transcription releases the FFmpeg slot before uploading the first chunk.

Provider rate headers support numeric and composite durations. The local guard
uses exhausted quota windows rather than unrelated healthy windows. The existing
TTS free-tier counter is conservative per-service accounting, not authoritative
organization-wide usage: request text is estimated locally and transport retries
are not individually charged by that counter.

Disk reads request at most the allowed byte limit plus one overflow byte. Permission
and HA path-allowlist checks remain in place. File work and image encoding use the
executor. Temporary ffmpeg files have one owner through creation, writing and
cleanup, including cancellation while executor work is still running. Process I/O
bounds audio output to 64 MiB and retained stderr to 64 KiB while draining pipes;
cancellation and timeout kill/reap the process.

STT still packages permitted input as WAV in memory. Small voice clips make this
cheap; measurements for large inputs and cache limits are recorded separately from
claims about actual device or provider performance.

## Validation and performance evidence

The primary and minimum Docker harnesses currently run HA 2026.12.0 with
`pytest-homeassistant` 2026.12.0 on a digest-pinned Python 3.14 slim image. Both install an explicit
Core version with its matching helper and verify that version after dependency
installation, including package consistency. An incompatible `HA_VERSION`
override fails instead of silently testing a downgraded Core. Component runtime
dependencies come from the installed Core's manifests. The test image includes
Git, ffmpeg and libturbojpeg, without unrelated integrations' dependencies.
`scripts/test --minimum` selects the separate minimum container.

Managed cloud install and session hooks live in `scripts/cloud-environment`.
They use the same Docker harness as CI, keep tests out of startup, and recreate
the container each session to refresh proxy settings. Session CA trust is supplied
through a build secret and runtime mount. Only explicit resets bypass caching.

Assist uses HA's prepared ChatLog prompt, current tool results and Probatio tool
schemas directly. Streaming forwards live text deltas to HA and records the final
assembled response in ChatLog. Action description YAML is parsed
once per HA instance; each refresh rebuilds the current service options once per
service type and copies the cached descriptions before adding those options.

Tests combine pure unit cases with real HA config entries, immutable subentries,
flow managers, entity/issue registries, service dispatch and ChatLog. Outbound Groq
I/O and external process boundaries are mocked. Every integration module and each
changed module must retain 100% statement coverage. Branch coverage is additional
evidence for error/cancellation paths, not a replacement for behavior tests.

Strict typing locates the exact installed HA source and checks the integration
against its real interfaces. Imported dependency internals are not themselves
checked as this integration's code. A separate positive/negative control confirms
that immutable data mutation and invalid callbacks/content are rejected.

To measure local runtime overhead independently of network latency:

```bash
scripts/test python -m pytest scripts/benchmark_runtime.py -q -s
scripts/test python scripts/importtime_profile.py --preload-home-assistant --runs 3
scripts/test python scripts/benchmark_tts_rate_limit.py
```

The runtime benchmark reports warmed setup, uncached service-dispatch latency and
maximum event-loop tick interval using real HA with deterministic fake provider I/O.
No absolute benchmark threshold is enforced across different hardware. Cold import
cost includes dependency initialization and is reported separately. The quality
label remains a repository self-assessment, not official Home Assistant approval.
