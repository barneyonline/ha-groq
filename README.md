<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme-banner-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/readme-banner-light.png">
  <img src="docs/images/readme-banner-light.png" alt="Groq — Text, voice and vision for Home Assistant. Cyan glass cloud and speech symbols connect to a ceramic smart home." width="1200">
</picture>

<p align="center">
  <a href="https://github.com/barneyonline/ha-groq/releases"><img src="https://img.shields.io/github/v/release/barneyonline/ha-groq?display_name=tag&amp;sort=semver" alt="Latest release"></a>
</p>

<p align="center">Bring Groq to Assist, voice pipelines and automations in Home Assistant.</p>

<p align="center">
  <a href="#get-started">Install</a> ·
  <a href="#key-features">Features</a> ·
  <a href="#at-a-glance">Screenshots</a> ·
  <a href="https://github.com/barneyonline/ha-groq/wiki">Documentation</a>
</p>

> [!IMPORTANT]
> This is an unofficial community project, not affiliated with, endorsed by, or supported by Groq. Model availability, limits and billing are controlled by Groq and can vary by account, project and model.

## Key features

- **Assist conversations:** Streaming replies, Home Assistant tools and optional browser search with citations. Qwen 3.8 accepts three images across the current input and retained history. Image requests have a 20 MB limit including encoding and text. Each tool round accepts up to 64 Home Assistant calls. Up to eight calls run at a time across all Assist and AI Task turns on a Groq account entry.
- **AI Tasks and automations:** Generate text and validated structured output.
- **Speech recognition:** Voice pipelines, recorded-audio transcription with optional [long recording support](docs/user-guide.md#long-recordings) and translation into English.
- **Text-to-speech:** English and Saudi Arabic Orpheus voices, model-specific language and playback options and optional Long TTS.
- **Image recognition:** Analyze camera and media images, extract text or return [structured camera results](docs/user-guide.md#structured-camera-analysis) for automations.
- **Usage and diagnostics:** Optional token and provider response-time sensors, [local operation timings](docs/user-guide.md#usage-sensors), local caching and per-service rate-limit protection. Matching text and vision cache misses can share an in-flight request. Large cache operations wait for executor capacity.

On Home Assistant 2027.1 and later, the action editor shows schema name and strict mode for image analysis once you supply a schema, and timestamp options for transcription when you select verbose JSON. Core also masks service names, model names and ownership IDs in repair data and translation placeholders in diagnostics. Issue IDs remain visible. On 2026.12, all fields remain visible and Core omits this extra redaction. Review diagnostics before sharing.

## At a glance

Configure an Assist agent and a voice for your announcements.

<!-- Inline images wrap onto separate rows on narrow screens. Keep their natural proportions. -->
<p align="center">
  <a href="docs/images/text-generation.jpg"><img src="docs/images/text-generation.jpg" alt="Text Generation configuration showing GPT-OSS, the system prompt, Assist tools, temperature and free-tier protection" width="285" align="top"></a>
  &nbsp;
  <a href="docs/images/text-to-speech.jpg"><img src="docs/images/text-to-speech.jpg" alt="Text-to-Speech configuration showing Orpheus, the autumn voice, audio formats, sample rate and speed" width="285" align="top"></a>
</p>

<details>
<summary>More screenshots · speech recognition and image analysis</summary>

### Speech-to-Text and Image Recognition

<p align="center">
  <a href="docs/images/speech-to-text.jpg"><img src="docs/images/speech-to-text.jpg" alt="Speech-to-Text configuration showing the Whisper model, language hint and free-tier protection" width="285" align="top"></a>
  &nbsp;
  <a href="docs/images/image-recognition.jpg"><img src="docs/images/image-recognition.jpg" alt="Image Recognition configuration showing the model, system prompt and free-tier protection" width="285" align="top"></a>
</p>

</details>

## Get started

<!-- ha-marketplace:exclude-start -->

[![Open Groq in the Home Assistant Marketplace](https://my.home-assistant.io/badges/marketplace_repository.svg)](https://my.home-assistant.io/redirect/marketplace_repository/?owner=barneyonline&repository=ha-groq&category=integration)

Install Groq from the Marketplace and restart Home Assistant if prompted.

<!-- ha-marketplace:exclude-end -->

1. Go to **Settings → Devices & services → Add integration → Groq**.
2. Add your [Groq API key](https://console.groq.com/), then add Text Generation, Speech-to-Text, Text-to-Speech or Image Recognition services.

Requires **Home Assistant 2026.12.0+**, a Groq API key and internet access. Some audio processing options require `ffmpeg`.

## Documentation

[Open the wiki](https://github.com/barneyonline/ha-groq/wiki) for setup, usage and troubleshooting.

| Guide | Covers |
| --- | --- |
| [Account and service setup](https://github.com/barneyonline/ha-groq/wiki/Account-and-Service-Setup) | API keys and named services |
| [Text Generation](https://github.com/barneyonline/ha-groq/wiki/Text-Generation) | Assist, AI Tasks and text actions |
| [Speech-to-Text](https://github.com/barneyonline/ha-groq/wiki/Speech-to-Text) | Transcription, language hints for 44 languages and translation |
| [Text-to-Speech](https://github.com/barneyonline/ha-groq/wiki/Text-to-Speech) | Voices and playback options |
| [Image Recognition](https://github.com/barneyonline/ha-groq/wiki/Image-Recognition) | Image analysis and text extraction |
| [Usage and diagnostics](https://github.com/barneyonline/ha-groq/wiki/Usage-and-Diagnostics) | Sensors, usage scope and diagnostics |
| [Troubleshooting](https://github.com/barneyonline/ha-groq/wiki/Troubleshooting) | Authentication, models and request failures |
| [Development](https://github.com/barneyonline/ha-groq/wiki/Development) | Tests and contributions |

Full configuration, action examples, limitations and removal: **[Groq user guide](docs/user-guide.md)**.

Home Assistant hides model-access repairs for disabled Groq accounts and keeps
their dismissals when you re-enable the account.

<details>
<summary>Compatibility and service limits</summary>

Groq is a cloud service. Models and request options vary by account and can change. Long TTS uses additional CPU and API quota. Each account runs up to two FFmpeg processes at a time. Up to 32 more audio jobs can wait for a slot. Further jobs fail while the queue is full. Local media and audio actions retain administrator and allowed-path restrictions.

Actions require a loaded Groq account. Choose a service from the dropdown to save its stable ID. If two services share a name, a name-based automation must use an unambiguous ID. The media picker and YAML media-source IDs both work for image and recorded audio actions.

Reconfigure a service to [reset text generation and speech options](docs/user-guide.md#configuration). Image Recognition has its own **Local response cache** switch. OGG supports 8000, 16000, 24000 and 48000 Hz. Home Assistant receives MULAW audio in a WAV container to preserve playback speed.

Text requests already sent to Groq can still return their results after unload, while the retired account's local usage and response cache stay cleared.

With free-tier protection enabled, long recordings check for an active service cooldown before joining the queue, reading the file, starting FFmpeg and preparing each WAV chunk. If Groq rate-limits a model detail request during a refresh, the integration skips pending detail requests and keeps the catalog information for those models.

TTS free-tier protection conservatively counts each attempted HTTP request, including retries after network failures before a response starts. Cached speech adds no local usage, and identical requests sharing one synthesis count once per HTTP attempt.

The user guide covers [supported functionality](docs/user-guide.md#supported-functionality), [configuration and cache budgets](docs/user-guide.md#configuration), [browser search](docs/user-guide.md#streaming-and-browser-search), [sensor scope](docs/user-guide.md#usage-sensors), [known limitations](docs/user-guide.md#known-limitations) and [removal](docs/user-guide.md#removal).

</details>

---

[![Tests](https://img.shields.io/github/actions/workflow/status/barneyonline/ha-groq/tests.yml?branch=main&label=tests)](https://github.com/barneyonline/ha-groq/actions/workflows/tests.yml)
[![Codecov](https://codecov.io/gh/barneyonline/ha-groq/branch/main/graph/badge.svg)](https://codecov.io/gh/barneyonline/ha-groq)
[![Hassfest](https://img.shields.io/github/actions/workflow/status/barneyonline/ha-groq/hassfest.yml?branch=main&label=hassfest)](https://github.com/barneyonline/ha-groq/actions/workflows/hassfest.yml)
[![Quality scale: Platinum](https://img.shields.io/badge/quality%20scale-platinum-blue)](quality_scale.yaml)
[![Stars](https://img.shields.io/github/stars/barneyonline/ha-groq)](https://github.com/barneyonline/ha-groq/stargazers)
[![License](https://img.shields.io/github/license/barneyonline/ha-groq)](LICENSE)
[![Open Issues](https://img.shields.io/github/issues/barneyonline/ha-groq)](https://github.com/barneyonline/ha-groq/issues)
![Development Status](https://img.shields.io/badge/development-active-success?style=flat-square)

[Development and cloud environment setup](CONTRIBUTING.md#managed-cloud-environment)
