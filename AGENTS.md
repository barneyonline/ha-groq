# Repository guidelines

## Architecture

Read [the architecture guide](docs/architecture.md) before cross-cutting changes.
Under `custom_components/groq/`, start with:

- `__init__.py`, `runtime.py`, `config_flow.py` and `subentries.py` for setup and lifecycle.
- `api.py`, `model_registry.py` and `rate_limit.py` for provider access and discovery.
- `conversation.py`, `ai_task.py`, `streaming.py` and `tool_tasks.py` for Assist, AI Tasks, streamed responses and tool execution.
- `attachments.py`, `stt.py`, `long_recording.py` and `tts.py` for images, transcription and speech synthesis.
- `services.py`, `repairs.py` and `diagnostics.py` for actions and support.

## Environment and validation

Use Python 3.14 and the pinned Home Assistant Docker harness. Check `hacs.json`
for the supported minimum. Use `scripts/test --prepare` locally or
`scripts/cloud-environment start` in managed sessions. Reuse the worktree's
container. Reserve ha-runtime for manual UI checks. See [CONTRIBUTING.md](CONTRIBUTING.md)
for setup, dependency ownership, warning policy and optional codec checks.

Run focused tests during development. Before every push, run the full local
validation sequence in [Local validation](CONTRIBUTING.md#local-validation).
Fix failures and verify the final changes. Require 100% statement and branch coverage overall
and for every changed integration module using the same coverage data.

## Home Assistant patterns and tests

- Use four spaces, snake_case, explicit types and uppercase constants in `const.py`.
  Use async Home Assistant APIs, shared HTTP sessions and executor jobs for blocking I/O.
- Keep exception handling narrow. During setup use `ConfigEntryNotReady` for
  transient failures and `ConfigEntryAuthFailed` for invalid credentials.
- Use lazy logging. Keep API keys, prompts, transcripts, media and private tool
  data out of logs and PR evidence. Test redaction when diagnostics change.
- Pair changes with tests in `tests/components/groq/`. Exercise real Home Assistant
  entries, flows, registries, ChatLog and actions. Mock provider, camera and
  subprocess boundaries. Cover retries, cancellation, error paths and cleanup.
- Test changes to maintenance scripts and GitHub workflows in `tests/scripts/`.
  Use fixtures for issue labelling, release packaging and coverage reporting.
  Keep action references pinned to commit SHAs.

## Translations and documentation

Keep strings.json, English and full translations aligned. Use native phrasing
and preserve the speech-only exceptions documented in CONTRIBUTING.md.
Test affected repairs, services and selectors. Update README.md for behaviour,
model, option or usage changes, services.yaml for action changes and quality
scale evidence when affected. Update CHANGELOG.md only with a manifest version bump.

## Pull requests

Fetch origin, inspect status and divergence from main, and preserve unrelated work.
Use a focused branch, inspect staged paths and commit with an imperative summary.
Check for an open PR on the branch before creating one. Use the repository template
and a body file. Include exact commands, results, coverage and limitations.
Attach screenshots for UI flow changes. Reference issues until verified release.
Verify the PR base, head, checks and review feedback after publishing.
