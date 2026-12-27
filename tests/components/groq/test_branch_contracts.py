"""Exercise edge cases at Groq's Home Assistant boundaries."""

import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock

import probatio
import pytest
from homeassistant.exceptions import HomeAssistantError
from homeassistant.data_entry_flow import FlowResultType

from custom_components import groq
from custom_components.groq import (
    ai_task,
    api,
    audio_files,
    chat,
    flow_schemas,
    long_recording,
    prompt_cache,
    services,
    text_generation,
    tool_admission,
    tool_tasks,
    tts,
)


def test_structured_fallback():
    assert ai_task._strip_json_fence("```json\n{}") == "{}"
    assert ai_task._structure_description(probatio.Schema({"title": str})).startswith(
        "- title ["
    )
    assert ai_task._can_retry_structured_error(
        api.GroqApiError("json_validate_failed", status=400)
    )
    for kind in ("select", "number"):
        expected = "string" if kind == "select" else "number"
        assert text_generation.selector_to_json_schema(
            NS(selector_type=kind, config={})
        ) == {"type": expected}


def test_service_defaults():
    assert (
        flow_schemas._response_format_default({"response_format": "bogus"})
        == flow_schemas.DEFAULT_RESPONSE_FORMAT
    )
    tools = {"compound_builtin_tools": ["web_search"]}
    assert flow_schemas.clean_service_input(tools)["compound_builtin_tools"] == [
        "web_search"
    ]
    registry = NS(completion_token_limit=lambda _: None, supports=lambda *_: True)
    assert (
        text_generation.service_max_tokens(
            NS(data={}, options={}), {"max_tokens": 42, "model": "custom"}, registry
        )
        == 42
    )
    assert (
        text_generation.request_body_options_validation_error(
            registry,
            "groq/compound",
            {"compound_custom": {"tools": {"enabled_tools": ["web_search"]}}},
        )
        is None
    )


def test_optional_chat_fields():
    assert (
        chat._SystemPromptIndex().system_instructions(
            [{}, {"role": "system", "content": ""}]
        )
        == []
    )
    tool = NS(name="search", parameters=probatio.Schema({}), description="")
    assert "description" not in chat._format_tool(tool)["function"]
    parts = [{}, None, {"text": "hello"}]
    assert (
        api.extract_chat_text({"choices": [{"message": {"content": parts}}]}) == "hello"
    )


def test_audio_boundaries():
    assert long_recording._merge("Finished.", "finished") == "Finished."
    assert tts._audio_needs_compatibility_transcode(
        b"RIFF" + bytes(4) + b"WAVEJUNK" + bytes(4)
    )
    with pytest.raises(ValueError, match="boolean"):
        tts._normalize_bool_option("invalid", "cache")
    api._ensure_response_content_length(NS(headers={"content-length": "8"}), 8, "audio")


@pytest.mark.parametrize("error", [FileNotFoundError(), OSError("denied")])
@pytest.mark.asyncio
async def test_ffmpeg_probe_does_not_raise_repairs(monkeypatch, error, caplog):
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(side_effect=error))
    entity = NS(_update_ffmpeg_repair=Mock())
    with pytest.raises(HomeAssistantError):
        await tts.GroqTTSEntity._async_execute_ffmpeg(
            entity, ["ffmpeg"], create_repair=False
        )
    assert "ffmpeg" in caplog.text.lower()
    entity._update_ffmpeg_repair.assert_not_called()


@pytest.mark.asyncio
async def test_audio_directory_failures(caplog):
    async def chunks():
        yield b"unused"

    executor = AsyncMock(side_effect=OSError("denied"))
    hass = NS(async_add_executor_job=executor)
    await audio_files._async_remove_audio_directory(hass, "unused", None, 0)
    assert "Could not remove" in caplog.text
    with pytest.raises(OSError, match="denied"):
        async with audio_files.async_audio_chunk_paths(hass, chunks()):
            pytest.fail("Directory creation failed")
    assert executor.await_count == 2


@pytest.mark.asyncio
async def test_cancelled_cache_job_and_stale_expiry():
    cache = prompt_cache.GroqPromptCache()
    cache._job_slots = asyncio.Semaphore(1)
    await cache._async_reserve_job_slot(wait_for_slot=True)
    assert cache._job_slots.locked()
    future = asyncio.get_running_loop().create_future()
    future.cancel()
    cache._job_finished(future)
    assert not cache._job_slots.locked()
    cache._expiry_heap.append((0, "evicted"))
    cache._purge_expired()
    assert not cache._expiry_heap


@pytest.mark.asyncio
async def test_concurrent_nested_waiters():
    slots = tool_admission.ToolCallSlots(1)
    await slots.acquire()
    permit = tool_admission._ToolPermit(slots)
    permit.waiting_for[slots] = 1
    assert not await tool_admission._async_acquire_tool_slot(
        {slots: {permit}}, slots, (permit,)
    )
    assert permit.waiting_for[slots] == 1
    slots.release()


@pytest.mark.asyncio
async def test_external_tool_stays_external(hass):
    async def add(content, *, tool_call_tasks):
        assert not tool_call_tasks
        yield content

    log = NS(llm_api=Mock(), async_add_assistant_content=add)
    await tool_tasks.async_add_tool_batch(
        log, NS(tool_calls=[NS(external=True)]), api.GroqApiClient(hass, api_key="fake")
    )


@pytest.mark.asyncio
async def test_missing_user_access():
    hass = NS(auth=NS(async_get_user=AsyncMock(return_value=None)))
    with pytest.raises(services.Unauthorized):
        await services._ensure_media_access(
            hass, NS(context=NS(user_id="gone")), entity_id="camera.test"
        )


@pytest.mark.asyncio
async def test_expired_refresh_does_not_update_repairs(hass, monkeypatch):
    runtime = NS(
        client=NS(
            async_list_models=AsyncMock(return_value=[]), can_update_repairs=False
        ),
        model_registry=NS(replace_discovered=Mock(), models={}),
    )
    monkeypatch.setattr(
        services, "_runtime_from_call", AsyncMock(return_value=(None, runtime))
    )
    reconcile = Mock()
    monkeypatch.setattr(services, "async_reconcile_entry_issues", reconcile)
    result = await services._handle_list_models(hass)(
        NS(data={"config_entry_id": "test", "refresh": True})
    )
    runtime.client.async_list_models.assert_awaited_once()
    assert not result["models"]
    reconcile.assert_not_called()


@pytest.mark.asyncio
async def test_user_form_before_credentials(hass):
    from custom_components.groq.config_flow import GroqConfigFlow

    flow = GroqConfigFlow()
    flow.hass = hass
    result = await flow.async_step_user()
    assert result["type"] is FlowResultType.FORM


@pytest.mark.asyncio
async def test_unload_without_runtime(monkeypatch):
    monkeypatch.setattr(services, "async_update_service_descriptions", AsyncMock())
    unload = AsyncMock()
    entry = NS(entry_id="missing")
    await groq.async_unload_entry(
        NS(config_entries=NS(async_unload_platforms_or_raise=unload)), entry
    )
    unload.assert_awaited_once_with(entry, [])


@pytest.mark.asyncio
async def test_text_stream_filters_metadata(hass, monkeypatch):
    client = api.GroqApiClient(hass, api_key="fake")

    async def chunks(*args, **kwargs):
        yield "text"
        yield api.ChatCompletionResult("text", None, {}, {})

    monkeypatch.setattr(client, "_async_stream_completion", chunks)
    request = api.TextGenerationRequest(prompt="example", model="custom")
    assert [chunk async for chunk in client.async_stream_text(request)] == ["text"]
    finished = asyncio.create_task(asyncio.sleep(0))
    await finished
    replacement = NS(task=asyncio.current_task())
    client._model_refresh = replacement
    client._model_refresh_finished(finished)
    assert client._model_refresh is replacement
    client._model_refresh = None
    speech = api.SpeechRequest(
        "text", "custom", "voice", cache_max=0, protect_free_tier=False
    )
    assert len(client.check_tts_batch([speech, speech])) == 2


@pytest.mark.asyncio
async def test_inflight_stream_shutdown(hass):
    from .test_coverage_gaps import DummySession, JsonResponse, StreamResponse
    from custom_components.groq.errors import GroqRateLimitExceeded

    class LateResponse(JsonResponse):
        async def __aenter__(self):
            await client.async_shutdown()
            return self

    session = DummySession(
        [
            StreamResponse(200, ["data: []", 'data: {"ok":true}', "data: [DONE]"]),
            LateResponse(429, {"error": "late"}, {"retry-after": "1"}),
        ]
    )
    client = api.GroqApiClient(hass, api_key="fake", session=session)
    events = [
        event
        async for event in client._request_stream(
            "POST", "/chat/completions", json_payload={}
        )
    ]
    assert events == [{"ok": True}]
    with pytest.raises(GroqRateLimitExceeded):
        async for _ in client._request_stream(
            "POST", "/chat/completions", json_payload={}
        ):
            pytest.fail("Rejected stream produced an event")


@pytest.mark.asyncio
async def test_reservation_skips_unsupported_ai_task(hass):
    from .test_lifecycle_contracts import account, registry_service
    from custom_components.groq.subentries import async_migrate_service_ids

    image = registry_service("image_recognition")
    image["data"]["unique_id"] = "legacy-image"
    entry = account(hass, services=[image])
    async_migrate_service_ids(hass, entry, frozenset())
    runtime = NS(
        legacy_tts_id=None,
        services_by_type={"text_generation": [{"subentry_id": "text"}]},
        supports_ai_task=Mock(return_value=False),
    )
    with groq._reserve_service_ids(hass, entry, runtime):
        assert all(
            domain != "ai_task" for domain, _ in hass.data[groq._PENDING_ENTITIES]
        )
    runtime.supports_ai_task.assert_called_once()


@pytest.mark.asyncio
async def test_repair_history_for_shared_and_removed_services(hass):
    from .test_lifecycle_contracts import account, text_service, TEXT_MODEL
    from custom_components.groq import repairs
    from homeassistant.helpers import issue_registry as ir

    first = text_service()
    second = {**text_service(), "subentry_id": "other"}
    for service in (first, second):
        service["data"]["unique_id"] = "shared"
    entry = account(hass, services=[first, second])
    key = repairs._RepairKey(repairs.ISSUE_MODEL_ACCESS, TEXT_MODEL)
    issue_id = key.issue_id(entry.entry_id, "shared")
    ir.async_create_issue(
        hass,
        "groq",
        issue_id,
        is_fixable=False,
        is_persistent=True,
        severity=ir.IssueSeverity.ERROR,
        translation_key="model_access",
    )
    repairs.async_delete_model_access_issue(
        hass, TEXT_MODEL, "text-service", entry_id=entry.entry_id
    )
    repairs.async_delete_model_access_issue(
        hass, TEXT_MODEL, "removed", entry_id=entry.entry_id
    )
    assert ir.async_get(hass).async_get_issue("groq", issue_id) is not None
    ffmpeg = repairs._RepairKey(repairs.ISSUE_FFMPEG_MISSING)
    issue = NS(
        active=True,
        is_persistent=True,
        translation_placeholders={},
        translation_key=ffmpeg.issue_type,
        issue_id=ffmpeg.issue_id(entry.entry_id, "text-service"),
    )
    indexes = {entry.entry_id: repairs._services_by_identifier(entry)}
    assert (
        repairs._recover_legacy_issue_data(issue, {entry.entry_id: entry}, indexes)
        is None
    )
