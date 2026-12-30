"""Actual SDK count transport; no live inference, count service, or credentials."""
import asyncio
import hashlib
import json
from types import SimpleNamespace
from uuid import UUID

import anthropic
import httpx2
import pytest
from amplifier_core.message_models import ChatRequest, Message

import amplifier_module_provider_anthropic as module
from amplifier_module_provider_anthropic import AnthropicProvider, TokenCountError
from amplifier_module_provider_anthropic._count_observation import CountObservation, EVENT, RAW_EVENT
from tests._helpers import FakeCoordinator

MODEL = "claude-fable-5-2"
PRIVATE = "private-conversation-and-signed-thinking"
SECRET = "synthetic-api-key-not-for-recording"


def request(native=True):
    return ChatRequest(model=MODEL, messages=[Message(role="user", content=PRIVATE)],
        metadata={"purpose": "context-compaction", "native_compaction_request_context": True} if native else {})


async def exercise(*, raw, status=400, native=True, body=None, twice=False):
    provider = AnthropicProvider(api_key=SECRET, config={"default_model": MODEL, "raw": raw, "max_retries": 0})
    provider.coordinator = FakeCoordinator()
    calls, failures, results = [], [], []
    if body is None:
        body = {"type": "error", "error": {"type": "invalid_request_error",
                "message": "Unrecognized provider validation: " + PRIVATE}}

    def serve(wire):
        calls.append({"path": wire.url.path, "body": json.loads(wire.content),
                      "beta": wire.headers.get("anthropic-beta")})
        assert wire.url.path == "/v1/messages/count_tokens"
        return httpx2.Response(status, json=body if status != 200 else {"input_tokens": 1234},
                               headers={"request-id": "req_count_" + str(len(calls)), "x-private": SECRET})

    async with anthropic.AsyncAnthropic(api_key=SECRET, max_retries=0,
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(serve), trust_env=False)) as sdk:
        provider._client = sdk
        original = request(native)
        before = original.model_dump()
        for _ in range(2 if twice else 1):
            try:
                results.append(await provider.request_budget(original, context_estimate=1, require_measurement=True))
            except TokenCountError as error:
                failures.append(error.count_failure)
        assert original.model_dump() == before
    return calls, provider.coordinator.hooks.events, failures, results


@pytest.mark.parametrize("raw", [False, True])
def test_failed_maintenance_count_exact_body_correlation_and_raw_opt_in(raw, caplog):
    calls, events, failures, _ = asyncio.run(exercise(raw=raw))
    assert len(calls) == 1
    metadata = [row for event, row in events if event == EVENT]
    assert len(metadata) == 1
    row = metadata[0]
    assert str(UUID(row["count_id"])) == row["count_id"] == failures[0]["count_id"]
    assert row["phase"] == "failed" and row["purpose"] == "context-compaction" and row["native_summary"]
    assert row["request_id"] == "req_count_1" and row["status_code"] == 400
    assert row["detail_status"] == "unrecognized" and row["elapsed_ms"] >= 0
    canonical = json.dumps(calls[0]["body"], sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    assert row["request"]["sha256"] == hashlib.sha256(canonical).hexdigest()
    assert row["request"]["bytes"] == len(canonical)
    assert "compact-2026-09-04" in row["request"]["betas"]
    assert not row["request"]["controls"]["thinking"] and not row["request"]["controls"]["context_management"]
    ordinary = json.dumps([(name, data) for name, data in events if name != RAW_EVENT])
    assert PRIVATE not in ordinary + caplog.text and SECRET not in json.dumps(events) + caplog.text
    private = [data for name, data in events if name == RAW_EVENT]
    if raw:
        assert len(private) == 1
        assert private[0]["count_id"] == row["count_id"]
        assert private[0]["raw_request"] == calls[0]["body"]
        assert PRIVATE in private[0]["raw_response"]["error"]["message"]
        assert "extra_headers" not in private[0]["raw_request"]
    else:
        assert private == []
    assert not any(event.startswith("llm:") for event, _ in events)


def test_private_validation_copy_omits_credentials_headers_and_url_userinfo():
    calls, events, _, _ = asyncio.run(exercise(raw=True, body={"error": {
        "type": "invalid_request_error", "message": "invalid " + SECRET + " https://user:pass@proxy.invalid/",
        "api_key": SECRET}}))
    serialized = json.dumps(events)
    assert SECRET not in serialized and "user:pass" not in serialized and "x-private" not in serialized
    private = next(row for event, row in events if event == RAW_EVENT)
    assert "[REDACTED]" in private["raw_response"]["error"]["message"]
    assert len(calls) == 1


def test_repeated_failure_preserves_separate_attempts_while_old_warning_stays_deduped():
    calls, events, failures, _ = asyncio.run(exercise(raw=True, twice=True))
    assert len(calls) == 2
    assert len([event for event, _ in events if event == "provider:token_count_unavailable"]) == 1
    attempts = [row for event, row in events if event == EVENT]
    assert len(attempts) == 2 and attempts[0]["count_id"] != attempts[1]["count_id"]
    assert [row["count_id"] for row in attempts] == [row["count_id"] for row in failures]
    assert [row["request_id"] for row in attempts] == ["req_count_1", "req_count_2"]


@pytest.mark.parametrize("native,raw,observed", [(True, False, True), (False, True, True), (False, False, False)])
def test_success_count_id_only_for_maintenance_or_opted_in_foreground(native, raw, observed):
    calls, events, failures, results = asyncio.run(exercise(raw=raw, status=200, native=native))
    assert not failures and len(calls) == 1
    measurement = results[0]["measurement"]
    assert measurement["input_tokens"] == 1234
    assert ("count_id" in measurement) is observed
    assert not any(event == RAW_EVENT for event, _ in events)
    if observed:
        row = next(row for event, row in events if event == EVENT)
        assert row["phase"] == "completed" and row["count_id"] == measurement["count_id"]
    else:
        assert events == []


@pytest.mark.parametrize("mode", ["observer_error", "outer_timeout", "sdk_timeout", "cancel"])
def test_observation_does_not_change_cancellation_or_count_failure(mode, monkeypatch):
    async def run():
        provider = AnthropicProvider(api_key=SECRET, config={"default_model": MODEL, "raw": True})
        provider.coordinator = FakeCoordinator()
        calls, started = [], asyncio.Event()

        async def count(**kwargs):
            calls.append(kwargs)
            started.set()
            if mode in {"outer_timeout", "cancel"}:
                await asyncio.Event().wait()
            if mode == "sdk_timeout":
                raise anthropic.APITimeoutError(request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages/count_tokens"))
            return SimpleNamespace(input_tokens=10)

        if mode == "observer_error":
            async def broken(*args):
                raise ValueError(PRIVATE)
            provider.coordinator.hooks.emit = broken
        monkeypatch.setattr(module, "_COUNT_TOKENS_TIMEOUT_SECONDS", 0.01)
        provider.client.messages.count_tokens = count
        task = asyncio.create_task(provider.request_budget(request(), context_estimate=1, require_measurement=True))
        await started.wait()
        if mode == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        elif mode in {"outer_timeout", "sdk_timeout"}:
            with pytest.raises(TokenCountError) as raised:
                await task
            assert raised.value.count_failure["category"] == "timeout"
            row = next(row for event, row in provider.coordinator.hooks.events if event == EVENT)
            assert row["timeout_phase"] == ("sdk_timeout" if mode == "sdk_timeout" else "outer_deadline")
            assert raised.value.count_failure["count_id"] == row["count_id"]
        else:
            assert (await task)["measurement"]["input_tokens"] == 10
        assert len(calls) == 1
        await provider.close()
    asyncio.run(run())


def test_bounded_fingerprint_and_unknown_beta_never_export_arbitrary_values(monkeypatch):
    import amplifier_module_provider_anthropic._count_observation as observation
    monkeypatch.setattr(observation, "MAX_BYTES", 100)
    row = CountObservation({"model": MODEL, "messages": [{"role": "user", "content": PRIVATE * 100}],
        "extra_headers": {"anthropic-beta": PRIVATE, "Authorization": SECRET}},
        purpose="context-compaction", native_summary=True, raw=True)
    assert row.row["request"]["fingerprint_status"] == "bounded"
    assert row.row["request"]["unknown_beta_count"] == 1 and row.raw_body is None
    assert PRIVATE not in json.dumps(row.row) and SECRET not in json.dumps(row.row)
    assert row.private_failure(None, secret=SECRET, redact_text=lambda x: x) == {"raw_capture_status": "request_unavailable"}


def test_private_observer_timeout_is_visible_without_masking_original_failure(monkeypatch):
    async def run():
        provider = AnthropicProvider(api_key=SECRET, config={"default_model": MODEL, "raw": True})
        coordinator = FakeCoordinator()
        provider.coordinator = coordinator
        emit = coordinator.hooks.emit
        calls = []

        async def observe(event, data):
            if event == RAW_EVENT:
                await asyncio.Event().wait()
            await emit(event, data)

        async def count(**kwargs):
            calls.append(kwargs)
            raise anthropic.BadRequestError("private", response=httpx2.Response(400,
                request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages/count_tokens")),
                body={"error": {"type": "invalid_request_error", "message": PRIVATE}})

        coordinator.hooks.emit = observe
        provider.client.messages.count_tokens = count
        monkeypatch.setattr(module, "_COUNT_OBSERVER_TIMEOUT_SECONDS", 0.01)
        monkeypatch.setattr(module, "_COUNT_RAW_OBSERVER_TIMEOUT_SECONDS", 0.01)
        with pytest.raises(TokenCountError) as raised:
            await provider.request_budget(request(), context_estimate=1, require_measurement=True)
        rows = [row for event, row in coordinator.hooks.events if event == EVENT]
        assert len(rows) == 2 and rows[1]["phase"] == "capture_unavailable"
        assert rows[1]["capture_status"] == "timeout" and rows[1]["count_phase"] == "failed"
        assert rows[0]["count_id"] == rows[1]["count_id"] == raised.value.count_failure["count_id"]
        assert raised.value.count_failure["category"] == "invalid_request" and len(calls) == 1
        assert not any(event == RAW_EVENT for event, _ in coordinator.hooks.events)
        await provider.close()
    asyncio.run(run())


def test_large_private_text_does_not_enter_unbounded_url_pattern():
    text = "x" * 3_500_000
    observed = []

    def redact(value):
        assert len(value) <= 2048
        observed.append(value)
        return "[safe URL]"

    payload = {"model": MODEL, "messages": [{"role": "user", "content": text}]}
    trace = CountObservation(payload, purpose="context-compaction", native_summary=True, raw=True)
    result = trace.private_failure({"error": {"message": "x" * 5000 + ":@private.invalid"}},
                                   secret=SECRET, redact_text=redact)
    assert result["raw_request"] == payload
    assert result["raw_response"]["error"]["message"] == "[credential URL omitted]"
    assert observed == []


def test_oversize_error_retains_input_and_explicit_missing_response(monkeypatch):
    import amplifier_module_provider_anthropic._count_observation as observation
    monkeypatch.setattr(observation, "MAX_RESPONSE_BYTES", 100)
    trace = CountObservation({"model": MODEL, "messages": [{"role": "user", "content": PRIVATE}]},
                             purpose="context-compaction", native_summary=True, raw=True)
    result = trace.private_failure({"error": {"message": "x" * 101}}, secret=SECRET, redact_text=lambda x: x)
    assert result["raw_response"] == {"capture_status": "bounded"}
    assert result["raw_request"]["messages"][0]["content"] == PRIVATE


def test_concurrent_count_failures_keep_their_own_frozen_input_and_id():
    async def run():
        provider = AnthropicProvider(api_key=SECRET, config={"default_model": MODEL, "raw": True, "max_retries": 0})
        provider.coordinator = FakeCoordinator()
        entered, release = asyncio.Event(), asyncio.Event()
        calls = []

        async def serve(wire):
            calls.append(json.loads(wire.content))
            identity = str(len(calls))
            if len(calls) == 1:
                entered.set()
                await release.wait()
            else:
                release.set()
            return httpx2.Response(400, headers={"request-id": "req_" + identity},
                json={"error": {"type": "invalid_request_error", "message": "validation " + identity}})

        async with anthropic.AsyncAnthropic(api_key=SECRET, max_retries=0,
                http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(serve), trust_env=False)) as sdk:
            provider._client = sdk
            first = asyncio.create_task(provider.request_budget(request(), context_estimate=1, require_measurement=True))
            await entered.wait()
            other = request().model_copy(update={"messages": [Message(role="user", content="different-prefix")]})
            second = asyncio.create_task(provider.request_budget(other, context_estimate=1, require_measurement=True))
            outcomes = await asyncio.gather(first, second, return_exceptions=True)
        copies = {row["request_id"]: row for event, row in provider.coordinator.hooks.events if event == RAW_EVENT}
        assert len(calls) == len(copies) == 2
        for index, outcome in enumerate(outcomes, 1):
            assert isinstance(outcome, TokenCountError)
            row = copies["req_" + str(index)]
            assert row["raw_request"] == calls[index - 1]
            assert row["count_id"] == outcome.count_failure["count_id"]
        assert copies["req_1"]["count_id"] != copies["req_2"]["count_id"]
    asyncio.run(run())


def test_private_storage_has_separate_budget_from_metadata_and_count(monkeypatch):
    async def run():
        provider = AnthropicProvider(api_key=SECRET, config={"default_model": MODEL, "raw": True})
        provider.coordinator = FakeCoordinator()
        emit = provider.coordinator.hooks.emit
        calls = []

        async def observe(event, data):
            if event == RAW_EVENT:
                await asyncio.sleep(0.02)  # Exceeds metadata budget; within private capture budget.
            await emit(event, data)

        async def count(**kwargs):
            calls.append(kwargs)
            raise anthropic.BadRequestError("private", response=httpx2.Response(400,
                request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages/count_tokens")),
                body={"error": {"type": "invalid_request_error", "message": PRIVATE}})

        monkeypatch.setattr(module, "_COUNT_OBSERVER_TIMEOUT_SECONDS", 0.01)
        monkeypatch.setattr(module, "_COUNT_RAW_OBSERVER_TIMEOUT_SECONDS", 0.1)
        provider.coordinator.hooks.emit = observe
        provider.client.messages.count_tokens = count
        with pytest.raises(TokenCountError) as raised:
            await provider.request_budget(request(), context_estimate=1, require_measurement=True)
        events = provider.coordinator.hooks.events
        copy = next(row for event, row in events if event == RAW_EVENT)
        assert copy["count_id"] == raised.value.count_failure["count_id"]
        assert raised.value.count_failure["category"] == "invalid_request"
        assert len(calls) == 1 and calls[0]["timeout"] == 5.0
        assert not any(row.get("phase") == "capture_unavailable" for _, row in events)
        await provider.close()
    asyncio.run(run())


def test_request_budget_reports_exact_context_window_tokens():
    async def check(model: str, enable_1m: bool, runtime_max_input: int | None = None):
        provider = AnthropicProvider(
            api_key=SECRET,
            config={"default_model": model, "enable_1m_context": enable_1m, "max_retries": 0},
        )
        if runtime_max_input is not None:
            provider._runtime_model_info_cache[model] = module._RuntimeModelInfo(
                max_input_tokens=runtime_max_input,
            )
        def serve(wire):
            return httpx2.Response(200, json={"input_tokens": 500})
        async with anthropic.AsyncAnthropic(
            api_key=SECRET, max_retries=0,
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(serve), trust_env=False),
        ) as sdk:
            provider._client = sdk
            req = ChatRequest(model=model, messages=[Message(role="user", content="hi")])
            return await provider.request_budget(req, context_estimate=100, require_measurement=True)

    # 1. 1M-capable model with retention flag ON -> both window and allowance are 1M.
    decision_1m = asyncio.run(check(MODEL, True))
    assert decision_1m["context_window_tokens"] == 1_000_000
    assert decision_1m["input_limit_tokens"] == 1_000_000
    assert decision_1m["input_limit_independent_of_output"] is True

    # 2. 1M-capable model with retention flag OFF -> window stays 1M, allowance is 200k.
    decision_capped = asyncio.run(check(MODEL, False))
    assert decision_capped["context_window_tokens"] == 1_000_000
    assert decision_capped["input_limit_tokens"] == 200_000

    # 3. Genuinely 200k model (not 1M-capable) -> both window and allowance are 200k.
    decision_haiku = asyncio.run(check("claude-haiku-4-5", False))
    assert decision_haiku["context_window_tokens"] == 200_000
    assert decision_haiku["input_limit_tokens"] == 200_000

    # 4. Runtime model metadata takes precedence over static capabilities.
    decision_runtime = asyncio.run(check(MODEL, False, runtime_max_input=500_000))
    assert decision_runtime["context_window_tokens"] == 500_000
    assert decision_runtime["input_limit_tokens"] == 500_000
