"""Tests for family glob pattern resolution and track-latest-family metadata."""

from __future__ import annotations

import asyncio
from collections import deque
from copy import deepcopy
import json
from typing import Any

import httpx2
import pytest
import pytest_asyncio
from anthropic import AsyncAnthropic
from amplifier_core.llm_errors import (
    ContextLengthError as KernelContextLengthError,
    InvalidRequestError as KernelInvalidRequestError,
)
from amplifier_core.message_models import ChatRequest, Message

import amplifier_module_provider_anthropic as module
from amplifier_module_provider_anthropic import AnthropicProvider, _compaction, mount
from amplifier_module_provider_anthropic._model_listing import (
    is_model_pattern,
    resolve_model_pattern,
)
from tests._helpers import FakeCoordinator
from tests.test_model_discovery import _page, wire  # noqa: F401


def _request(text: str = "hello", **kwargs) -> ChatRequest:
    return ChatRequest(messages=[Message(role="user", content=text)], **kwargs)


class _MountCoordinator(FakeCoordinator):
    def __init__(self) -> None:
        super().__init__()
        self.mounted: dict[str, dict[str, Any]] = {}
        self.contributors: list[tuple[str, str, Any]] = []

    async def mount(self, kind: str, component: Any, *, name: str) -> None:
        self.mounted.setdefault(kind, {})[name] = component

    def register_contributor(self, channel: str, name: str, callback: Any) -> None:
        self.contributors.append((channel, name, callback))


def _message_payload(model: str = "claude-sonnet-5-6") -> dict[str, Any]:
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {
            "input_tokens": 10,
            "output_tokens": 5,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        },
    }


class _MockAnthropicWire:
    """In-process HTTP transport for real AsyncAnthropic (/v1/models + /v1/messages)."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.model_requests: list[httpx2.Request] = []
        self.message_requests: list[dict[str, Any]] = []
        self.message_headers: list[dict[str, str]] = []
        self.model_responses: deque[Any] = deque()
        self.message_responses: deque[Any] = deque()
        self.clients: list[AsyncAnthropic] = []
        self._model_hook: Any = None

        def _make_client(**kwargs: Any) -> AsyncAnthropic:
            client = AsyncAnthropic(
                **kwargs,
                http_client=httpx2.AsyncClient(
                    transport=httpx2.MockTransport(self._handle), trust_env=False
                ),
            )
            self.clients.append(client)
            return client

        monkeypatch.setattr(module, "AsyncAnthropic", _make_client)

    @staticmethod
    def _coerce_response(response: Any) -> httpx2.Response:
        if isinstance(response, Exception):
            raise response
        return (
            response
            if isinstance(response, httpx2.Response)
            else httpx2.Response(200, json=response)
        )

    async def _handle(self, request: httpx2.Request) -> httpx2.Response:
        path = request.url.path
        if request.method == "GET" and path.endswith("/v1/models"):
            self.model_requests.append(request)
            if self._model_hook is not None:
                res = await self._model_hook(request)
                if res is not None:
                    return res
            return self._coerce_response(self.model_responses.popleft())
        if request.method == "GET" and "/v1/models/" in path:
            return httpx2.Response(
                404,
                json={
                    "type": "error",
                    "error": {"type": "not_found_error", "message": "not found"},
                },
            )
        if request.method == "POST" and path.endswith("/v1/messages"):
            body = json.loads(request.content.decode("utf-8"))
            self.message_requests.append(body)
            self.message_headers.append(dict(request.headers))
            if self.message_responses:
                return self._coerce_response(self.message_responses.popleft())
            return httpx2.Response(200, json=_message_payload(body["model"]))
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    def provider(self, model: str = "claude-sonnet-*", **config: Any) -> AnthropicProvider:
        return AnthropicProvider(
            api_key="test-key",
            config={
                "default_model": model,
                "enable_prompt_caching": False,
                "use_streaming": False,
                **config,
            },
            coordinator=FakeCoordinator(),
        )

    async def close(self) -> None:
        for client in self.clients:
            await client.close()


@pytest_asyncio.fixture
async def api_wire(monkeypatch: pytest.MonkeyPatch):
    mock_wire = _MockAnthropicWire(monkeypatch)
    try:
        yield mock_wire
    finally:
        await mock_wire.close()


# ---------------------------------------------------------------------------
# Pure pattern detection & ranking
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model_id,expected",
    [
        ("claude-sonnet-*", True),
        ("claude-opus-5-?", True),
        ("claude-sonnet-[5-9]*", True),
        ("claude-sonnet-5-6", False),
        ("claude-opus-5-5", False),
        ("claude-sonnet-latest", False),
        ("my-proxy-model", False),
    ],
)
def test_is_model_pattern(model_id: str, expected: bool) -> None:
    assert is_model_pattern(model_id) is expected


@pytest.mark.parametrize(
    "pattern,candidates,expected",
    [
        (
            "claude-sonnet-*",
            ["claude-sonnet-5-6", "claude-sonnet-5-7", "claude-sonnet-5-7-20270301"],
            "claude-sonnet-5-7",
        ),
        (
            "claude-opus-*",
            ["claude-opus-5-6", "claude-opus-6-0", "claude-opus-5-10"],
            "claude-opus-6-0",
        ),
        (
            "claude-sonnet-*",
            ["claude-sonnet-5-7-preview", "claude-sonnet-5-7"],
            "claude-sonnet-5-7",
        ),
        # Higher-version previews must NEVER outrank a stable release.
        (
            "claude-sonnet-*",
            ["claude-sonnet-5-6", "claude-sonnet-5-7-preview"],
            "claude-sonnet-5-6",
        ),
        (
            "claude-sonnet-*",
            ["claude-sonnet-5-6", "claude-sonnet-6-preview-20270101"],
            "claude-sonnet-5-6",
        ),
        # When only previews match, rank by highest preview version.
        (
            "claude-sonnet-*",
            ["claude-sonnet-5-6-preview", "claude-sonnet-5-7-preview"],
            "claude-sonnet-5-7-preview",
        ),
        (
            "claude-sonnet-*-preview",
            ["claude-sonnet-5-6", "claude-sonnet-5-7-preview"],
            "claude-sonnet-5-7-preview",
        ),
        (
            "claude-haiku-*",
            ["claude-haiku-5-5-20260101", "claude-haiku-5-5-20261101"],
            "claude-haiku-5-5-20261101",
        ),
        (
            "claude-opus-*",
            ["claude-opus-6-0", "claude-opus-6"],
            "claude-opus-6",
        ),
        (
            "CLAUDE-SONNET-*",
            ["claude-sonnet-5-6", "claude-opus-5-6"],
            "claude-sonnet-5-6",
        ),
        (
            "claude-sonnet-*",
            ["claude-sonnet-5-6", "claude-sonnet-5-6-unknown"],
            "claude-sonnet-5-6",
        ),
        (
            "claude-nonexistent-*",
            ["claude-sonnet-5-6", "claude-opus-5-6"],
            None,
        ),
    ],
)
def test_resolve_model_pattern_ranking(
    pattern: str, candidates: list[str], expected: str | None
) -> None:
    assert resolve_model_pattern(pattern, candidates) == expected


# ---------------------------------------------------------------------------
# Offline static fallback resolution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "pattern,expected",
    [
        ("claude-sonnet-*", "claude-sonnet-5-6"),
        ("claude-opus-*", "claude-opus-5-6"),
        ("claude-haiku-*", "claude-haiku-5-5"),
        ("claude-fable-*", "claude-fable-5-2"),
    ],
)
def test_offline_sync_resolution_uses_static_fallback(
    pattern: str, expected: str
) -> None:
    provider = AnthropicProvider(config={"default_model": pattern})
    assert provider.default_model == pattern
    assert provider._configured_default_model == pattern
    assert provider._resolve_model_sync(pattern) == expected
    assert provider._client is None

    info = provider.get_info()
    assert info.defaults["model"] == expected
    assert info.defaults["max_tokens"] == 128000
    assert info.defaults["max_output_tokens"] == 128000
    assert info.defaults["temperature"] is None
    assert "thinking" in info.capabilities
    assert provider._client is None


@pytest.mark.asyncio
async def test_offline_async_resolution_falls_back_cleanly_when_list_models_fails(
    api_wire: _MockAnthropicWire,
) -> None:
    api_wire.model_responses.append(httpx2.ConnectError("network unreachable"))
    provider = api_wire.provider("claude-sonnet-*")

    await provider.complete(_request())
    await provider.complete(_request())

    assert [req["model"] for req in api_wire.message_requests] == [
        "claude-sonnet-5-6",
        "claude-sonnet-5-6",
    ]
    # Attempted live discovery once, cached static resolution for session stability.
    assert len(api_wire.model_requests) == 1


# ---------------------------------------------------------------------------
# Live discovery, session stability, active-only filtering & cancellation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_list_models_resolves_future_models_and_prefers_stable_over_preview(
    api_wire: _MockAnthropicWire,
) -> None:
    api_wire.model_responses.append(
        _page(
            "claude-sonnet-5-7-20270301",
            "claude-sonnet-5-7",
            "claude-sonnet-6-preview-20270101",
            "claude-opus-6-0",
            "claude-sonnet-5-6",
        )
    )
    provider = api_wire.provider("claude-sonnet-*")

    await provider.complete(_request())
    await provider.complete(_request(), model="claude-opus-*")

    assert [req["model"] for req in api_wire.message_requests] == [
        "claude-sonnet-5-7",
        "claude-opus-6-0",
    ]
    # Both patterns resolved from the single active live discovery call.
    assert len(api_wire.model_requests) == 1
    assert api_wire.model_requests[0].url.params.get_list("lifecycle[]") == ["active"]
    assert provider.get_info().defaults["model"] == "claude-sonnet-5-7"


@pytest.mark.asyncio
async def test_session_stability_reuses_cached_model_without_refetching(
    api_wire: _MockAnthropicWire,
) -> None:
    api_wire.model_responses.append(_page("claude-sonnet-5-7"))
    api_wire.model_responses.append(_page("claude-sonnet-5-8"))
    provider = api_wire.provider("claude-sonnet-*")

    await provider.complete(_request("turn 1"))
    # Even if a later list_models() discovers 5-8, the pinned pattern stays stable.
    await provider.list_models()
    await provider.complete(_request("turn 2"))
    await provider.complete(_request("turn 3"))

    assert [req["model"] for req in api_wire.message_requests] == [
        "claude-sonnet-5-7",
        "claude-sonnet-5-7",
        "claude-sonnet-5-7",
    ]
    assert len(api_wire.model_requests) == 2


@pytest.mark.asyncio
async def test_concurrent_first_calls_trigger_at_most_one_discovery(
    api_wire: _MockAnthropicWire,
) -> None:
    async def _slow_models(request: httpx2.Request) -> httpx2.Response:
        await asyncio.sleep(0.01)
        return httpx2.Response(200, json=_page("claude-sonnet-5-7"))

    api_wire._model_hook = _slow_models
    provider = api_wire.provider("claude-sonnet-*")

    await asyncio.gather(
        provider.complete(_request("a")),
        provider.complete(_request("b")),
    )

    assert len(api_wire.model_requests) == 1
    assert [req["model"] for req in api_wire.message_requests] == [
        "claude-sonnet-5-7",
        "claude-sonnet-5-7",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("filter_lifecycle", ["retired", "deprecated"])
async def test_inference_discovery_never_selects_retired_or_deprecated_models(
    api_wire: _MockAnthropicWire,
    filter_lifecycle: str,
) -> None:
    non_active_page = _page("claude-sonnet-4-6", lifecycle=filter_lifecycle)
    active_page = _page("claude-sonnet-5-7", lifecycle="active")
    # First list_models() uses the user's retired/deprecated filter; inference
    # discovery must explicitly request lifecycle[]=active instead of promoting
    # the retired/deprecated listing into _discovered_active_models.
    api_wire.model_responses.extend([non_active_page, active_page])

    provider = api_wire.provider(
        "claude-sonnet-*",
        model_filters={"lifecycle": [filter_lifecycle]},
    )

    listed = await provider.list_models()
    assert [m.id for m in listed] == ["claude-sonnet-4-6"]
    assert provider._discovered_active_models == ()
    assert provider._active_models_discovered is False

    await provider.complete(_request())
    assert [req["model"] for req in api_wire.message_requests] == ["claude-sonnet-5-7"]
    assert [
        r.url.params.get_list("lifecycle[]") for r in api_wire.model_requests
    ] == [[filter_lifecycle], ["active"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("filter_lifecycle", ["retired", "deprecated"])
async def test_inference_discovery_ignores_non_active_entries_even_when_server_ignores_query(
    api_wire: _MockAnthropicWire,
    filter_lifecycle: str,
) -> None:
    # When live active discovery succeeds and finds no matching active models
    # (even if the static fallback model itself is retired/deprecated), inference
    # must fail closed rather than dispatching to a retired or static model.
    api_wire.model_responses.append(
        _page("claude-sonnet-5-6", "claude-sonnet-4-6", lifecycle=filter_lifecycle)
    )
    provider = api_wire.provider(
        "claude-sonnet-*",
        model_filters={"lifecycle": [filter_lifecycle]},
    )

    with pytest.raises(KernelInvalidRequestError) as exc_info:
        await provider.complete(_request())
    assert exc_info.value.retryable is False
    assert api_wire.message_requests == []
    assert provider._discovered_active_models == ()
    assert provider._active_models_discovered is True
    tracks = {t["id"]: t for t in provider.get_model_list_info()["family_tracks"]}
    assert tracks["claude-sonnet-*"]["source"] == "live"
    assert tracks["claude-sonnet-*"]["resolved_model"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "override",
    [
        {"model": "claude-sonnet-*"},
        {"extra_body": {"model": "claude-sonnet-*"}},
    ],
)
async def test_model_override_pattern_strips_incompatible_sampling_params(
    api_wire: _MockAnthropicWire,
    override: dict,
) -> None:
    # Base model Sonnet 4.6 sets temperature=0.7, but resolving the override to
    # Sonnet 5.6 (supports_sampling=False) must strip temperature before dispatch.
    api_wire.model_responses.append(_page("claude-sonnet-5-6"))
    provider = api_wire.provider(
        "claude-sonnet-4-6",
        default_temperature=0.7,
        extra_request_params=override,
    )

    await provider.complete(_request())
    assert len(api_wire.message_requests) == 1
    sent = api_wire.message_requests[0]
    assert sent["model"] == "claude-sonnet-5-6"
    assert "temperature" not in sent
    assert "top_p" not in sent
    assert "top_k" not in sent


@pytest.mark.asyncio
async def test_cancelled_first_discovery_allows_subsequent_retry(
    api_wire: _MockAnthropicWire,
) -> None:
    started = asyncio.Event()
    calls = 0

    async def _cancellable_models(request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            started.set()
            await asyncio.sleep(10)
        return httpx2.Response(200, json=_page("claude-sonnet-5-7"))

    api_wire._model_hook = _cancellable_models
    provider = api_wire.provider("claude-sonnet-*")

    first = asyncio.create_task(provider.complete(_request("first")))
    await started.wait()
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first

    assert provider._family_latest_attempted is False
    assert provider._active_models_discovered is False

    await provider.complete(_request("second"))
    assert calls == 2
    assert [req["model"] for req in api_wire.message_requests] == ["claude-sonnet-5-7"]


@pytest.mark.asyncio
async def test_real_list_models_populates_pattern_resolution_without_extra_fetch(wire) -> None:
    wire.responses.append(
        _page(
            "claude-sonnet-5-6",
            "claude-sonnet-5-7",
            "claude-sonnet-5-7-20270301",
            "claude-opus-6-0",
        )
    )
    provider = wire.provider(default_model="claude-sonnet-*")
    await provider.list_models()
    assert len(wire.requests) == 1

    # Pattern resolution reuses discovered active models without another network call.
    resolved_sonnet = await provider._resolve_model_pattern_async(provider.default_model)
    resolved_opus = await provider._resolve_model_pattern_async("claude-opus-*")
    assert resolved_sonnet == "claude-sonnet-5-7"
    assert resolved_opus == "claude-opus-6-0"
    assert len(wire.requests) == 1

    info = provider.get_info()
    assert info.defaults["model"] == "claude-sonnet-5-7"
    tracks = {t["id"]: t for t in provider.get_model_list_info()["family_tracks"]}
    assert tracks["claude-sonnet-*"] == {
        "id": "claude-sonnet-*",
        "family": "sonnet",
        "display_name": "Latest Claude Sonnet",
        "resolved_model": "claude-sonnet-5-7",
        "source": "live",
    }
    assert tracks["claude-opus-*"] == {
        "id": "claude-opus-*",
        "family": "opus",
        "display_name": "Latest Claude Opus",
        "resolved_model": "claude-opus-6-0",
        "source": "live",
    }
    # Absent live families must never fabricate static availability.
    assert tracks["claude-haiku-*"] == {
        "id": "claude-haiku-*",
        "family": "haiku",
        "display_name": "Latest Claude Haiku",
        "resolved_model": None,
        "source": "live",
    }
    assert tracks["claude-fable-*"] == {
        "id": "claude-fable-*",
        "family": "fable",
        "display_name": "Latest Claude Fable",
        "resolved_model": None,
        "source": "live",
    }


# ---------------------------------------------------------------------------
# Fail-closed unresolved patterns & extra_request_params / extra_body overrides
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_unresolved_default_pattern_fails_closed_without_calling_messages_api(
    api_wire: _MockAnthropicWire,
) -> None:
    api_wire.model_responses.append(_page("claude-sonnet-5-6"))
    provider = api_wire.provider("claude-sonnet-8-*")

    with pytest.raises(KernelInvalidRequestError, match="claude-sonnet-8-\\*") as exc_info:
        await provider.complete(_request())

    assert exc_info.value.status_code == 400
    assert exc_info.value.retryable is False
    assert api_wire.message_requests == []
    assert len(api_wire.model_requests) == 1


@pytest.mark.asyncio
async def test_unresolved_per_call_pattern_fails_closed(
    api_wire: _MockAnthropicWire,
) -> None:
    api_wire.model_responses.append(_page("claude-sonnet-5-6"))
    provider = api_wire.provider("claude-sonnet-5-6")

    with pytest.raises(KernelInvalidRequestError, match="claude-nonexistent-\\*") as exc_info:
        await provider.complete(_request(), model="claude-nonexistent-*")

    assert exc_info.value.status_code == 400
    assert exc_info.value.retryable is False
    assert api_wire.message_requests == []


@pytest.mark.asyncio
async def test_extra_body_model_pattern_resolves_before_haiku_validation_and_binding(
    api_wire: _MockAnthropicWire,
) -> None:
    api_wire.model_responses.append(_page("claude-sonnet-5-6", "claude-haiku-5-5"))
    provider = api_wire.provider(
        "claude-sonnet-5-6",
        extra_request_params={"extra_body": {"model": "claude-haiku-*"}},
    )

    # Haiku 5.5 budget guard must run through the resolved extra_body pattern.
    with pytest.raises(KernelInvalidRequestError, match="thinking_budget_tokens"):
        await provider.complete(_request(), thinking_budget_tokens=4096)
    assert api_wire.message_requests == []

    # Valid call sends concrete claude-haiku-5-5 (never wildcard) with binding beta.
    await provider.complete(_request())
    assert len(api_wire.message_requests) == 1
    assert api_wire.message_requests[0]["model"] == "claude-haiku-5-5"
    assert api_wire.message_requests[0]["thinking"]["block_binding"] == {
        "prefix_mismatch_behavior": "drop_block"
    }
    assert (
        "thinking-binding-controls-2026-08-01"
        in api_wire.message_headers[0].get("anthropic-beta", "")
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra_params",
    [
        {"model": "claude-nonexistent-*"},
        {"extra_body": {"model": "claude-nonexistent-*"}},
    ],
)
async def test_unresolved_extra_model_override_pattern_fails_closed(
    api_wire: _MockAnthropicWire,
    extra_params: dict[str, Any],
) -> None:
    api_wire.model_responses.append(_page("claude-sonnet-5-6"))
    provider = api_wire.provider("claude-sonnet-5-6", extra_request_params=extra_params)

    with pytest.raises(KernelInvalidRequestError, match="claude-nonexistent-\\*") as exc_info:
        await provider.complete(_request())

    assert exc_info.value.status_code == 400
    assert exc_info.value.retryable is False
    assert api_wire.message_requests == []


@pytest.mark.asyncio
async def test_extra_model_pattern_triggers_sonnet_computer_guard(
    api_wire: _MockAnthropicWire,
) -> None:
    api_wire.model_responses.append(_page("claude-sonnet-5-6"))
    provider = api_wire.provider(
        "claude-opus-5-6",
        extra_request_params={"model": "claude-sonnet-*", "tools": [{"type": "computer_20251124", "name": "computer"}]},
    )

    with pytest.raises(KernelInvalidRequestError, match="sensitive overrides"):
        await provider.complete(_request())
    assert api_wire.message_requests == []


# ---------------------------------------------------------------------------
# Context-overflow recovery fingerprinting with glob patterns
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "default_model,call_kwargs,recovery_options",
    [
        ("claude-sonnet-*", {}, None),
        ("claude-sonnet-5-6", {"model": "claude-opus-*"}, {"model": "claude-opus-*"}),
        ("claude-haiku-*", {}, None),
    ],
)
async def test_context_overflow_recovery_succeeds_for_pattern_default_and_override(
    api_wire: _MockAnthropicWire,
    default_model: str,
    call_kwargs: dict[str, Any],
    recovery_options: dict[str, Any] | None,
) -> None:
    api_wire.model_responses.append(
        _page("claude-sonnet-5-6", "claude-opus-5-6", "claude-haiku-5-5")
    )
    api_wire.message_responses.append(
        httpx2.Response(
            400,
            json={
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": "prompt is too long: 208310 tokens > 200000 maximum",
                },
                "request_id": "req-overflow-pattern",
            },
        )
    )
    provider = api_wire.provider(default_model)
    request = _request()

    with pytest.raises(KernelContextLengthError) as raised:
        await provider.complete(request, **call_kwargs)

    decision = provider.recover_context_overflow(
        request,
        raised.value,
        context_estimate=100_000,
        request_options=recovery_options,
    )
    assert decision == {
        "estimated_input_tokens": 208310,
        "input_limit_tokens": 200000,
        "context_token_budget": 94043,
        "max_output_tokens": 128000,
    }


# ---------------------------------------------------------------------------
# Single stable resolved identity from mount()
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mount_pins_pattern_default_before_first_complete(
    api_wire: _MockAnthropicWire,
) -> None:
    api_wire.model_responses.append(_page("claude-sonnet-5-6", "claude-sonnet-5-7"))
    coordinator = _MountCoordinator()

    cleanup = await mount(
        coordinator,
        config={
            "api_key": "test-key",
            "default_model": "claude-sonnet-*",
            "enable_prompt_caching": False,
            "use_streaming": False,
        },
    )
    assert cleanup is not None
    try:
        provider = coordinator.mounted["providers"]["anthropic"]

        # Before any complete() call, every synchronous surface agrees on 5-7.
        assert provider.default_model == "claude-sonnet-5-7"
        assert provider._configured_default_model == "claude-sonnet-*"
        assert provider.get_info().defaults["model"] == "claude-sonnet-5-7"
        assert provider.default_model == provider.get_info().defaults["model"]

        scope = _compaction.scope_for(provider.client)
        assert scope is not None
        saved_5_7 = _compaction.saved_message(
            "claude-sonnet-5-7",
            scope,
            {"type": "compaction", "content": "summary", "signature": "sig-5-7"},
        )
        assert provider.validate_compacted_context(saved_5_7) is True
        assert (
            provider.validate_compacted_context(saved_5_7, model="claude-sonnet-*")
            is True
        )
        rebound = provider.rebind_compacted_context(
            saved_5_7, source_model="claude-sonnet-*", model="claude-sonnet-*"
        )
        assert rebound is not None

        # First complete() reuses the mount-time pin with zero extra /v1/models calls.
        assert len(api_wire.model_requests) == 1
        await provider.complete(_request())
        assert len(api_wire.model_requests) == 1
        assert [req["model"] for req in api_wire.message_requests] == [
            "claude-sonnet-5-7"
        ]
    finally:
        await cleanup()


@pytest.mark.asyncio
async def test_mount_with_concrete_model_makes_no_network_calls(
    api_wire: _MockAnthropicWire,
) -> None:
    coordinator = _MountCoordinator()
    cleanup = await mount(
        coordinator,
        config={"api_key": "test-key", "default_model": "claude-sonnet-5-6"},
    )
    assert cleanup is not None
    try:
        provider = coordinator.mounted["providers"]["anthropic"]
        assert provider.default_model == "claude-sonnet-5-6"
        assert provider._client is None
        assert api_wire.model_requests == []
    finally:
        await cleanup()


# ---------------------------------------------------------------------------
# Pinned concrete model IDs remain completely untouched
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pinned_model",
    ["claude-sonnet-5-5", "claude-opus-5-6", "my-proxy-model"],
)
async def test_pinned_concrete_model_ids_never_rewritten_or_discovered(
    api_wire: _MockAnthropicWire,
    pinned_model: str,
) -> None:
    api_wire.model_responses.append(_page("claude-sonnet-9-9"))
    provider = api_wire.provider(pinned_model)

    assert provider.get_info().defaults["model"] == pinned_model
    await provider.complete(_request())

    assert [req["model"] for req in api_wire.message_requests] == [pinned_model]
    assert api_wire.model_requests == []


# ---------------------------------------------------------------------------
# Guardrails still run on the resolved concrete model
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_haiku_pattern_still_enforces_haiku55_validation(
    api_wire: _MockAnthropicWire,
) -> None:
    api_wire.model_responses.append(_page("claude-haiku-5-5"))
    provider = api_wire.provider("claude-haiku-*")

    with pytest.raises(KernelInvalidRequestError, match="thinking_budget_tokens"):
        await provider.complete(_request(), thinking_budget_tokens=4096)
    assert api_wire.message_requests == []


# ---------------------------------------------------------------------------
# get_model_list_info() family_tracks & request_reasoning_efforts
# ---------------------------------------------------------------------------


def test_get_model_list_info_exposes_family_tracks_and_pattern_efforts() -> None:
    provider = AnthropicProvider(config={"default_model": "claude-sonnet-*"})
    info = provider.get_model_list_info()
    assert provider._client is None

    tracks = info["family_tracks"]
    assert tracks == [
        {
            "id": "claude-sonnet-*",
            "family": "sonnet",
            "display_name": "Latest Claude Sonnet",
            "resolved_model": "claude-sonnet-5-6",
            "source": "static",
        },
        {
            "id": "claude-opus-*",
            "family": "opus",
            "display_name": "Latest Claude Opus",
            "resolved_model": "claude-opus-5-6",
            "source": "static",
        },
        {
            "id": "claude-haiku-*",
            "family": "haiku",
            "display_name": "Latest Claude Haiku",
            "resolved_model": "claude-haiku-5-5",
            "source": "static",
        },
        {
            "id": "claude-fable-*",
            "family": "fable",
            "display_name": "Latest Claude Fable",
            "resolved_model": "claude-fable-5-2",
            "source": "static",
        },
    ]

    efforts = info["request_reasoning_efforts"]
    assert efforts["claude-sonnet-*"] == ["low", "medium", "high", "xhigh", "max"]
    assert efforts["claude-opus-*"] == ["low", "medium", "high", "xhigh", "max"]
    assert efforts["claude-haiku-*"] == ["low", "medium", "high", "xhigh", "max"]
    assert efforts["claude-fable-*"] == efforts["claude-fable-5-2"]
    assert efforts["claude-fable-*"] == ["low", "medium", "high", "xhigh", "max"]

    # Fresh copy isolation: mutating returned metadata must not affect provider state.
    snapshot = deepcopy(info)
    info["family_tracks"][0]["resolved_model"] = "tampered"
    info["family_tracks"].append({"id": "bogus"})
    assert provider.get_model_list_info() == snapshot


@pytest.mark.asyncio
async def test_get_info_config_fields_unchanged_with_glob_default_model(
    api_wire: _MockAnthropicWire,
) -> None:
    provider = AnthropicProvider(config={"default_model": "claude-sonnet-*"})
    info = provider.get_info()
    field_ids = [f.id for f in info.config_fields]
    assert field_ids == [
        "api_key",
        "base_url",
        "enable_1m_context",
        "reasoning_effort",
        "cache_stable_region_ttl_1h",
    ]
    assert info.defaults["model"] == "claude-sonnet-5-6"
    assert provider.supports_native_compaction() is False  # no api_key

    authed = api_wire.provider("claude-sonnet-*")
    assert authed.supports_native_compaction() is True


@pytest.mark.asyncio
async def test_pattern_with_overload_fallback_falls_back_to_live_next_family(
    api_wire: _MockAnthropicWire,
) -> None:
    api_wire.model_responses.append(
        _page("claude-opus-5-7", "claude-sonnet-5-7", "claude-haiku-5-5")
    )
    api_wire.message_responses.extend(
        [
            httpx2.Response(
                529,
                json={
                    "type": "error",
                    "error": {"type": "overloaded_error", "message": "Overloaded"},
                },
                headers={"retry-after": "0"},
            ),
            httpx2.Response(200, json=_message_payload("claude-sonnet-5-7")),
        ]
    )
    provider = api_wire.provider(
        "claude-opus-*",
        fallback_on_overload=True,
        fallback_retry_count=0,
    )

    await provider.complete(_request())
    assert [req["model"] for req in api_wire.message_requests] == [
        "claude-opus-5-7",
        "claude-sonnet-5-7",
    ]


@pytest.mark.asyncio
async def test_request_budget_returns_unavailable_for_unresolved_pattern(
    api_wire: _MockAnthropicWire,
) -> None:
    api_wire.model_responses.append(_page("claude-sonnet-5-6"))
    provider = api_wire.provider("claude-sonnet-8-*")

    result = await provider.request_budget(_request(), context_estimate=100)
    assert result is None or result.get("available") is False
    assert api_wire.message_requests == []


@pytest.mark.asyncio
async def test_fable_family_track_live_active_and_absent(
    api_wire: _MockAnthropicWire,
) -> None:
    # Account with active Fable advertises live resolved_model and matching efforts.
    api_wire.model_responses.append(
        _page("claude-sonnet-5-6", "claude-fable-5-1", "claude-fable-5-2")
    )
    provider_with_fable = api_wire.provider("claude-fable-*")
    await provider_with_fable.list_models()

    info_with_fable = provider_with_fable.get_model_list_info()
    tracks_with_fable = {t["id"]: t for t in info_with_fable["family_tracks"]}
    assert tracks_with_fable["claude-fable-*"] == {
        "id": "claude-fable-*",
        "family": "fable",
        "display_name": "Latest Claude Fable",
        "resolved_model": "claude-fable-5-2",
        "source": "live",
    }
    efforts_with_fable = info_with_fable["request_reasoning_efforts"]
    assert (
        efforts_with_fable["claude-fable-*"]
        == efforts_with_fable["claude-fable-5-2"]
    )
    assert efforts_with_fable["claude-fable-*"] == [
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
    ]

    # Without active Fable, resolved_model is None and pattern efforts are omitted.
    api_wire.model_responses.append(_page("claude-sonnet-5-6", "claude-opus-5-6"))
    provider_without_fable = api_wire.provider("claude-sonnet-*")
    await provider_without_fable.list_models()

    info_without_fable = provider_without_fable.get_model_list_info()
    tracks_without_fable = {t["id"]: t for t in info_without_fable["family_tracks"]}
    assert tracks_without_fable["claude-fable-*"] == {
        "id": "claude-fable-*",
        "family": "fable",
        "display_name": "Latest Claude Fable",
        "resolved_model": None,
        "source": "live",
    }
    assert "claude-fable-*" not in info_without_fable["request_reasoning_efforts"]


@pytest.mark.asyncio
async def test_mount_pins_fable_pattern_and_completes_concrete_model(
    api_wire: _MockAnthropicWire,
) -> None:
    api_wire.model_responses.append(
        _page("claude-sonnet-5-6", "claude-fable-5-1", "claude-fable-5-2")
    )
    coordinator = _MountCoordinator()

    cleanup = await mount(
        coordinator,
        config={
            "api_key": "test-key",
            "default_model": "claude-fable-*",
            "enable_prompt_caching": False,
            "use_streaming": False,
        },
    )
    assert cleanup is not None
    try:
        provider = coordinator.mounted["providers"]["anthropic"]

        assert provider.default_model == "claude-fable-5-2"
        assert provider._configured_default_model == "claude-fable-*"
        assert provider.get_info().defaults["model"] == "claude-fable-5-2"
        assert len(api_wire.model_requests) == 1

        # First complete() reuses the mount-time pin with zero extra /v1/models calls.
        await provider.complete(_request())
        assert len(api_wire.model_requests) == 1
        assert [req["model"] for req in api_wire.message_requests] == [
            "claude-fable-5-2"
        ]
    finally:
        await cleanup()


@pytest.mark.asyncio
async def test_fable_pattern_complete_fails_closed_when_live_inventory_lacks_fable(
    api_wire: _MockAnthropicWire,
) -> None:
    api_wire.model_responses.append(_page("claude-sonnet-5-6", "claude-opus-5-6"))
    provider = api_wire.provider("claude-fable-*")

    with pytest.raises(KernelInvalidRequestError, match="claude-fable-\\*") as exc_info:
        await provider.complete(_request())

    assert exc_info.value.status_code == 400
    assert exc_info.value.retryable is False
    assert api_wire.message_requests == []
    tracks = {t["id"]: t for t in provider.get_model_list_info()["family_tracks"]}
    assert tracks["claude-fable-*"] == {
        "id": "claude-fable-*",
        "family": "fable",
        "display_name": "Latest Claude Fable",
        "resolved_model": None,
        "source": "live",
    }
