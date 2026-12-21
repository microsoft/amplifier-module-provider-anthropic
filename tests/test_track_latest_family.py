"""Tests for family glob pattern resolution and track-latest-family metadata."""

from __future__ import annotations

import asyncio
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from amplifier_core import ModelInfo
from amplifier_core.llm_errors import InvalidRequestError as KernelInvalidRequestError
from amplifier_core.message_models import ChatRequest, Message

from amplifier_module_provider_anthropic import AnthropicProvider
from amplifier_module_provider_anthropic._model_listing import (
    is_model_pattern,
    resolve_model_pattern,
)
from tests._helpers import FakeCoordinator
from tests.test_model_discovery import _page, wire  # noqa: F401


def _provider(model: str = "claude-sonnet-*", **config) -> AnthropicProvider:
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


def _request(text: str = "hello", **kwargs) -> ChatRequest:
    return ChatRequest(messages=[Message(role="user", content=text)], **kwargs)


def _fake_message_response(model: str = "claude-sonnet-5-6") -> SimpleNamespace:
    return SimpleNamespace(
        id="msg_test",
        type="message",
        role="assistant",
        model=model,
        content=[SimpleNamespace(type="text", text="ok")],
        stop_reason="end_turn",
        stop_sequence=None,
        usage=SimpleNamespace(
            input_tokens=10,
            output_tokens=5,
            cache_creation_input_tokens=0,
            cache_read_input_tokens=0,
        ),
    )


def _attach_fake_messages_client(provider: AnthropicProvider) -> list[dict]:
    captured: list[dict] = []

    async def _fake_create(**kwargs):
        captured.append(dict(kwargs))
        parsed = _fake_message_response(model=kwargs["model"])
        return SimpleNamespace(
            headers={},
            parse=AsyncMock(return_value=parsed),
        )

    provider._client = SimpleNamespace(
        base_url="https://api.anthropic.com",
        default_headers={},
        messages=SimpleNamespace(
            with_raw_response=SimpleNamespace(create=_fake_create),
        ),
        models=SimpleNamespace(
            retrieve=AsyncMock(side_effect=RuntimeError("offline retrieve")),
        ),
    )
    return captured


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
async def test_offline_async_resolution_falls_back_cleanly_when_list_models_fails() -> None:
    provider = _provider("claude-sonnet-*")
    captured = _attach_fake_messages_client(provider)
    provider.list_models = AsyncMock(side_effect=RuntimeError("network unreachable"))

    await provider.complete(_request())
    await provider.complete(_request())

    assert [call["model"] for call in captured] == [
        "claude-sonnet-5-6",
        "claude-sonnet-5-6",
    ]
    # Attempted live discovery once, cached static resolution for session stability.
    assert provider.list_models.await_count == 1


# ---------------------------------------------------------------------------
# Live mocked list_models() resolution & session stability
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_list_models_resolves_future_models_for_default_and_override() -> None:
    provider = _provider("claude-sonnet-*")
    captured = _attach_fake_messages_client(provider)
    future_models = [
        ModelInfo(
            id="claude-sonnet-5-7-20270301",
            display_name="Claude Sonnet 5.7 (20270301)",
            context_window=200000,
            max_output_tokens=128000,
        ),
        ModelInfo(
            id="claude-sonnet-5-7",
            display_name="Claude Sonnet 5.7",
            context_window=200000,
            max_output_tokens=128000,
        ),
        ModelInfo(
            id="claude-opus-6-0",
            display_name="Claude Opus 6.0",
            context_window=200000,
            max_output_tokens=128000,
        ),
        ModelInfo(
            id="claude-sonnet-5-6",
            display_name="Claude Sonnet 5.6",
            context_window=200000,
            max_output_tokens=128000,
        ),
    ]
    provider.list_models = AsyncMock(return_value=future_models)

    await provider.complete(_request())
    await provider.complete(_request(), model="claude-opus-*")

    assert [call["model"] for call in captured] == [
        "claude-sonnet-5-7",
        "claude-opus-6-0",
    ]
    # Both patterns resolved from the single live discovery call.
    assert provider.list_models.await_count == 1
    assert provider.get_info().defaults["model"] == "claude-sonnet-5-7"


@pytest.mark.asyncio
async def test_session_stability_reuses_cached_model_without_refetching() -> None:
    provider = _provider("claude-sonnet-*")
    captured = _attach_fake_messages_client(provider)
    provider.list_models = AsyncMock(
        return_value=[
            ModelInfo(
                id="claude-sonnet-5-7",
                display_name="Claude Sonnet 5.7",
                context_window=200000,
                max_output_tokens=128000,
            )
        ]
    )

    await provider.complete(_request("turn 1"))

    # Simulate a brand-new model launching mid-session.
    provider.list_models.return_value = [
        ModelInfo(
            id="claude-sonnet-5-8",
            display_name="Claude Sonnet 5.8",
            context_window=200000,
            max_output_tokens=128000,
        )
    ]

    await provider.complete(_request("turn 2"))
    await provider.complete(_request("turn 3"))

    assert [call["model"] for call in captured] == [
        "claude-sonnet-5-7",
        "claude-sonnet-5-7",
        "claude-sonnet-5-7",
    ]
    assert provider.list_models.await_count == 1


@pytest.mark.asyncio
async def test_concurrent_first_calls_trigger_at_most_one_discovery() -> None:
    provider = _provider("claude-sonnet-*")
    captured = _attach_fake_messages_client(provider)
    calls = 0

    async def _slow_list_models(retry_config=None):
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.01)
        return [
            ModelInfo(
                id="claude-sonnet-5-7",
                display_name="Claude Sonnet 5.7",
                context_window=200000,
                max_output_tokens=128000,
            )
        ]

    provider.list_models = _slow_list_models  # type: ignore[method-assign]

    await asyncio.gather(
        provider.complete(_request("a")),
        provider.complete(_request("b")),
    )

    assert calls == 1
    assert [call["model"] for call in captured] == [
        "claude-sonnet-5-7",
        "claude-sonnet-5-7",
    ]


@pytest.mark.asyncio
async def test_real_list_models_populates_pattern_resolution_without_extra_fetch(wire) -> None:
    wire.responses.append(
        _page("claude-sonnet-5-6", "claude-sonnet-5-7", "claude-sonnet-5-7-20270301", "claude-opus-6-0")
    )
    provider = wire.provider(default_model="claude-sonnet-*")
    await provider.list_models()
    assert len(wire.requests) == 1

    # Pattern resolution reuses discovered active models without another network call.
    resolved_sonnet = await provider._resolve_default_model_if_pattern()
    resolved_opus = await provider._resolve_model_pattern_async("claude-opus-*")
    assert resolved_sonnet == "claude-sonnet-5-7"
    assert resolved_opus == "claude-opus-6-0"
    assert len(wire.requests) == 1

    info = provider.get_info()
    assert info.defaults["model"] == "claude-sonnet-5-7"
    tracks = {t["id"]: t for t in provider.get_model_list_info()["family_tracks"]}
    assert tracks["claude-sonnet-*"]["resolved_model"] == "claude-sonnet-5-7"
    assert tracks["claude-opus-*"]["resolved_model"] == "claude-opus-6-0"


# ---------------------------------------------------------------------------
# Pinned concrete model IDs remain completely untouched
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pinned_model",
    ["claude-sonnet-5-5", "claude-opus-5-6", "my-proxy-model"],
)
async def test_pinned_concrete_model_ids_never_rewritten_or_discovered(
    pinned_model: str,
) -> None:
    provider = _provider(pinned_model)
    captured = _attach_fake_messages_client(provider)
    provider.list_models = AsyncMock(
        return_value=[
            ModelInfo(
                id="claude-sonnet-9-9",
                display_name="Claude Sonnet 9.9",
                context_window=200000,
                max_output_tokens=128000,
            )
        ]
    )

    assert provider.get_info().defaults["model"] == pinned_model
    await provider.complete(_request())

    assert [call["model"] for call in captured] == [pinned_model]
    assert provider.list_models.await_count == 0


# ---------------------------------------------------------------------------
# Guardrails still run on the resolved concrete model
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_haiku_pattern_still_enforces_haiku55_validation() -> None:
    provider = _provider("claude-haiku-*")
    _attach_fake_messages_client(provider)
    provider.list_models = AsyncMock(
        return_value=[
            ModelInfo(
                id="claude-haiku-5-5",
                display_name="Claude Haiku 5.5",
                context_window=200000,
                max_output_tokens=128000,
            )
        ]
    )

    with pytest.raises(KernelInvalidRequestError, match="thinking_budget_tokens"):
        await provider.complete(_request(), thinking_budget_tokens=4096)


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
        },
        {
            "id": "claude-opus-*",
            "family": "opus",
            "display_name": "Latest Claude Opus",
            "resolved_model": "claude-opus-5-6",
        },
        {
            "id": "claude-haiku-*",
            "family": "haiku",
            "display_name": "Latest Claude Haiku",
            "resolved_model": "claude-haiku-5-5",
        },
    ]

    efforts = info["request_reasoning_efforts"]
    assert efforts["claude-sonnet-*"] == ["low", "medium", "high", "xhigh", "max"]
    assert efforts["claude-opus-*"] == ["low", "medium", "high", "xhigh", "max"]
    assert efforts["claude-haiku-*"] == ["low", "medium", "high", "xhigh", "max"]

    # Fresh copy isolation: mutating returned metadata must not affect provider state.
    snapshot = deepcopy(info)
    info["family_tracks"][0]["resolved_model"] = "tampered"
    info["family_tracks"].append({"id": "bogus"})
    assert provider.get_model_list_info() == snapshot


def test_get_info_config_fields_unchanged_with_glob_default_model() -> None:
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

    authed = _provider("claude-sonnet-*")
    assert authed.supports_native_compaction() is True
