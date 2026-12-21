"""Tests for temporary overload downgrade behavior."""

import asyncio
import json
import time
from typing import cast
from unittest.mock import AsyncMock, MagicMock, patch

import anthropic
from anthropic._exceptions import OverloadedError as AnthropicOverloadedError
import pytest

import amplifier_module_provider_anthropic as anthropic_module
from amplifier_core import ModuleCoordinator
from amplifier_core.llm_errors import (
    InvalidRequestError as KernelInvalidRequestError,
    ProviderUnavailableError as KernelProviderUnavailableError,
)
from amplifier_core.message_models import ChatRequest, Message, ToolSpec
from amplifier_module_provider_anthropic import AnthropicProvider

from tests._helpers import DummyResponse, FakeCoordinator


@pytest.fixture(autouse=True)
def clear_fallback_windows():
    anthropic_module._clear_fallback_windows()
    yield
    anthropic_module._clear_fallback_windows()


def _make_provider(default_model: str, **config_overrides) -> AnthropicProvider:
    provider = AnthropicProvider(
        api_key="test-key",
        config={
            "use_streaming": False,
            "default_model": default_model,
            "max_retries": 3,
            "min_retry_delay": 0.01,
            "max_retry_delay": 60.0,
            "retry_jitter": False,
            **config_overrides,
        },
    )
    provider.coordinator = cast(ModuleCoordinator, FakeCoordinator())
    return provider


def _simple_request() -> ChatRequest:
    return ChatRequest(messages=[Message(role="user", content="Hello")])


def _request_with_max_output_tokens(max_output_tokens: int) -> ChatRequest:
    return ChatRequest(
        messages=[Message(role="user", content="Hello")],
        max_output_tokens=max_output_tokens,
    )


def _make_raw_success(model: str) -> MagicMock:
    raw_mock = MagicMock()
    raw_mock.parse = AsyncMock(return_value=DummyResponse(model=model))
    raw_mock.headers = {}
    return raw_mock


def _make_sdk_overloaded_error(
    retry_after: float | None = None,
) -> AnthropicOverloadedError:
    mock_response = MagicMock()
    mock_response.status_code = 529
    headers: dict[str, str] = {}
    if retry_after is not None:
        headers["retry-after"] = str(retry_after)
    mock_response.headers = headers
    return AnthropicOverloadedError("overloaded", response=mock_response, body=None)


def _make_sdk_server_error() -> anthropic.InternalServerError:
    mock_response = MagicMock()
    mock_response.status_code = 500
    mock_response.headers = {}
    return anthropic.InternalServerError(
        "server error", response=mock_response, body=None
    )


def _make_sdk_rate_limit_overloaded_error() -> anthropic.RateLimitError:
    mock_response = MagicMock()
    mock_response.status_code = 429
    mock_response.headers = {}
    body = {"error": {"type": "overloaded_error", "message": "Overloaded"}}
    return anthropic.RateLimitError("overloaded", response=mock_response, body=body)


def _runtime_model_info(
    *,
    max_input_tokens: int | None = None,
    max_tokens: int | None = None,
    supports_thinking: bool | None = None,
    supports_adaptive_thinking: bool | None = None,
) -> anthropic_module._RuntimeModelInfo:
    return anthropic_module._RuntimeModelInfo(
        max_input_tokens=max_input_tokens,
        max_tokens=max_tokens,
        supports_thinking=supports_thinking,
        supports_adaptive_thinking=supports_adaptive_thinking,
    )


class TestTemporaryFallbackOnOverload:
    @patch("asyncio.sleep", new_callable=AsyncMock)
    def test_529_opus_overload_falls_back_to_sonnet(self, mock_sleep):
        provider = _make_provider(
            "claude-opus-4-6",
            fallback_on_overload=True,
            fallback_retry_count=1,
            fallback_cooldown_seconds=300,
        )
        provider.client.messages.with_raw_response.create = AsyncMock(
            side_effect=[
                _make_sdk_overloaded_error(),
                _make_sdk_overloaded_error(),
                _make_raw_success("claude-sonnet-5"),
            ]
        )

        result = asyncio.run(provider.complete(_simple_request()))

        assert result is not None
        models = [
            call.kwargs["model"]
            for call in provider.client.messages.with_raw_response.create.await_args_list
        ]
        # Fallback ladder target for opus is now resolved from
        # _STATIC_FALLBACK_MODELS ("claude-sonnet-5", the newest GA sonnet as
        # of 2026-08-29), not a hardcoded config default -- see B-01/B-04.
        assert models == [
            "claude-opus-4-6",
            "claude-opus-4-6",
            "claude-sonnet-5-6",
        ]

        fake_coord = cast(FakeCoordinator, provider.coordinator)
        open_events = [
            e for e in fake_coord.hooks.events if e[0] == "provider:fallback_open"
        ]
        assert len(open_events) == 1
        assert open_events[0][1]["requested_model"] == "claude-opus-4-6"
        assert open_events[0][1]["fallback_model"] == "claude-sonnet-5-6"

    @patch("asyncio.sleep", new_callable=AsyncMock)
    def test_fallback_clamps_max_tokens_to_lower_model_ceiling(self, mock_sleep):
        provider = _make_provider(
            "claude-opus-4-6",
            fallback_on_overload=True,
            fallback_retry_count=1,
            fallback_cooldown_seconds=300,
        )
        provider._get_runtime_model_info = AsyncMock(
            side_effect=[
                _runtime_model_info(max_input_tokens=1_000_000, max_tokens=128_000),
                _runtime_model_info(max_input_tokens=1_000_000, max_tokens=64_000),
            ]
        )
        provider.client.messages.with_raw_response.create = AsyncMock(
            side_effect=[
                _make_sdk_overloaded_error(),
                _make_sdk_overloaded_error(),
                _make_raw_success("claude-sonnet-4-6"),
            ]
        )

        result = asyncio.run(
            provider.complete(_request_with_max_output_tokens(120_000))
        )

        assert result is not None
        max_tokens = [
            call.kwargs["max_tokens"]
            for call in provider.client.messages.with_raw_response.create.await_args_list
        ]
        assert max_tokens == [120_000, 120_000, 64_000]

    @patch("asyncio.sleep", new_callable=AsyncMock)
    def test_fallback_clamps_thinking_budget_for_lower_model(self, mock_sleep):
        provider = _make_provider(
            "claude-sonnet-4-6",
            fallback_on_overload=True,
            fallback_retry_count=1,
            fallback_cooldown_seconds=300,
        )
        provider._get_runtime_model_info = AsyncMock(
            side_effect=[
                _runtime_model_info(
                    max_input_tokens=1_000_000,
                    max_tokens=64_000,
                    supports_thinking=True,
                    supports_adaptive_thinking=True,
                ),
                _runtime_model_info(
                    max_input_tokens=1_000_000,
                    max_tokens=64_000,
                    supports_thinking=True,
                    supports_adaptive_thinking=True,
                ),
            ]
        )
        provider.client.messages.with_raw_response.create = AsyncMock(
            side_effect=[
                _make_sdk_overloaded_error(),
                _make_sdk_overloaded_error(),
                _make_raw_success("claude-haiku-5-5"),
            ]
        )

        result = asyncio.run(
            provider.complete(
                _simple_request(),
                extended_thinking=True,
                thinking_budget_tokens=120_000,
            )
        )

        assert result is not None
        fallback_call = (
            provider.client.messages.with_raw_response.create.await_args_list[-1]
        )
        assert fallback_call.kwargs["model"] == "claude-haiku-5-5"
        assert fallback_call.kwargs["max_tokens"] == 64_000
        assert fallback_call.kwargs["thinking"]["type"] == "adaptive"
        assert "budget_tokens" not in fallback_call.kwargs["thinking"]

    @patch("asyncio.sleep", new_callable=AsyncMock)
    def test_fallback_clamps_manual_thinking_budget_for_legacy_haiku(self, mock_sleep):
        provider = _make_provider(
            "claude-sonnet-4-6",
            fallback_on_overload=True,
            fallback_retry_count=1,
            fallback_cooldown_seconds=300,
            fallback_models={"haiku": "claude-haiku-4-5"},
        )
        provider._get_runtime_model_info = AsyncMock(
            side_effect=[
                _runtime_model_info(
                    max_input_tokens=1_000_000,
                    max_tokens=64_000,
                    supports_thinking=True,
                    supports_adaptive_thinking=True,
                ),
                _runtime_model_info(
                    max_input_tokens=200_000,
                    max_tokens=64_000,
                    supports_thinking=True,
                    supports_adaptive_thinking=False,
                ),
            ]
        )
        provider.client.messages.with_raw_response.create = AsyncMock(
            side_effect=[
                _make_sdk_overloaded_error(),
                _make_sdk_overloaded_error(),
                _make_raw_success("claude-haiku-4-5"),
            ]
        )

        result = asyncio.run(
            provider.complete(
                _simple_request(),
                extended_thinking=True,
                thinking_budget_tokens=120_000,
            )
        )

        assert result is not None
        fallback_call = (
            provider.client.messages.with_raw_response.create.await_args_list[-1]
        )
        assert fallback_call.kwargs["model"] == "claude-haiku-4-5"
        assert fallback_call.kwargs["max_tokens"] == 64_000
        assert fallback_call.kwargs["thinking"]["type"] == "enabled"
        assert fallback_call.kwargs["thinking"]["budget_tokens"] == 63_999

    @patch("asyncio.sleep", new_callable=AsyncMock)
    def test_fallback_suppresses_mount_config_thinking_budget_on_adaptive_only_target(
        self, mock_sleep
    ):
        provider = _make_provider(
            "claude-sonnet-4-6",
            fallback_on_overload=True,
            fallback_retry_count=1,
            fallback_cooldown_seconds=300,
            extended_thinking=True,
            thinking_budget_tokens=4096,
        )
        provider._get_runtime_model_info = AsyncMock(return_value=None)
        provider.client.messages.with_raw_response.create = AsyncMock(
            side_effect=[
                _make_sdk_overloaded_error(),
                _make_sdk_overloaded_error(),
                _make_raw_success("claude-haiku-5-5"),
                _make_raw_success("claude-haiku-5-5"),
            ]
        )

        # First call hits 529 on Sonnet 4.6 and falls back to Haiku 5.5 cleanly.
        first = asyncio.run(provider.complete(_simple_request()))
        assert first is not None
        # Second call during the active cooldown window also succeeds without failing prevalidation.
        second = asyncio.run(provider.complete(_simple_request()))
        assert second is not None
        # Shared provider configuration must never be mutated.
        assert provider.config["thinking_budget_tokens"] == 4096

        fallback_call = (
            provider.client.messages.with_raw_response.create.await_args_list[-1]
        )
        assert fallback_call.kwargs["model"] == "claude-haiku-5-5"
        assert fallback_call.kwargs["thinking"]["type"] == "adaptive"
        assert "budget_tokens" not in fallback_call.kwargs["thinking"]

        # Direct Haiku 5.5 calls with mount-config thinking_budget_tokens must still fail closed.
        direct_haiku = _make_provider(
            "claude-haiku-5-5",
            extended_thinking=True,
            thinking_budget_tokens=4096,
        )
        with pytest.raises(KernelInvalidRequestError, match="thinking_budget_tokens"):
            asyncio.run(direct_haiku.complete(_simple_request()))

    @patch("asyncio.sleep", new_callable=AsyncMock)
    def test_fallback_skips_target_rejecting_forced_tool_choice(self, mock_sleep):
        tool = ToolSpec(
            name="lookup",
            description="Look up a record",
            parameters={"type": "object", "properties": {}},
        )
        forced_request = ChatRequest(
            messages=[Message(role="user", content="Look it up")],
            tools=[tool],
            tool_choice="required",
        )
        provider = _make_provider(
            "claude-opus-4-6",
            fallback_on_overload=True,
            fallback_retry_count=1,
            fallback_cooldown_seconds=300,
        )
        provider._get_runtime_model_info = AsyncMock(return_value=None)
        provider.client.messages.with_raw_response.create = AsyncMock(
            side_effect=[
                _make_sdk_overloaded_error(),
                _make_sdk_overloaded_error(),
                _make_raw_success("claude-haiku-5-5"),
            ]
        )

        result = asyncio.run(provider.complete(forced_request))
        assert result is not None
        called_models = [
            call.kwargs["model"]
            for call in provider.client.messages.with_raw_response.create.await_args_list
        ]
        # Sonnet 5.6 rejects forced tool_choice, so fallback skips it and uses Haiku 5.5.
        assert called_models == ["claude-opus-4-6", "claude-opus-4-6", "claude-haiku-5-5"]

    @patch("asyncio.sleep", new_callable=AsyncMock)
    def test_fallback_reraises_overload_without_opening_window_when_no_forced_tool_choice_target(
        self, mock_sleep
    ):
        tool = ToolSpec(
            name="lookup",
            description="Look up a record",
            parameters={"type": "object", "properties": {}},
        )
        forced_request = ChatRequest(
            messages=[Message(role="user", content="Look it up")],
            tools=[tool],
            tool_choice="required",
        )
        provider = _make_provider(
            "claude-opus-5",
            fallback_on_overload=True,
            fallback_retry_count=1,
            fallback_cooldown_seconds=300,
            max_retries=1,
            fallback_models={"sonnet": "claude-sonnet-5-6", "haiku": "claude-sonnet-5-6"},
        )
        provider._get_runtime_model_info = AsyncMock(return_value=None)
        provider.client.messages.with_raw_response.create = AsyncMock(
            side_effect=[
                _make_sdk_overloaded_error(),
                _make_sdk_overloaded_error(),
            ]
        )

        with pytest.raises(KernelProviderUnavailableError) as exc_info:
            asyncio.run(provider.complete(forced_request))
        assert exc_info.value.status_code == 529
        # No broken fallback window was opened for opus.
        assert anthropic_module._get_active_fallback_window("opus") is None

    def test_enable_1m_context_never_adds_a_beta_header(self):
        """1M context is GA, default, and standard-priced on every model
        that has it (platform.claude.com/en/docs/build-with-claude/context-windows,
        verified 2026-08-29) -- no beta header is ever required or sent,
        regardless of enable_1m_context's value. The context-1m-2025-08-07
        beta header and _should_add_context_1m_beta are removed entirely
        (C-01); this test is re-pointed from asserting a narrow "not a
        GLOBAL header" claim to the real invariant: no 1M header, ever."""
        for enabled in (True, False):
            provider = _make_provider("claude-sonnet-4-6", enable_1m_context=enabled)
            assert not hasattr(anthropic_module, "BETA_HEADER_1M_CONTEXT")
            assert "context-1m-2025-08-07" not in provider._beta_headers

    @patch("asyncio.sleep", new_callable=AsyncMock)
    def test_enable_1m_context_true_sends_no_beta_header_end_to_end(self, mock_sleep):
        provider = _make_provider("claude-sonnet-4-6", enable_1m_context=True)
        provider._get_runtime_model_info = AsyncMock(
            return_value=_runtime_model_info(
                max_input_tokens=1_000_000,
                max_tokens=64_000,
            )
        )
        provider.client.messages.with_raw_response.create = AsyncMock(
            return_value=_make_raw_success("claude-sonnet-4-6")
        )

        result = asyncio.run(provider.complete(_simple_request()))

        assert result is not None
        call_kwargs = (
            provider.client.messages.with_raw_response.create.await_args.kwargs
        )
        beta_header = call_kwargs.get("extra_headers", {}).get("anthropic-beta", "")
        assert "context-1m-2025-08-07" not in beta_header

    @patch("asyncio.sleep", new_callable=AsyncMock)
    def test_persisted_breaker_state_is_opt_in(self, mock_sleep, tmp_path):
        state_path = tmp_path / "anthropic-fallback-state.json"
        provider = _make_provider(
            "claude-opus-4-6",
            fallback_on_overload=True,
            persist_fallback_state=False,
            fallback_state_path=str(state_path),
            fallback_retry_count=1,
            fallback_cooldown_seconds=300,
        )
        provider.client.messages.with_raw_response.create = AsyncMock(
            side_effect=[
                _make_sdk_overloaded_error(),
                _make_sdk_overloaded_error(),
                _make_raw_success("claude-sonnet-4-6"),
            ]
        )

        result = asyncio.run(provider.complete(_simple_request()))

        assert result is not None
        assert not state_path.exists()

    @patch("asyncio.sleep", new_callable=AsyncMock)
    def test_persisted_breaker_state_is_used_by_fresh_provider(
        self, mock_sleep, tmp_path
    ):
        state_path = tmp_path / "anthropic-fallback-state.json"
        opening_provider = _make_provider(
            "claude-opus-4-6",
            fallback_on_overload=True,
            persist_fallback_state=True,
            fallback_state_path=str(state_path),
            fallback_retry_count=1,
            fallback_cooldown_seconds=300,
        )
        opening_provider.client.messages.with_raw_response.create = AsyncMock(
            side_effect=[
                _make_sdk_overloaded_error(),
                _make_sdk_overloaded_error(),
                _make_raw_success("claude-sonnet-5"),
            ]
        )

        first_result = asyncio.run(opening_provider.complete(_simple_request()))

        assert first_result is not None
        assert state_path.exists()

        persisted = json.loads(state_path.read_text())
        assert persisted["version"] == 1
        assert persisted["windows"]["opus"]["fallback_model"] == "claude-sonnet-5-6"

        anthropic_module._clear_fallback_windows()

        fresh_provider = _make_provider(
            "claude-opus-4-6",
            fallback_on_overload=True,
            persist_fallback_state=True,
            fallback_state_path=str(state_path),
        )
        fresh_provider.client.messages.with_raw_response.create = AsyncMock(
            return_value=_make_raw_success("claude-sonnet-5-6")
        )

        second_result = asyncio.run(fresh_provider.complete(_simple_request()))

        assert second_result is not None
        models = [
            call.kwargs["model"]
            for call in fresh_provider.client.messages.with_raw_response.create.await_args_list
        ]
        assert models == ["claude-sonnet-5-6"]

    def test_expired_persisted_breaker_state_is_ignored(self, tmp_path):
        state_path = tmp_path / "anthropic-fallback-state.json"
        state_path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "updated_at": time.time(),
                    "updated_by_pid": 1234,
                    "windows": {
                        "opus": {
                            "requested_model": "claude-opus-4-6",
                            "fallback_model": "claude-sonnet-4-6",
                            "opened_at": time.time() - 600,
                            "until": time.time() - 1,
                            "opened_by_pid": 1234,
                            "error_type": "ProviderUnavailableError",
                            "error_message": "overloaded",
                        }
                    },
                }
            )
        )

        provider = _make_provider(
            "claude-opus-4-6",
            fallback_on_overload=True,
            persist_fallback_state=True,
            fallback_state_path=str(state_path),
        )
        provider._read_shared_fallback_state()

        assert anthropic_module._get_active_fallback_window("opus") is None

    @patch("asyncio.sleep", new_callable=AsyncMock)
    def test_active_breaker_routes_future_requests_to_fallback_model(self, mock_sleep):
        anthropic_module._set_fallback_window(
            "opus",
            anthropic_module._FallbackWindow(
                requested_model="claude-opus-4-6",
                fallback_model="claude-sonnet-4-6",
                opened_at=time.time(),
                until=time.time() + 300,
                opened_by_pid=1234,
                error_type="ProviderUnavailableError",
                error_message="overloaded",
            ),
        )

        provider = _make_provider(
            "claude-opus-4-6",
            fallback_on_overload=True,
        )
        provider.client.messages.with_raw_response.create = AsyncMock(
            return_value=_make_raw_success("claude-sonnet-4-6")
        )

        result = asyncio.run(provider.complete(_simple_request()))

        assert result is not None
        models = [
            call.kwargs["model"]
            for call in provider.client.messages.with_raw_response.create.await_args_list
        ]
        assert models == ["claude-sonnet-4-6"]

        fake_coord = cast(FakeCoordinator, provider.coordinator)
        active_events = [
            e for e in fake_coord.hooks.events if e[0] == "provider:fallback_active"
        ]
        assert len(active_events) == 1
        assert active_events[0][1]["requested_model"] == "claude-opus-4-6"
        assert active_events[0][1]["effective_model"] == "claude-sonnet-4-6"

    @patch("asyncio.sleep", new_callable=AsyncMock)
    def test_non_overload_errors_keep_full_retry_budget_on_same_model(self, mock_sleep):
        provider = _make_provider(
            "claude-opus-4-6",
            fallback_on_overload=True,
            fallback_retry_count=1,
            max_retries=3,
        )
        provider.client.messages.with_raw_response.create = AsyncMock(
            side_effect=[
                _make_sdk_server_error(),
                _make_sdk_server_error(),
                _make_raw_success("claude-opus-4-6"),
            ]
        )

        result = asyncio.run(provider.complete(_simple_request()))

        assert result is not None
        models = [
            call.kwargs["model"]
            for call in provider.client.messages.with_raw_response.create.await_args_list
        ]
        assert models == [
            "claude-opus-4-6",
            "claude-opus-4-6",
            "claude-opus-4-6",
        ]

        fake_coord = cast(FakeCoordinator, provider.coordinator)
        open_events = [
            e for e in fake_coord.hooks.events if e[0] == "provider:fallback_open"
        ]
        assert open_events == []

    @patch("asyncio.sleep", new_callable=AsyncMock)
    def test_sonnet_overload_falls_back_to_haiku(self, mock_sleep):
        provider = _make_provider(
            "claude-sonnet-4-6",
            fallback_on_overload=True,
            fallback_retry_count=1,
            fallback_cooldown_seconds=300,
        )
        provider.client.messages.with_raw_response.create = AsyncMock(
            side_effect=[
                _make_sdk_overloaded_error(),
                _make_sdk_overloaded_error(),
                _make_raw_success("claude-haiku-4-5"),
            ]
        )

        result = asyncio.run(provider.complete(_simple_request()))

        assert result is not None
        models = [
            call.kwargs["model"]
            for call in provider.client.messages.with_raw_response.create.await_args_list
        ]
        assert models == [
            "claude-sonnet-4-6",
            "claude-sonnet-4-6",
            "claude-haiku-5-5",
        ]

    @patch("asyncio.sleep", new_callable=AsyncMock)
    def test_429_overloaded_body_does_not_trigger_fallback(self, mock_sleep):
        """Inverts the pre-overhaul behavior: a 429 (rate_limit_error) is
        per-account, per Anthropic's own error docs
        (platform.claude.com/docs/en/api/errors, verified 2026-08-29) --
        "Your organization has hit a rate limit, reached its usage tier's
        monthly spend cap, or reached a spend limit". A lower-tier model
        draws on the SAME org quota, so downgrading cannot help. The
        previous substring test for "overload"/"overloaded" in a 429 body
        is removed: a 429 now always falls through to the FULL retry
        budget on the SAME model (exponential backoff honoring
        retry-after), never a downgrade -- regardless of what the error
        body's text happens to contain.
        """
        provider = _make_provider(
            "claude-opus-4-6",
            fallback_on_overload=True,
            fallback_retry_count=1,
            fallback_cooldown_seconds=300,
        )
        provider.client.messages.with_raw_response.create = AsyncMock(
            side_effect=[
                _make_sdk_rate_limit_overloaded_error(),
                _make_sdk_rate_limit_overloaded_error(),
                _make_raw_success("claude-opus-4-6"),
            ]
        )

        result = asyncio.run(provider.complete(_simple_request()))

        assert result is not None
        models = [
            call.kwargs["model"]
            for call in provider.client.messages.with_raw_response.create.await_args_list
        ]
        # Every attempt stays on the SAME model -- never downgraded.
        assert models == [
            "claude-opus-4-6",
            "claude-opus-4-6",
            "claude-opus-4-6",
        ]
