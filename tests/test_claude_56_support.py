"""Regression and forward-compatibility tests for Claude Opus 5.6 and Sonnet 5.6."""

from __future__ import annotations

import asyncio
from decimal import Decimal
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from amplifier_core.llm_errors import InvalidRequestError as KernelInvalidRequestError
from amplifier_core.message_models import ChatRequest, Message, ToolSpec

from amplifier_module_provider_anthropic import AnthropicProvider, _RuntimeModelInfo
from amplifier_module_provider_anthropic._compaction import (
    min_compaction_max_tokens,
    supports_model as supports_compaction_model,
)
from amplifier_module_provider_anthropic._cost import compute_cost_result, get_rates
from amplifier_module_provider_anthropic._thinking import BINDING_BETA
from tests._helpers import FakeCoordinator


def _provider(model: str = "claude-sonnet-5-6", **config) -> AnthropicProvider:
    return AnthropicProvider(
        api_key="test-key",
        config={"default_model": model, "enable_prompt_caching": False, **config},
        coordinator=FakeCoordinator(),
    )


def _request(text: str = "hello", **kwargs) -> ChatRequest:
    return ChatRequest(messages=[Message(role="user", content=text)], **kwargs)


@pytest.mark.parametrize("model", ["claude-opus-5-6", "claude-sonnet-5-6", "claude-opus-5-7", "claude-sonnet-6"])
def test_56_and_future_models_capabilities_and_defaults(model: str) -> None:
    caps = AnthropicProvider._get_capabilities(model)
    assert caps.max_output_tokens == 128000
    assert caps.supports_1m is True
    assert caps.supports_thinking is True
    assert caps.supports_adaptive_thinking is True
    assert caps.supports_manual_thinking is False
    assert caps.requires_adaptive_thinking is True
    assert caps.supports_forced_tool_choice is False
    assert caps.supports_sampling is False
    assert caps.supports_inline_system is True
    assert caps.thinking_display_required is True
    assert caps.supported_efforts == ("low", "medium", "high", "xhigh", "max")
    assert caps.min_cacheable_tokens == 512
    assert caps.computer_use_tool_type == "computer_toolset_20260801"
    if model == "claude-opus-5-6":
        assert caps.supports_speed is False


@pytest.mark.parametrize("model", ["claude-opus-5-6", "claude-sonnet-5-6"])
def test_56_pricing_rates_and_us_geo(model: str) -> None:
    rates = get_rates(model)
    assert rates is not None
    expected_in = Decimal("4.00") if "opus" in model else Decimal("2.00")
    expected_out = Decimal("20.00") if "opus" in model else Decimal("10.00")
    expected_read = Decimal("0.20") if "opus" in model else Decimal("0.10")
    expected_write = Decimal("5.00") if "opus" in model else Decimal("2.50")
    assert rates["input_per_m"] == expected_in
    assert rates["output_per_m"] == expected_out
    assert rates["cache_read_per_m"] == expected_read
    assert rates["cache_write_per_m"] == expected_write

    base = compute_cost_result(
        model, input_tokens=1_000_000, output_tokens=1_000_000, inference_geo="global"
    )
    us = compute_cost_result(
        model, input_tokens=1_000_000, output_tokens=1_000_000, inference_geo="us"
    )
    assert base.cost_usd == expected_in + expected_out
    assert us.cost_usd == (expected_in + expected_out) * Decimal("1.1")


@pytest.mark.parametrize("model", ["claude-opus-5-6", "claude-sonnet-5-6"])
def test_56_default_thinking_is_adaptive_summarized_with_binding(model: str) -> None:
    p = _provider(model)
    assembly = p._assemble_request_params(
        _request(),
        request_options={"model": model},
        request_caps=p._get_capabilities(model),
    )
    assert assembly is not None
    params = assembly.params
    assert params["thinking"] == {
        "type": "adaptive",
        "display": "summarized",
        "block_binding": {"prefix_mismatch_behavior": "drop_block"},
    }
    assert BINDING_BETA in params["extra_headers"]["anthropic-beta"].split(",")
    assert "temperature" not in params


@pytest.mark.parametrize("model", ["claude-opus-5-6", "claude-sonnet-5-6"])
def test_56_thinking_display_titles_attaches_beta_and_respects_suppression(model: str) -> None:
    p = _provider(model, thinking_display="titles")
    assembly = p._assemble_request_params(
        _request(),
        request_options={"model": model},
        request_caps=p._get_capabilities(model),
    )
    assert assembly is not None
    assert assembly.params["thinking"]["display"] == "titles"
    betas = assembly.params["extra_headers"]["anthropic-beta"].split(",")
    assert "thinking-display-titles-2026-12-01" in betas
    assert BINDING_BETA in betas

    # Explicitly suppressing anthropic-beta to empty must fall back to summarized.
    p_suppressed = _provider(
        model,
        thinking_display="titles",
        extra_request_params={"extra_headers": {"anthropic-beta": ""}},
    )
    suppressed_assembly = p_suppressed._assemble_request_params(
        _request(),
        request_options={"model": model},
        request_caps=p_suppressed._get_capabilities(model),
    )
    assert suppressed_assembly is not None
    assert suppressed_assembly.params["thinking"]["display"] == "summarized"


@pytest.mark.parametrize("model", ["claude-opus-5-6", "claude-sonnet-5-6"])
@pytest.mark.parametrize("choice", ["required", {"type": "any"}, {"type": "tool", "name": "lookup"}])
def test_56_rejects_forced_tool_choice_including_extra_body(model: str, choice) -> None:
    tool = ToolSpec(name="lookup", description="Look up", parameters={"type": "object", "properties": {}})
    p = _provider(model)
    with pytest.raises(KernelInvalidRequestError):
        p._assemble_request_params(
            _request(tools=[tool], tool_choice=choice),
            request_options={"model": model},
            request_caps=p._get_capabilities(model),
        )

    p_override = _provider(
        "claude-sonnet-5",
        extra_request_params={"model": model, "tool_choice": {"type": "any"}},
    )
    with pytest.raises(KernelInvalidRequestError):
        p_override._assemble_request_params(
            _request(tools=[tool]),
            request_options={"model": "claude-sonnet-5"},
            request_caps=p_override._get_capabilities("claude-sonnet-5"),
        )


def test_runtime_models_api_capabilities_infer_future_model_constraints() -> None:
    raw_model = SimpleNamespace(
        id="claude-nova-6",
        display_name="Claude Nova 6",
        max_input_tokens=1_000_000,
        max_tokens=128_000,
        capabilities={
            "thinking": {
                "supported": True,
                "types": {
                    "adaptive": {"supported": True},
                    "enabled": {"supported": False},
                    "disabled": {"supported": False},
                    "between_tools": {"supported": False},
                },
            },
            "effort": {
                "supported": True,
                "low": {"supported": True},
                "medium": {"supported": True},
                "high": {"supported": True},
                "xhigh": {"supported": True},
                "max": {"supported": True},
            },
            "compaction": {"supported": True},
        },
    )
    runtime = AnthropicProvider._extract_runtime_model_info(raw_model)
    assert runtime.supports_manual_thinking is False
    assert runtime.supports_thinking_disabled is False
    assert runtime.supports_thinking_between_tools is False
    assert runtime.supports_effort is True
    assert runtime.supported_efforts == ("low", "medium", "high", "xhigh", "max")
    assert runtime.supports_compaction is True

    base = AnthropicProvider._get_capabilities("claude-nova-6")
    overlaid = AnthropicProvider._apply_runtime_capability_overrides(base, runtime)
    assert overlaid.supports_1m is True
    assert overlaid.max_output_tokens == 128_000
    assert overlaid.supports_adaptive_thinking is True
    assert overlaid.supports_manual_thinking is False
    assert overlaid.requires_adaptive_thinking is True
    assert overlaid.supports_output_config is True
    assert overlaid.supported_efforts == ("low", "medium", "high", "xhigh", "max")


def test_get_info_defaults_and_1m_show_when_for_56_and_haiku55() -> None:
    p = _provider("claude-sonnet-5-6")
    info = p.get_info()
    assert info.defaults["model"] == "claude-sonnet-5-6"
    assert info.defaults["max_tokens"] == 128_000
    assert info.defaults["temperature"] is None

    field_1m = next(f for f in info.config_fields if f.id == "enable_1m_context")
    pattern = field_1m.show_when["default_model"]
    assert pattern.startswith("matches:")
    regex = re.compile(pattern[len("matches:"):], re.IGNORECASE)
    for model in ("claude-opus-5-6", "claude-sonnet-5-6", "claude-haiku-5-5", "claude-fable-5-2", "claude-sonnet-4-6"):
        assert regex.search(model), f"expected 1M toggle shown for {model}"
    for model in ("claude-haiku-4-5", "claude-haiku-3-5-20250929", "claude-sonnet-4-5"):
        assert not regex.search(model), f"expected 1M toggle hidden for {model}"


def test_56_native_compaction_support_and_min_max_tokens() -> None:
    p = _provider("claude-opus-5-6")
    assert p.supports_native_compaction(model="claude-opus-5-6") is True
    assert p.supports_native_compaction(model="claude-sonnet-5-6") is True
    assert p.supports_native_compaction(model="claude-opus-5-7") is True
    assert supports_compaction_model("claude-nova-6", runtime_supported=True) is True
    assert supports_compaction_model("claude-opus-5-6", runtime_supported=False) is False
    assert min_compaction_max_tokens("claude-opus-5-6") == 16_000
    assert min_compaction_max_tokens("claude-opus-5-6", effort="xhigh") == 64_000
    assert min_compaction_max_tokens("claude-sonnet-5-6", effort="max") == 64_000

    p._runtime_model_info_cache["claude-opus-5-6"] = _RuntimeModelInfo(max_input_tokens=1_000_000)
    assert p._budget_capabilities_for("claude-opus-5-6") is not None
    assert _provider("claude-sonnet-5-6")._budget_capabilities_for("claude-sonnet-5-6") is not None


def test_stop_details_metadata_and_non_retryable_refusal_categories() -> None:
    p = _provider("claude-opus-5-6")
    raw_response = SimpleNamespace(
        model="claude-opus-5-6",
        content=[],
        stop_reason="refusal",
        stop_details={"category": "reasoning_extraction", "explanation": "redacted"},
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
    )
    chat_response = p._convert_to_chat_response(raw_response)
    assert chat_response.finish_reason == "refusal"
    assert chat_response.metadata is not None
    assert chat_response.metadata["anthropic_stop_details"]["category"] == "reasoning_extraction"

    p._complete_chat_request = AsyncMock()
    result = asyncio.run(p._apply_refusal_fallback(chat_response, _request(), "claude-opus-5-6"))
    assert result is chat_response
    assert p._complete_chat_request.await_count == 0
