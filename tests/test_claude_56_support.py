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
    BETA as COMPACTION_BETA,
    min_compaction_max_tokens,
    supports_model as supports_compaction_model,
)
from amplifier_module_provider_anthropic._cost import (
    compute_cost_result,
    get_rates,
    pricing_metadata,
)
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
        },
    )
    runtime = AnthropicProvider._extract_runtime_model_info(raw_model)
    assert runtime.supports_manual_thinking is False
    assert runtime.supports_thinking_disabled is False
    assert runtime.supports_thinking_between_tools is False
    assert runtime.supports_effort is True
    assert runtime.supported_efforts == ("low", "medium", "high", "xhigh", "max")

    base = AnthropicProvider._get_capabilities("claude-nova-6")
    overlaid = AnthropicProvider._apply_runtime_capability_overrides(base, runtime)
    assert overlaid.supports_1m is True
    assert overlaid.max_output_tokens == 128_000
    assert overlaid.supports_adaptive_thinking is True
    assert overlaid.supports_manual_thinking is False
    assert overlaid.requires_adaptive_thinking is True
    assert overlaid.supports_output_config is True
    assert overlaid.supported_efforts == ("low", "medium", "high", "xhigh", "max")

    # Explicit runtime declarations that adaptive is unsupported or disabled is
    # supported must clear requires_adaptive_thinking.
    permissive = _RuntimeModelInfo(
        supports_adaptive_thinking=False,
        supports_thinking_disabled=True,
        supports_effort=False,
    )
    cleared = AnthropicProvider._apply_runtime_capability_overrides(
        AnthropicProvider._get_capabilities("claude-sonnet-5-6"), permissive
    )
    assert cleared.requires_adaptive_thinking is False
    assert cleared.supports_output_config is False
    assert cleared.supported_efforts == ()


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
    for model in (
        "claude-opus-5-6",
        "claude-sonnet-5-6",
        "claude-haiku-5-5",
        "claude-haiku-5-10",
        "claude-haiku-6-0",
        "claude-fable-5-2",
        "claude-sonnet-4-6",
        "my-proxy-model",
    ):
        assert regex.search(model), f"expected 1M toggle shown for {model}"
    for model in (
        "claude-haiku-4-5",
        "claude-haiku-3-5-20250929",
        "claude-3-5-haiku-20241022",
        "claude-haiku-5-4",
    ):
        assert not regex.search(model), f"expected 1M toggle hidden for {model}"


def test_56_native_compaction_support_and_min_max_tokens() -> None:
    p = _provider("claude-opus-5-6")
    assert p.supports_native_compaction(model="claude-opus-5-6") is True
    assert p.supports_native_compaction(model="claude-sonnet-5-6") is True
    assert p.supports_native_compaction(model="claude-opus-5-7") is True
    assert supports_compaction_model("claude-opus-5-6") is True
    assert supports_compaction_model("claude-sonnet-5-6") is True
    assert supports_compaction_model("claude-nova-6") is False
    assert min_compaction_max_tokens("claude-opus-5-6") == 16_000
    assert min_compaction_max_tokens("claude-sonnet-5-6") == 16_000
    assert min_compaction_max_tokens("claude-opus-5-5") == 0

    p._runtime_model_info_cache["claude-opus-5-6"] = _RuntimeModelInfo(max_input_tokens=1_000_000)
    assert p._budget_capabilities_for("claude-opus-5-6") is not None
    assert _provider("claude-sonnet-5-6")._budget_capabilities_for("claude-sonnet-5-6") is not None


@pytest.mark.parametrize("model", ["claude-opus-5-6", "claude-sonnet-5-6"])
def test_56_compact_context_enforces_16k_floor_and_beta_on_wire(model: str) -> None:
    p = _provider(model, max_tokens=4096)
    fake_block = SimpleNamespace(
        model_dump=lambda **kw: {
            "type": "compaction",
            "content": "Summary of conversation.",
            "signature": "sig-56",
        }
    )
    fake_usage = SimpleNamespace(
        model_dump=lambda **kw: {
            "iterations": [
                {
                    "type": "compaction",
                    "input_tokens": 100,
                    "output_tokens": 50,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                }
            ]
        }
    )
    fake_response = SimpleNamespace(
        stop_reason="compaction",
        content=[fake_block],
        usage=fake_usage,
    )
    p.client.messages.create = AsyncMock(return_value=fake_response)

    req = _request("Summarize this history.", max_output_tokens=4096)
    result = asyncio.run(p.compact_context(req))
    assert result["kind"] == "native"
    call_kwargs = p.client.messages.create.await_args.kwargs
    assert call_kwargs["model"] == model
    assert call_kwargs["max_tokens"] == 16_000
    assert COMPACTION_BETA in call_kwargs["extra_headers"]["anthropic-beta"].split(",")
    assert call_kwargs["extra_body"] == {"compaction": {"type": "summarize"}}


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


@pytest.mark.parametrize(
    "model",
    [
        "my-proxy-model",
        "gpt-4o",
        "claude-opus-latest",
        "claude-sonnet-latest",
        "claude-3-5-sonnet-20241022",
        "claude-3-7-sonnet-20250219",
        "claude-3-opus-20240229",
        "claude-3-5-haiku-20241022",
    ],
)
def test_unrecognized_and_legacy_ids_keep_forced_tool_choice_and_optional_thinking(
    model: str,
) -> None:
    caps = AnthropicProvider._get_capabilities(model)
    assert caps.requires_adaptive_thinking is False
    assert caps.supports_forced_tool_choice is True

    tool = ToolSpec(
        name="lookup", description="Look up", parameters={"type": "object", "properties": {}}
    )
    p = _provider(model, extended_thinking=False)
    assembly = p._assemble_request_params(
        _request(tools=[tool], tool_choice="required"),
        request_options={"model": model},
        request_caps=caps,
    )
    assert assembly is not None
    assert assembly.params["tool_choice"] == {"type": "any"}
    assert "thinking" not in assembly.params


def test_detect_version_ignores_snapshot_dates_and_preserves_55_boundaries() -> None:
    assert AnthropicProvider._detect_version("claude-3-5-haiku-20241022", "haiku") == (0, 0)
    haiku_35 = AnthropicProvider._get_capabilities("claude-3-5-haiku-20241022")
    assert haiku_35.max_output_tokens == 64000
    assert haiku_35.supports_sampling is True
    assert haiku_35.supports_manual_thinking is True
    assert haiku_35.computer_use_tool_type != "computer_toolset_20260801"

    sonnet_55 = AnthropicProvider._get_capabilities("claude-sonnet-5-5")
    assert sonnet_55.supports_inline_system is False
    assert sonnet_55.min_cacheable_tokens == 1024
    assert sonnet_55.requires_adaptive_thinking is False
    assert sonnet_55.supports_forced_tool_choice is True

    haiku_55 = AnthropicProvider._get_capabilities("claude-haiku-5-5")
    assert haiku_55.supports_inline_system is False


@pytest.mark.parametrize("model", ["claude-opus-5-6", "claude-sonnet-5-6"])
@pytest.mark.parametrize(
    "override",
    [
        {"thinking": {"type": "disabled"}},
        {"thinking": {"type": "between_tools"}},
        {"thinking": {"type": "enabled", "budget_tokens": 4096}},
        {"thinking": {"type": "adaptive", "budget_tokens": 4096}},
        {"thinking": None},
        {"thinking": {"type": None}},
        {"extra_body": {"thinking": {"type": "disabled"}}},
        {"extra_body": {"thinking": {"type": "between_tools"}}},
        {"extra_body": {"thinking": {"type": "enabled", "budget_tokens": 4096}}},
        {"extra_body": {"thinking": {"type": "adaptive", "budget_tokens": 4096}}},
        {"extra_body": {"thinking": {"type": None}}},
    ],
)
def test_56_rejects_invalid_thinking_overrides_in_extra_params_and_extra_body(
    model: str, override: dict
) -> None:
    p = _provider(model, extra_request_params=override)
    with pytest.raises(KernelInvalidRequestError) as exc_info:
        p._assemble_request_params(
            _request(),
            request_options={"model": model},
            request_caps=p._get_capabilities(model),
        )
    assert exc_info.value.retryable is False

    # Also enforce when model is substituted through extra_body on a permissive base model.
    nested = dict(override.get("extra_body", override))
    nested["model"] = model
    p_sub = _provider("claude-sonnet-5", extra_request_params={"extra_body": nested})
    with pytest.raises(KernelInvalidRequestError) as sub_exc:
        p_sub._assemble_request_params(
            _request(),
            request_options={"model": "claude-sonnet-5"},
            request_caps=p_sub._get_capabilities("claude-sonnet-5"),
        )
    assert sub_exc.value.retryable is False


def test_opus_56_fast_mode_disabled_in_pricing_and_first_party_overrides() -> None:
    meta = pricing_metadata("claude-opus-5-6")
    assert meta is not None
    assert "confirmed_fast" not in meta["modifiers"]
    assert meta["modifiers"]["us_inference"] == "1.1"

    strict_fast = compute_cost_result(
        "claude-opus-5-6",
        input_tokens=1_000,
        output_tokens=1_000,
        speed="fast",
        inference_geo="global",
        strict=True,
    )
    assert strict_fast.cost_usd is None
    assert strict_fast.unavailable_reason == "fast_mode_rates_unavailable"

    for override in (
        {"speed": "fast"},
        {"extra_body": {"speed": "fast"}},
    ):
        p = _provider("claude-opus-5-6", extra_request_params=override)
        with pytest.raises(KernelInvalidRequestError) as exc_info:
            p._assemble_request_params(
                _request(),
                request_options={"model": "claude-opus-5-6"},
                request_caps=p._get_capabilities("claude-opus-5-6"),
            )
        assert exc_info.value.retryable is False

    p_sub = _provider(
        "claude-opus-5-5",
        extra_request_params={"extra_body": {"model": "claude-opus-5-6", "speed": "fast"}},
    )
    with pytest.raises(KernelInvalidRequestError) as sub_exc:
        p_sub._assemble_request_params(
            _request(),
            request_options={"model": "claude-opus-5-5"},
            request_caps=p_sub._get_capabilities("claude-opus-5-5"),
        )
    assert sub_exc.value.retryable is False

    # Non-first-party endpoints (e.g., Vertex proxy) may still pass speed='fast' via extra_body.
    p_custom = _provider(
        "claude-opus-5-6",
        base_url="https://vertex-proxy.example.test",
        extra_request_params={"extra_body": {"speed": "fast"}},
    )
    assembly = p_custom._assemble_request_params(
        _request(),
        request_options={"model": "claude-opus-5-6"},
        request_caps=p_custom._get_capabilities("claude-opus-5-6"),
    )
    assert assembly is not None
    assert assembly.params["extra_body"]["speed"] == "fast"

    # Fable 5.2 and Mythos 5.2 still allow explicit first-party speed='fast' overrides.
    for fast_model in ("claude-fable-5-2", "claude-mythos-5-2"):
        p_fast = _provider(fast_model, extra_request_params={"speed": "fast"})
        assembly_fast = p_fast._assemble_request_params(
            _request(),
            request_options={"model": fast_model},
            request_caps=p_fast._get_capabilities(fast_model),
        )
        assert assembly_fast is not None
        assert assembly_fast.params.get("extra_body", {}).get("speed") == "fast" or assembly_fast.params.get("speed") == "fast"


@pytest.mark.parametrize("model", ["claude-opus-5-6", "claude-sonnet-5-6"])
def test_56_thinking_display_titles_downgrades_when_non_streaming(model: str) -> None:
    # Provider configured with use_streaming=False
    p_non_stream = _provider(model, thinking_display="titles", use_streaming=False)
    assembly = p_non_stream._assemble_request_params(
        _request(),
        request_options={"model": model},
        request_caps=p_non_stream._get_capabilities(model),
    )
    assert assembly is not None
    assert assembly.params["thinking"]["display"] == "summarized"
    betas = assembly.params.get("extra_headers", {}).get("anthropic-beta", "").split(",")
    assert "thinking-display-titles-2026-12-01" not in betas

    # Per-request metadata={"stream": False} on a streaming provider
    p_stream = _provider(model, thinking_display="titles", use_streaming=True)
    req_non_stream = _request(metadata={"stream": False})
    assembly_meta = p_stream._assemble_request_params(
        req_non_stream,
        request_options={"model": model},
        request_caps=p_stream._get_capabilities(model),
    )
    assert assembly_meta is not None
    assert assembly_meta.params["thinking"]["display"] == "summarized"
    meta_betas = assembly_meta.params.get("extra_headers", {}).get("anthropic-beta", "").split(",")
    assert "thinking-display-titles-2026-12-01" not in meta_betas

    # Explicit extra_body display="titles" also downgrades when non-streaming
    p_extra = _provider(
        model,
        use_streaming=False,
        extra_request_params={
            "extra_body": {"thinking": {"type": "adaptive", "display": "titles"}}
        },
    )
    assembly_extra = p_extra._assemble_request_params(
        _request(),
        request_options={"model": model},
        request_caps=p_extra._get_capabilities(model),
    )
    assert assembly_extra is not None
    assert assembly_extra.params["extra_body"]["thinking"]["display"] == "summarized"
    extra_betas = assembly_extra.params.get("extra_headers", {}).get("anthropic-beta", "").split(",")
    assert "thinking-display-titles-2026-12-01" not in extra_betas


def test_list_models_and_model_list_info_reflect_runtime_effort_declarations() -> None:
    raw_entries = [
        {
            "id": "claude-opus-5-6",
            "display_name": "Claude Opus 5.6",
            "lifecycle": "active",
            "max_input_tokens": 1_000_000,
            "max_tokens": 128_000,
            "capabilities": {
                "effort": {
                    "supported": True,
                    "low": {"supported": True},
                    "medium": {"supported": True},
                    "high": {"supported": True},
                    "xhigh": {"supported": False},
                    "max": {"supported": False},
                }
            },
        },
        {
            "id": "claude-nova-6",
            "display_name": "Claude Nova 6",
            "lifecycle": "active",
            "max_input_tokens": 1_000_000,
            "max_tokens": 128_000,
            "capabilities": {
                "effort": {
                    "supported": True,
                    "low": {"supported": True},
                    "medium": {"supported": True},
                    "xhigh": {"supported": True},
                }
            },
        },
        {
            "id": "claude-bare-1",
            "display_name": "Claude Bare 1",
            "lifecycle": "active",
            "max_input_tokens": 200_000,
            "max_tokens": 8_192,
            "capabilities": {
                "effort": {
                    "supported": False,
                }
            },
        },
    ]

    class _FakeRawPage:
        async def json(self):
            return {"data": raw_entries, "has_more": False, "first_id": "claude-opus-5-6", "last_id": "claude-bare-1"}

        async def parse(self):
            return SimpleNamespace(
                data=[SimpleNamespace(**entry) for entry in raw_entries],
                has_more=False,
            )

    p = _provider("claude-sonnet-5-6")
    p._list_models_page = AsyncMock(return_value=_FakeRawPage())

    listed = asyncio.run(p.list_models(filters={}))
    by_id = {m.id: m for m in listed}
    assert by_id["claude-opus-5-6"].defaults["supported_reasoning_efforts"] == [
        "low",
        "medium",
        "high",
    ]
    assert by_id["claude-nova-6"].defaults["supported_reasoning_efforts"] == [
        "low",
        "medium",
        "xhigh",
    ]
    assert by_id["claude-bare-1"].defaults["supported_reasoning_efforts"] == []

    list_info = p.get_model_list_info()
    efforts = list_info["request_reasoning_efforts"]
    assert efforts["claude-opus-5-6"] == ["low", "medium", "high"]
    assert efforts["claude-nova-6"] == ["low", "medium", "xhigh"]
    assert efforts["claude-bare-1"] == []
