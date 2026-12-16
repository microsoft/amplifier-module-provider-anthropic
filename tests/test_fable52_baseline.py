"""Offline Fable 5.2 baseline; not live vendor acceptance or billed costs."""

import asyncio
from copy import deepcopy
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from amplifier_core.llm_errors import InvalidRequestError
from amplifier_core.message_models import ChatRequest, Message, ToolSpec

from amplifier_module_provider_anthropic import AnthropicProvider, _RuntimeModelInfo
from amplifier_module_provider_anthropic._cost import compute_cost
from tests._helpers import FakeCoordinator

MODEL = "claude-fable-5-2"


def provider(**config):
    return AnthropicProvider(
        api_key="offline-placeholder",
        config={
            "default_model": MODEL,
            "enable_prompt_caching": False,
            "max_retries": 0,
            "reasoning_effort": "high",
            **config,
        },
        coordinator=FakeCoordinator(),
    )


def request(choice=None):
    return ChatRequest(
        messages=[Message(role="user", content="Hello")],
        tools=[ToolSpec(name="lookup", description="Lookup", parameters={"type": "object"})],
        tool_choice=choice,
    )


def assemble(p, req, **options):
    return p._assemble_request_params(
        req,
        request_options=options,
        request_caps=p._get_capabilities(options.get("model", p.default_model)),
    ).params


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        ({"input_tokens": 1_000_000}, "8"),
        ({"output_tokens": 1_000_000}, "40"),
        ({"cache_read_input_tokens": 1_000_000}, ".20"),
        ({"cache_creation_input_tokens": 1_000_000}, "10"),
        ({"cache_creation_5m_input_tokens": 1_000_000}, "10"),
        ({"cache_creation_1h_input_tokens": 1_000_000}, "16"),
        ({
            "input_tokens": 1000, "output_tokens": 200,
            "cache_read_input_tokens": 3000, "cache_creation_input_tokens": 1000,
            "cache_creation_5m_input_tokens": 400,
            "cache_creation_1h_input_tokens": 600,
        }, ".0302"),
    ],
)
def test_exact_standard_cost_categories_and_mixed_ttl(usage, expected):
    assert compute_cost(MODEL, **usage) == Decimal(expected)


@pytest.mark.parametrize("model", [
    MODEL + "-20261109", MODEL + "-latest", "claude-fable-5-20", "claude-mythos-5-2",
])
def test_no_guessed_pricing_or_cold_budget(model):
    assert compute_cost(model, input_tokens=1000) is None
    p = provider()
    assert p._budget_capabilities_for(model) is None
    assert p._client is None


@pytest.mark.parametrize("choice", ["required", {"type": "any"}, {"type": "tool", "name": "lookup"}])
@pytest.mark.parametrize("location", ["request", "options", "expert", "extra_body"])
def test_forced_choice_rejected_including_expert_wire(choice, location):
    config = {}
    options = {}
    if location == "options":
        options["tool_choice"] = choice
    elif location in {"expert", "extra_body"}:
        wire = {"type": "any"} if choice == "required" else choice
        config["extra_request_params"] = (
            {"tool_choice": wire} if location == "expert"
            else {"extra_body": {"tool_choice": wire}}
        )
    p = provider(**config)
    req = request(choice if location == "request" else "auto")
    before = deepcopy(req.model_dump())
    with pytest.raises(InvalidRequestError, match=MODEL) as caught:
        assemble(p, req, **options)
    assert caught.value.model == MODEL
    assert caught.value.status_code == 400
    assert "claude-opus-5-5" not in str(caught.value)
    assert req.model_dump() == before
    assert p._client is None


@pytest.mark.parametrize("extra", [
    {"model": MODEL, "tool_choice": {"type": "any"}},
    {"extra_body": {"model": MODEL, "tool_choice": {"type": "tool", "name": "lookup"}}},
])
def test_expert_model_override_cannot_bypass_rejection(extra):
    p = provider(default_model="claude-fable-5-1", extra_request_params=extra)
    with pytest.raises(InvalidRequestError, match=MODEL):
        assemble(p, request("auto"))


@pytest.mark.parametrize("choice", [None, "auto", "none", {"type": "auto"}, {"type": "none"}])
def test_ordinary_choices_still_assemble(choice):
    params = assemble(provider(), request(choice))
    assert params["model"] == MODEL
    assert params["max_tokens"] == 128000
    if choice is None:
        assert "tool_choice" not in params
    else:
        expected = choice if isinstance(choice, dict) else {"type": choice}
        assert params["tool_choice"] == expected


def test_final_wire_override_precedence_and_no_mutation():
    extra = {"extra_body": {"tool_choice": {"type": "auto"}}}
    p = provider(extra_request_params=extra)
    req = request("required")
    before = deepcopy(extra)
    params = assemble(p, req)
    assert params["extra_body"]["tool_choice"] == {"type": "auto"}
    assert extra == before
    # An override away from the exact model preserves existing expert policy.
    p = provider(extra_request_params={"model": "claude-fable-5-1"})
    assert assemble(p, req)["tool_choice"] == {"type": "any"}


def test_exact_capability_and_prior_models_preserved():
    p = provider()
    caps = p._get_capabilities(MODEL)
    assert not caps.supports_forced_tool_choice
    assert caps.supports_1m and caps.max_output_tokens == 128000
    assert not caps.supports_speed and not caps.supports_sampling
    assert not caps.supports_manual_thinking and caps.thinking_always_on
    overlay = p._apply_runtime_capability_overrides(
        caps, _RuntimeModelInfo(max_input_tokens=1_000_000)
    )
    assert not overlay.supports_forced_tool_choice
    for old in ["claude-fable-5", "claude-fable-5-1", "claude-mythos-5-2", MODEL + "-latest"]:
        assert p._get_capabilities(old).supports_forced_tool_choice
        assert assemble(provider(default_model=old), request("required"))["tool_choice"] == {"type": "any"}


@pytest.mark.parametrize(("enabled", "limit"), [(False, 200_000), (True, 1_000_000)])
def test_cold_budget_recognition_preserves_1m_policy(enabled, limit):
    p = provider(enable_1m_context=enabled)
    assert not p._runtime_model_info_cache
    caps = p._budget_capabilities_for(MODEL)
    assert caps is not None
    assert p._budget_input_limit(MODEL, caps) == limit
    assert p.get_info().defaults["context_window"] == limit
    assert p._client is None
    p.client.messages.count_tokens = AsyncMock(return_value=SimpleNamespace(input_tokens=100))
    result = asyncio.run(p.request_budget(request(), context_estimate=100))
    assert result is not None
    assert result["input_limit_tokens"] == limit
    assert result["max_output_tokens"] == 128000
    assert result["measurement"]["kind"] == "provider_count"


def test_fable52_sets_thinking_display_and_updates_beta():
    """Fable 5.2 gets thinking.display='summarized' by default and adds the
    updates beta header when thinking_display='updates' is selected."""
    params = assemble(provider(), request())
    assert params["thinking"] == {
        "type": "adaptive",
        "display": "summarized",
        "block_binding": {"prefix_mismatch_behavior": "drop_block"},
    }

    params_updates = assemble(provider(thinking_display="updates"), request())
    assert params_updates["thinking"]["display"] == "updates"
    betas = params_updates["extra_headers"]["anthropic-beta"].split(",")
    assert "thinking-display-updates-2026-08-18" in betas
    assert "thinking-binding-controls-2026-08-01" in betas

    # Explicit None or invalid thinking_display safely falls back to "summarized".
    params_none = assemble(provider(thinking_display=None), request())
    assert params_none["thinking"]["display"] == "summarized"
    params_bad = assemble(provider(thinking_display="bogus"), request())
    assert params_bad["thinking"]["display"] == "summarized"

    # Explicit disabled override via extra_body must NOT gain a display field.
    p_disabled = provider(
        extra_request_params={"extra_body": {"thinking": {"type": "disabled"}}}
    )
    params_disabled = assemble(p_disabled, request())
    assert params_disabled["extra_body"]["thinking"] == {"type": "disabled"}
    assert "display" not in params_disabled.get("thinking", {})

    # Partial extra_body thinking override preserves merged display="updates" + beta.
    p_partial = provider(
        thinking_display="updates",
        extra_request_params={
            "extra_body": {
                "thinking": {
                    "type": "adaptive",
                    "block_binding": {"prefix_mismatch_behavior": "drop_block"},
                }
            }
        },
    )
    params_partial = assemble(p_partial, request())
    assert params_partial["extra_body"]["thinking"]["display"] == "updates"
    assert "thinking-display-updates-2026-08-18" in params_partial["extra_headers"][
        "anthropic-beta"
    ].split(",")

    # Explicit empty anthropic-beta downgrades pre-existing display="updates" too.
    p_existing_updates_no_beta = provider(
        extra_request_params={
            "extra_body": {"thinking": {"type": "adaptive", "display": "updates"}},
            "extra_headers": {"anthropic-beta": ""},
        },
    )
    params_existing_no_beta = assemble(p_existing_updates_no_beta, request())
    assert params_existing_no_beta["extra_body"]["thinking"]["display"] == "summarized"
    assert params_existing_no_beta["extra_headers"]["anthropic-beta"] == ""

    # Unhashable thinking_display config safely falls back to "summarized".
    params_unhashable = assemble(provider(thinking_display=["updates"]), request())
    assert params_unhashable["thinking"]["display"] == "summarized"


def test_turn_scoped_system_message_keeps_system_prefix_immutable():
    """Turn-scoped system messages stay out of top-level system, emit an inline
    turn-scoped system message with clear_at='next_user_message', combine betas
    cleanly with display='updates', and stay outside conversation cache breakpoints."""
    req = ChatRequest(
        messages=[
            Message(role="system", content="Immutable host guidance"),
            Message(role="user", content="Turn 1"),
            Message(role="assistant", content="Response 1"),
            Message(role="user", content="Turn 2"),
            Message(
                role="system",
                content="Ephemeral coordination snapshot",
                metadata={"turn_scoped": True},
            ),
        ]
    )
    params = assemble(
        provider(enable_prompt_caching=True, thinking_display="updates"), req
    )
    sys_texts = [b["text"] for b in params["system"]]
    assert sys_texts == ["Immutable host guidance"]
    assert params["messages"][-1] == {
        "role": "system",
        "content": [{"type": "text", "text": "Ephemeral coordination snapshot"}],
        "clear_at": "next_user_message",
    }
    # Cache breakpoint must NEVER land on the volatile turn-scoped tail.
    assert "cache_control" not in params["messages"][-1]["content"][-1]
    assert "cache_control" in params["messages"][-2]["content"][-1]
    betas = params["extra_headers"]["anthropic-beta"].split(",")
    assert "mid-conversation-system-clear-at-2026-08-21" in betas
    assert "thinking-display-updates-2026-08-18" in betas
    assert "thinking-binding-controls-2026-08-01" in betas

    # Explicitly suppressed anthropic-beta falls back to a marked user message
    # rather than sending a beta-dependent clear_at payload without its header.
    params_suppressed = assemble(
        provider(extra_request_params={"extra_headers": {"anthropic-beta": ""}}), req
    )
    assert params_suppressed["messages"][-1]["role"] == "user"
    assert "clear_at" not in params_suppressed["messages"][-1]
    assert "<system-reminder>" in params_suppressed["messages"][-1]["content"][0]["text"]

    # Trailing assistant prefill stays last; turn-scoped reminder is inserted
    # before it and both remain outside conversation cache breakpoints.
    req_prefill = ChatRequest(
        messages=[
            Message(role="system", content="Immutable host guidance"),
            Message(role="user", content="Turn 1"),
            Message(role="assistant", content="Partial answer..."),
            Message(
                role="system",
                content="Ephemeral state",
                metadata={"turn_scoped": True},
            ),
        ]
    )
    params_prefill = assemble(provider(enable_prompt_caching=True), req_prefill)
    assert params_prefill["messages"][-1]["role"] == "assistant"
    assert params_prefill["messages"][-2]["role"] == "user"
    assert "<system-reminder>" in params_prefill["messages"][-2]["content"][0]["text"]
    assert "cache_control" not in params_prefill["messages"][-1]["content"][-1]
    assert "cache_control" not in params_prefill["messages"][-2]["content"][-1]