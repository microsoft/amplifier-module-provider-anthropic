"""Lossless Messages on-demand compaction, qualified for the direct Claude API."""

import copy
import hmac

from amplifier_core.llm_errors import LLMError

from ._image_content import image_values

KEY = "anthropic:compaction"
BETA = "compact-2026-09-04"
PORTABLE = "context-managed:portable-summary"
# Documented models supporting compact-2026-09-04 on-demand compaction.
# https://platform.claude.com/docs/en/build-with-claude/compaction-background
MODELS = frozenset({
    "claude-fable-5-2",
    "claude-mythos-5-2",
    "claude-fable-5-1",
    "claude-mythos-5-1",
    "claude-fable-5",
    "claude-mythos-5",
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-5",
    "claude-sonnet-5",
    "claude-haiku-5-5",
    "claude-opus-4-8",
    "claude-opus-4-7",
    "claude-opus-4-6",
    "claude-sonnet-4-6",
})
_THINKING_BINDING_BETA = "thinking-binding-controls-2026-08-01"


def validate_block(block):
    if (not isinstance(block, dict) or block.get("type") != "compaction"
            or not isinstance(block.get("signature"), str) or not block["signature"]
            or not isinstance(block.get("content"), str) or not block["content"]):
        raise ValueError("Expected one signed Claude compaction block")


def scope_for(client):
    endpoint = str(getattr(client, "base_url", "")).rstrip("/")
    key = getattr(client, "api_key", None)
    if endpoint != "https://api.anthropic.com" or not isinstance(key, str) or not key:
        return None
    # SDK or HTTP auth overrides can select a different account on the same URL.
    # Their signed blocks cannot be qualified by the provider's API key.
    http = getattr(client, "_client", None)
    configured_headers = [*getattr(client, "_custom_headers", {}), *getattr(http, "headers", {})]
    identity_headers = {"authorization", "x-api-key", "anthropic-workspace-id", "anthropic-user-profile-id"}
    if (getattr(client, "auth_token", None) or getattr(client, "custom_auth", None) is not None
            or getattr(http, "auth", None) is not None
            or identity_headers.intersection(map(str.lower, configured_headers))):
        return None
    return hmac.digest(key.encode(), b"anthropic:compaction:api.anthropic.com:v1", "sha256").hex()


def saved_message(model, scope, block):
    validate_block(block)
    return {
        # Managed Context persists this derived row separately from real turns.
        # The Messages adapter expands it to the signed assistant block on the wire.
        "role": "user",
        "content": block["content"],
        "metadata": {
            "ephemeral": True, "persisted": True, "source": "context-managed", PORTABLE: True,
            KEY: {"version": 1, "model": model, "scope": scope, "block": copy.deepcopy(block)},
        },
    }


def load_block(message, model, scope):
    state = (message.get("metadata") or {}).get(KEY)
    if not isinstance(state, dict) or state.get("version") != 1 or state.get("model") != model:
        return None
    if not scope or not isinstance(state.get("scope"), str) or not hmac.compare_digest(scope, state["scope"]):
        return None
    block = state.get("block")
    validate_block(block)
    metadata = message["metadata"]
    if PORTABLE in metadata and (metadata[PORTABLE] is not True or message.get("content") != block["content"]):
        raise ValueError("Claude portable summary differs from its signed native content")
    return copy.deepcopy(block)


def _strip_thinking_for_compaction(messages):
    """Remove historical thinking/redacted_thinking blocks from compaction input.

    Standalone compaction requests deliberately omit top-level ``thinking``
    configuration (and may cover non-contiguous recovery windows where earlier
    prefix messages were omitted). Leaving signed thinking blocks inside such
    messages causes Anthropic's ``/messages/count_tokens`` and ``/messages``
    endpoints to reject the request with HTTP 400 signature-mismatch errors.
    """
    if not isinstance(messages, list):
        return messages
    sanitized = []
    changed = False
    for msg in messages:
        if not isinstance(msg, dict):
            sanitized.append(msg)
            continue
        content = msg.get("content")
        if msg.get("role") == "assistant" and isinstance(content, list):
            kept = [
                block
                for block in content
                if not (
                    isinstance(block, dict)
                    and block.get("type") in {"thinking", "redacted_thinking"}
                )
            ]
            if len(kept) != len(content):
                changed = True
                if not kept:
                    # Thinking-only assistant message: drop cleanly rather than
                    # sending an invalid empty content list.
                    continue
                msg = {**msg, "content": kept}
        # Merge consecutive same-role messages if a thinking-only assistant turn
        # between two user turns was dropped.
        if (
            sanitized
            and isinstance(sanitized[-1], dict)
            and isinstance(msg, dict)
            and sanitized[-1].get("role") == msg.get("role")
        ):
            prev = sanitized[-1]
            prev_c = prev.get("content")
            cur_c = msg.get("content")
            prev_blocks = (
                list(prev_c)
                if isinstance(prev_c, list)
                else ([{"type": "text", "text": prev_c}] if isinstance(prev_c, str) and prev_c else [])
            )
            cur_blocks = (
                list(cur_c)
                if isinstance(cur_c, list)
                else ([{"type": "text", "text": cur_c}] if isinstance(cur_c, str) and cur_c else [])
            )
            sanitized[-1] = {**prev, "content": prev_blocks + cur_blocks}
            changed = True
        else:
            sanitized.append(msg)
    return sanitized if changed else messages


def request_params(assembled):
    """Use the same native input for authoritative count and signed summary creation."""
    params = {key: assembled[key] for key in
              ("model", "messages", "system", "tools", "max_tokens", "extra_headers")
              if key in assembled}
    if "messages" in params:
        params["messages"] = _strip_thinking_for_compaction(params["messages"])
    headers = dict(params.get("extra_headers") or {})
    betas = [
        v
        for v in headers.get("anthropic-beta", "").split(",")
        if v and v != _THINKING_BINDING_BETA
    ]
    if BETA not in betas:
        betas.append(BETA)
    headers["anthropic-beta"] = ",".join(betas)
    params["extra_headers"] = headers
    return params


async def summarize(client, params, *, instructions=None):
    compaction_body = {"type": "summarize"}
    if isinstance(instructions, str) and instructions.strip():
        compaction_body["instructions"] = instructions.strip()
    try:
        return await client.messages.create(**params, extra_body={"compaction": compaction_body})
    except Exception as exc:
        if not image_values(params):
            raise
        # Even a generic SDK error holds the image-bearing HTTP request. Keep
        # only the HTTP status, and leave the handler before raising to detach it.
        error = LLMError("Anthropic native image compaction failed", provider="anthropic",
                         model=params["model"], status_code=getattr(exc, "status_code", None))
    raise error


def billed_usage(usage):
    """A standalone summary reports billed usage in iterations, with zero top-level usage."""
    totals = {}
    keys = {"input_tokens": "input_tokens", "output_tokens": "output_tokens",
            "cache_creation_input_tokens": "cache_write_tokens", "cache_read_input_tokens": "cache_read_tokens"}
    for iteration in usage.get("iterations") or []:
        if isinstance(iteration, dict) and iteration.get("type") == "compaction":
            for source, dest in keys.items():
                count = iteration.get(source)
                if type(count) is int and count >= 0:
                    totals[dest] = totals.get(dest, 0) + count
    return totals


def compaction_usage(billed):
    """The Core usage contract includes cache reads in input_tokens."""
    totals = dict(billed)
    if totals:
        totals["input_tokens"] = totals.get("input_tokens", 0) + totals.get("cache_read_tokens", 0)
        totals["total_tokens"] = totals["input_tokens"] + totals.get("output_tokens", 0)
    return totals
