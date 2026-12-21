"""Bounded count-attempt evidence, separate from generation and its authority.

Only the explicit raw option enables private failed-input copies. Hosts must
consume that raw event into their private capture owner before ordinary logging.
The fingerprint identifies the projected SDK body, never credentials/headers or
a reconstructed ChatRequest. Unsupported/oversize copies stay explicitly absent.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from typing import Any

from amplifier_core.utils import redact_secrets

from ._count_diagnostics import bounded_identifier
from ._image_content import diagnostic_copy, image_echoes

EVENT = "provider:token_count"
RAW_EVENT = "provider:token_count:raw"
MAX_BYTES = 16 * 1024 * 1024
MAX_SHAPE_NODES = 100_000
MAX_RESPONSE_BYTES = 64 * 1024
_BETAS = frozenset({"compact-2026-09-04", "thinking-binding-controls-2026-08-01",
    "context-1m-2025-08-07", "extended-cache-ttl-2025-04-11", "fast-mode-2026-02-01",
    "interleaved-thinking-2025-05-14", "task-budgets-2026-03-13",
    "mid-conversation-system-clear-at-2026-08-21",
    "thinking-display-updates-2026-08-18",
    "thinking-display-titles-2026-12-01",
    "thinking-token-count-2026-05-13",
    "computer-use-2024-10-22", "computer-use-2025-01-24", "computer-use-2025-11-24"})
_BLOCKS = frozenset({"text", "thinking", "redacted_thinking", "compaction", "tool_use",
    "tool_result", "image", "document", "search_result", "server_tool_use"})
_CONTROLS = ("thinking", "tool_choice", "output_config", "context_management", "compaction")


def _shape(body):
    messages = body.get("messages")
    tools = body.get("tools")
    result = {"messages": len(messages) if type(messages) is list else 0,
              "tools": len(tools) if type(tools) is list else 0,
              "has_system": "system" in body, "roles": {}, "blocks": {}, "bounded": False}
    remaining = MAX_SHAPE_NODES

    def content(value, depth=0):
        nonlocal remaining
        if remaining <= 0 or depth > 24:
            result["bounded"] = True
            return
        remaining -= 1
        if type(value) is str:
            kind = "text"
        elif type(value) is dict:
            kind = value.get("type")
            kind = kind if type(kind) is str and kind in _BLOCKS else "other"
            if kind == "tool_result":
                content(value.get("content"), depth + 1)
        elif type(value) is list:
            for child in value:
                content(child, depth + 1)
                if remaining <= 0:
                    result["bounded"] = True
                    break
            return
        else:
            return
        result["blocks"][kind] = result["blocks"].get(kind, 0) + 1

    for row in messages if type(messages) is list else []:
        if remaining <= 0:
            result["bounded"] = True
            break
        if type(row) is dict:
            role = row.get("role")
            role = role if type(role) is str and role in {"user", "assistant", "system"} else "other"
            result["roles"][role] = result["roles"].get(role, 0) + 1
            content(row.get("content"))
        remaining -= 1
    return result


class CountObservation:
    def __init__(self, params, *, purpose, native_summary, raw):
        self.count_id = str(uuid.uuid4())
        self.started = 0.0
        self.elapsed_ms = None
        self.raw_body = None
        # Do not retain headers, even privately. The SDK projection currently
        # has only extra_headers as transport data; keep an explicit body list.
        body = {key: params[key] for key in ("model", "messages", "system", "tools",
                "thinking", "tool_choice", "output_config", "context_management", "compaction") if key in params}
        request = {"fingerprint_status": "unavailable", "shape": _shape(body),
                   "controls": {key: key in body for key in _CONTROLS}}
        headers = params.get("extra_headers")
        beta = headers.get("anthropic-beta", "") if type(headers) is dict else ""
        values = beta.split(",") if type(beta) is str and len(beta) <= 4096 else []
        request["betas"] = sorted({v.strip() for v in values if v.strip() in _BETAS})
        request["unknown_beta_count"] = sum(bool(v.strip()) and v.strip() not in _BETAS for v in values)
        if type(beta) is not str or len(beta) > 4096:
            request["beta_status"] = "unavailable"
        digest, size = hashlib.sha256(), 0
        chunks = [] if raw else None
        # Iteration avoids a second large serialized body when capture is off.
        try:
            for index, part in enumerate(json.JSONEncoder(sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                                         allow_nan=False).iterencode(body)):
                encoded = part.encode("utf-8")
                size += len(encoded)
                if size > MAX_BYTES or index >= MAX_SHAPE_NODES * 10:
                    request["fingerprint_status"] = "bounded"
                    break
                digest.update(encoded)
                if chunks is not None:
                    chunks.append(part)
            else:
                request.update(fingerprint_status="complete", sha256=digest.hexdigest(), bytes=size)
                if chunks is not None:
                    self.raw_body = "".join(chunks)
        except (TypeError, ValueError, RecursionError, OverflowError):
            pass
        self.row = {"diagnostic_version": 1, "count_id": self.count_id,
                    "provider": "anthropic", "model": bounded_identifier(body.get("model"), 128) or "unknown",
                    "source": "anthropic.messages.count_tokens", "route": "/v1/messages/count_tokens",
                    "purpose": purpose, "native_summary": native_summary, "request": request}

    def start(self):
        self.started = time.monotonic()

    def stop(self):
        self.elapsed_ms = round(max(0, time.monotonic() - self.started) * 1000, 3)

    def finish(self, *, phase, **fields):
        return {**self.row, "phase": phase, "elapsed_ms": self.elapsed_ms,
                **fields}

    def private_failure(self, response: Any, *, secret: str | None, redact_text):
        """Build only a bounded private copy; never touch SDK request/headers.

        Response prose is not proven content-free. It is available only under
        raw opt-in and must remain private, even after recognizable redaction.
        """
        if self.raw_body is None:
            return {"raw_capture_status": "request_unavailable"}
        # SDK error bodies may be unstructured/large. Bound before traversing
        # for image echoes or invoking the ordinary diagnostic-copy redactor.
        chunks, size = [], 0
        try:
            for index, part in enumerate(json.JSONEncoder(ensure_ascii=False, allow_nan=False).iterencode(response)):
                size += len(part.encode("utf-8"))
                if size > MAX_RESPONSE_BYTES or index >= MAX_SHAPE_NODES:
                    response = {"capture_status": "bounded"}
                    break
                chunks.append(part)
            else:
                response = json.loads("".join(chunks))
        except (TypeError, ValueError, RecursionError, OverflowError):
            response = {"capture_status": "unsupported"}
        request = json.loads(self.raw_body)
        # Reuse the provider's existing image omission contract, including
        # exact image echoes in otherwise unrecognized validation prose.
        images = image_echoes(request)
        result = {"raw_request": diagnostic_copy(request, images),
                  "raw_response": diagnostic_copy(response, images)}
        encoded = json.dumps(redact_secrets(result), ensure_ascii=False, allow_nan=False)
        if len(encoded.encode("utf-8")) > MAX_BYTES:
            return {"raw_capture_status": "bounded"}
        safe = json.loads(encoded)

        def scrub(value):
            if type(value) is str:
                # Dictionary-key redaction alone misses credential echoes.
                if type(secret) is str and secret:
                    value = value.replace(secret, "[REDACTED]")
                if "@" not in value or ":" not in value:
                    return value
                # The existing URL-userinfo pattern is appropriate for short
                # error tokens, not an arbitrarily long conversation string.
                # Tokenize linearly and omit oversize possible credential URLs
                # instead of applying a backtracking pattern to megabytes.
                def token(match):
                    text = match.group()
                    if "@" not in text or ":" not in text:
                        return text
                    return redact_text(text) if len(text) <= 2048 else "[credential URL omitted]"
                return re.sub(r"\S+", token, value)
            if type(value) is dict:
                return {key: scrub(child) for key, child in value.items()}
            if type(value) is list:
                return [scrub(child) for child in value]
            return value
        return {**scrub(safe), "raw_capture_status": "prepared", "raw_content_sensitive": True}
