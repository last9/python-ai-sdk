"""
Log-to-span bridge for OTel GenAI semantic conventions.

OpenTelemetry GenAI instrumentations emit request messages, responses, and tool
calls in two shapes, and Last9's LLM dashboard reads span attributes / events:

- New convention (opentelemetry-instrumentation-openai-v2 >= 2.4b0 with
  opentelemetry-util-genai 1.1b0): a single
  ``gen_ai.client.inference.operation.details`` log event per call whose
  attributes carry the input and output messages — emitted for streaming and
  non-streaming alike. This is the only event the supported openai-v2 stack
  emits.
- Old convention (other / older instrumentations): per-message events
  (``gen_ai.system.message`` / ``gen_ai.user.message`` / …) plus one
  ``gen_ai.choice`` event per completion choice.

The bridge promotes each side (prompts, completions) from whichever source
arrives first for a span and skips the other, so a span never carries the same
payload twice even if an environment mixes both conventions.

The promotion scheme is unchanged:
  - Span attribute `gen_ai.prompt`       : JSON array of prompt messages
  - Span attribute `gen_ai.completion`   : JSON array of completion choices
  - Span event `gen_ai.content.prompt`   : { content: <json array> }
  - Span event `gen_ai.content.completion`: { completion: <json array> }

Indexed attributes (`gen_ai.prompt.{i}.*`) are also emitted for compatibility with
AgentOps / Traceloop-style consumers.
"""

from __future__ import annotations

import json
import threading
from typing import Any, Dict, List

from opentelemetry import trace
from opentelemetry.sdk._logs import LogRecordProcessor, ReadWriteLogRecord

GEN_AI_PROMPT_EVENTS = {
    "gen_ai.system.message": "system",
    "gen_ai.user.message": "user",
    "gen_ai.assistant.message": "assistant",
    "gen_ai.tool.message": "tool",
}
GEN_AI_CHOICE_EVENT = "gen_ai.choice"

# New-convention summary event (openai-v2 >= 2.4b0 / util-genai >= 1.1b0): one
# log record whose attributes carry the whole request and response, emitted for
# both streaming and non-streaming calls. It is the only event the supported
# openai-v2 stack emits; per-message events and gen_ai.choice below come from
# old-convention emitters. The bridge promotes each side from whichever source
# arrives first, so mixing conventions for one call cannot double-promote.
GEN_AI_INFERENCE_DETAILS_EVENT = "gen_ai.client.inference.operation.details"
GEN_AI_INPUT_MESSAGES_ATTR = "gen_ai.input.messages"
GEN_AI_OUTPUT_MESSAGES_ATTR = "gen_ai.output.messages"


class Last9LogToSpanProcessor(LogRecordProcessor):
    """Promote GenAI log events to span attributes + events on the active span.

    Writes flat JSON-array attributes (what the Last9 LLM dashboard parses) and
    indexed attributes (AgentOps/Traceloop convention) so downstream renderers
    in either scheme can consume the payload.
    """

    def __init__(self, max_content_length: int = 4096):
        self._max = max_content_length
        self._state: Dict[int, Dict[str, Any]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _new_state() -> Dict[str, Any]:
        return {
            "prompts": [],
            "completions": [],
            "prompts_source": None,
            "completions_source": None,
        }

    def on_emit(self, log_record: ReadWriteLogRecord) -> None:
        record = log_record.log_record
        event_name = getattr(record, "event_name", None)
        if not event_name:
            return
        if (
            event_name != GEN_AI_CHOICE_EVENT
            and event_name != GEN_AI_INFERENCE_DETAILS_EVENT
            and event_name not in GEN_AI_PROMPT_EVENTS
        ):
            return

        span = trace.get_current_span()
        ctx = span.get_span_context()
        if not ctx.is_valid or not span.is_recording():
            return

        body = record.body
        if event_name == GEN_AI_INFERENCE_DETAILS_EVENT:
            messages_attr = (record.attributes or {}).get(GEN_AI_INPUT_MESSAGES_ATTR)
            outputs_attr = (record.attributes or {}).get(GEN_AI_OUTPUT_MESSAGES_ATTR)
            messages = (
                [entry for entry in messages_attr if isinstance(entry, dict)]
                if isinstance(messages_attr, (list, tuple))
                else None
            )
            outputs = (
                [entry for entry in outputs_attr if isinstance(entry, dict)]
                if isinstance(outputs_attr, (list, tuple))
                else None
            )
            if messages is None and outputs is None:
                return
            with self._lock:
                state = self._state.setdefault(ctx.span_id, self._new_state())
                # Each side (prompts, completions) is promoted from one
                # convention per span: the details event carries both, while
                # old-convention emitters send per-message events and one
                # gen_ai.choice per choice. Events from the same convention
                # accumulate; once a side has been promoted from one
                # convention, events from the other are skipped, so nothing is
                # promoted twice.
                if messages is not None and state["prompts_source"] in (None, "details"):
                    state["prompts_source"] = "details"
                    for entry in messages:
                        idx = len(state["prompts"])
                        prompt_entry = self._details_message_entry(entry)
                        state["prompts"].append(prompt_entry)
                        self._set_prompt_indexed(span, idx, prompt_entry, prompt_entry)
                    if state["prompts"]:
                        self._set_prompt_flat(span, state["prompts"])
                if outputs is not None and state["completions_source"] in (None, "details"):
                    state["completions_source"] = "details"
                    for entry in outputs:
                        idx = len(state["completions"])
                        completion_entry = self._details_output_entry(entry, idx)
                        state["completions"].append(completion_entry)
                        self._set_completion_indexed(span, idx, completion_entry, completion_entry)
                    if state["completions"]:
                        self._set_completion_flat(span, state["completions"])
            return

        if not isinstance(body, dict):
            return

        with self._lock:
            state = self._state.setdefault(ctx.span_id, self._new_state())

            if event_name == GEN_AI_CHOICE_EVENT:
                if state["completions_source"] not in (None, "choice"):
                    return
                state["completions_source"] = "choice"
                idx = len(state["completions"])
                entry = self._build_completion_entry(body)
                state["completions"].append(entry)
                self._set_completion_indexed(span, idx, entry, body)
                self._set_completion_flat(span, state["completions"])
            else:
                if state["prompts_source"] not in (None, "message_event"):
                    return
                state["prompts_source"] = "message_event"
                idx = len(state["prompts"])
                default_role = GEN_AI_PROMPT_EVENTS[event_name]
                entry = self._build_prompt_entry(default_role, body)
                state["prompts"].append(entry)
                self._set_prompt_indexed(span, idx, entry, body)
                self._set_prompt_flat(span, state["prompts"])

    def cleanup_span(self, span_id: int) -> None:
        """Release per-span state when the span ends (called from Last9SpanProcessor)."""
        with self._lock:
            self._state.pop(span_id, None)

    def shutdown(self) -> None:
        with self._lock:
            self._state.clear()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True

    def _truncate(self, value: Any) -> str:
        s = value if isinstance(value, str) else json.dumps(value, default=str)
        if len(s) > self._max:
            return s[: self._max] + "...[truncated]"
        return s

    def _build_prompt_entry(self, default_role: str, body: dict) -> dict:
        entry: Dict[str, Any] = {"role": body.get("role", default_role)}
        content = body.get("content")
        if content is not None:
            entry["content"] = content
        if body.get("tool_calls"):
            entry["tool_calls"] = body["tool_calls"]
        if body.get("id"):
            entry["tool_call_id"] = body["id"]
        return entry

    def _details_message_entry(self, message: dict) -> dict:
        """Map a new-convention input message ({"role", "parts": [...]}) onto the
        flat {role, content} entry the indexed/flat prompt attributes use."""
        entry: Dict[str, Any] = {"role": message.get("role", "user")}
        content = self._join_text_parts(message)
        if content is not None:
            entry["content"] = content
        return entry

    def _details_output_entry(self, message: dict, index: int) -> dict:
        """Map a new-convention output message ({"role", "parts", "finish_reason"})
        onto the flat completion entry."""
        entry: Dict[str, Any] = {"role": message.get("role", "assistant")}
        content = self._join_text_parts(message)
        if content is not None:
            entry["content"] = content
        if message.get("finish_reason") is not None:
            entry["finish_reason"] = message["finish_reason"]
        entry["index"] = index
        return entry

    @staticmethod
    def _join_text_parts(message: dict):
        parts = message.get("parts")
        if not isinstance(parts, (list, tuple)):
            return None
        contents: List[str] = []
        for part in parts:
            if (
                isinstance(part, dict)
                and part.get("type") == "text"
                and isinstance(part.get("content"), str)
            ):
                contents.append(part["content"])
        if not contents:
            return None
        return "".join(contents)

    def _build_completion_entry(self, body: dict) -> dict:
        message = body.get("message") or {}
        entry: Dict[str, Any] = {"role": message.get("role", "assistant")}
        if message.get("content") is not None:
            entry["content"] = message["content"]
        if message.get("tool_calls"):
            entry["tool_calls"] = message["tool_calls"]
        if body.get("finish_reason") is not None:
            entry["finish_reason"] = body["finish_reason"]
        if body.get("index") is not None:
            entry["index"] = body["index"]
        return entry

    def _set_prompt_indexed(self, span, idx: int, entry: dict, body: dict) -> None:
        span.set_attribute(f"gen_ai.prompt.{idx}.role", entry["role"])
        if "content" in entry:
            span.set_attribute(f"gen_ai.prompt.{idx}.content", self._truncate(entry["content"]))
        if "tool_calls" in entry:
            span.set_attribute(
                f"gen_ai.prompt.{idx}.tool_calls", self._truncate(entry["tool_calls"])
            )
        if "tool_call_id" in entry:
            span.set_attribute(f"gen_ai.prompt.{idx}.tool_call.id", str(entry["tool_call_id"]))

    def _set_completion_indexed(self, span, idx: int, entry: dict, body: dict) -> None:
        span.set_attribute(f"gen_ai.completion.{idx}.role", entry["role"])
        if "content" in entry:
            span.set_attribute(f"gen_ai.completion.{idx}.content", self._truncate(entry["content"]))
        if "tool_calls" in entry:
            span.set_attribute(
                f"gen_ai.completion.{idx}.tool_calls",
                self._truncate(entry["tool_calls"]),
            )
        if "finish_reason" in entry:
            span.set_attribute(f"gen_ai.completion.{idx}.finish_reason", entry["finish_reason"])
        if "index" in entry:
            span.set_attribute(f"gen_ai.completion.{idx}.index", entry["index"])

    def _set_prompt_flat(self, span, prompts: List[dict]) -> None:
        payload = self._truncate(prompts)
        span.set_attribute("gen_ai.prompt", payload)
        span.add_event("gen_ai.content.prompt", {"content": payload})

    def _set_completion_flat(self, span, completions: List[dict]) -> None:
        payload = self._truncate(completions)
        span.set_attribute("gen_ai.completion", payload)
        span.add_event("gen_ai.content.completion", {"completion": payload})
