"""Wire-level integration tests: install() + opentelemetry-instrumentation-openai-v2.

Runs a real openai client against a local mock OpenAI HTTP server (no network
beyond 127.0.0.1, no paid calls) and inspects the spans and log records that
flow through the providers install() created.

Skipped when the optional openai-v2 instrumentation stack is not installed;
install with `pip install "last9-genai[openai]"` (dev) to run them.
"""

import json
import logging
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from opentelemetry.sdk._logs import LoggerProvider
from opentelemetry.sdk._logs.export import (
    InMemoryLogRecordExporter,
    SimpleLogRecordProcessor,
)
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from last9_genai import install

pytest.importorskip("opentelemetry.instrumentation.openai_v2")
pytest.importorskip("openai")
pytest.importorskip("httpx")

MOCK_RESPONSE = {
    "id": "chatcmpl-mock-1",
    "object": "chat.completion",
    "created": 1700000000,
    "model": "gpt-4o-mini",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello from mock provider"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
}


class _MockOpenAIHandler(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("content-length", 0))
        self.rfile.read(length)
        body = json.dumps(MOCK_RESPONSE).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class _MockOpenAIStreamHandler(BaseHTTPRequestHandler):
    """Server-sent-events chat.completion.chunk stream, as the real wire format."""

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("content-length", 0))
        self.rfile.read(length)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for chunk in MOCK_STREAM_CHUNKS:
            self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *args):
        pass


MOCK_STREAM_CHUNKS = [
    {
        "id": "chatcmpl-mock-stream",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": "Hello from "},
                "finish_reason": None,
            }
        ],
    },
    {
        "id": "chatcmpl-mock-stream",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": "gpt-4o-mini",
        "choices": [{"index": 0, "delta": {"content": "mock provider"}, "finish_reason": None}],
    },
    {
        "id": "chatcmpl-mock-stream",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": "gpt-4o-mini",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    },
]


@pytest.fixture
def mock_openai_server():
    server = HTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()


@pytest.fixture
def mock_openai_stream_server():
    server = HTTPServer(("127.0.0.1", 0), _MockOpenAIStreamHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()


@pytest.fixture
def clean_capture_env(monkeypatch):
    monkeypatch.delenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", raising=False)


@pytest.fixture(autouse=True)
def _uninstrument_openai_v2():
    """OpenAIInstrumentor is a process-wide singleton: without unwrapping, the
    second install() in the same process would reuse the previous test's
    (already shutdown) providers."""
    yield
    try:
        from opentelemetry.instrumentation.openai_v2 import OpenAIInstrumentor

        OpenAIInstrumentor().uninstrument()
    except ImportError:
        # The integration extra is optional, so teardown is a no-op when absent.
        pass


@pytest.fixture
def stack(clean_capture_env):
    """Fresh providers with in-memory exporters; OTel globals are not touched.

    Each test calls install() itself so capture_content / instrumentation
    options stay under the test's control.
    """
    span_exporter = InMemorySpanExporter()
    log_exporter = InMemoryLogRecordExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    logger_provider = LoggerProvider()
    logger_provider.add_log_record_processor(SimpleLogRecordProcessor(log_exporter))
    return span_exporter, log_exporter, tracer_provider, logger_provider


def _chat_completion(base_url):
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key="test-key")
    return client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are terse."},
            {"role": "user", "content": "Say hello"},
        ],
    )


def _llm_spans(span_exporter):
    return [s for s in span_exporter.get_finished_spans() if s.name.startswith("chat")]


def test_second_install_with_distinct_providers_reports_not_attached(mock_openai_server):
    first_exporter = InMemorySpanExporter()
    first_tracer_provider = TracerProvider()
    first_tracer_provider.add_span_processor(SimpleSpanProcessor(first_exporter))
    first_logger_provider = LoggerProvider()

    second_exporter = InMemorySpanExporter()
    second_tracer_provider = TracerProvider()
    second_tracer_provider.add_span_processor(SimpleSpanProcessor(second_exporter))
    second_logger_provider = LoggerProvider()

    first = install(
        tracer_provider=first_tracer_provider,
        logger_provider=first_logger_provider,
        set_global=False,
    )
    second = install(
        tracer_provider=second_tracer_provider,
        logger_provider=second_logger_provider,
        set_global=False,
    )

    assert first.openai_instrumented is True
    assert second.openai_instrumented is False
    assert "already attached to different providers" in (second.openai_instrumentation_error or "")

    _chat_completion(mock_openai_server)
    first.shutdown()
    second.shutdown()

    assert _llm_spans(first_exporter)
    assert _llm_spans(second_exporter) == []


def test_concurrent_installs_with_distinct_providers_attach_once(mock_openai_server, monkeypatch):
    from opentelemetry.instrumentation.openai_v2 import OpenAIInstrumentor

    # Hold each thread's first attachment check at a barrier so both threads
    # check before either attaches. When attachment is serialized, the second
    # thread cannot reach its check, the barrier times out, and the first
    # thread proceeds alone.
    barrier = threading.Barrier(2, timeout=1)
    checked = threading.local()
    original = OpenAIInstrumentor.is_instrumented_by_opentelemetry

    def is_instrumented(self):
        result = original.fget(self)
        if not getattr(checked, "done", False):
            checked.done = True
            try:
                barrier.wait()
            except threading.BrokenBarrierError:
                pass
        return result

    monkeypatch.setattr(
        OpenAIInstrumentor, "is_instrumented_by_opentelemetry", property(is_instrumented)
    )

    exporters = [InMemorySpanExporter(), InMemorySpanExporter()]
    handles = [None, None]

    def run_install(index):
        tracer_provider = TracerProvider()
        tracer_provider.add_span_processor(SimpleSpanProcessor(exporters[index]))
        handles[index] = install(
            tracer_provider=tracer_provider,
            logger_provider=LoggerProvider(),
            set_global=False,
        )

    threads = [threading.Thread(target=run_install, args=(i,)) for i in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    statuses = [handle.openai_instrumented for handle in handles]
    assert sorted(statuses) == [False, True]

    _chat_completion(mock_openai_server)
    for handle in handles:
        handle.shutdown()

    owner = statuses.index(True)
    assert _llm_spans(exporters[owner])
    assert _llm_spans(exporters[1 - owner]) == []


def test_install_capture_content_default_produces_content(stack, mock_openai_server):
    span_exporter, log_exporter, tracer_provider, logger_provider = stack
    handle = install(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        set_global=False,
    )
    assert handle.openai_instrumented is True, handle.openai_instrumentation_error

    response = _chat_completion(mock_openai_server)
    assert response.choices[0].message.content == "Hello from mock provider"
    handle.shutdown()

    spans = _llm_spans(span_exporter)
    assert spans, "no GenAI span produced for the mock chat completion"
    attrs = dict(spans[0].attributes or {})

    # New-convention span attributes carry the message content.
    input_messages = json.loads(attrs["gen_ai.input.messages"])
    assert any(
        m.get("role") == "user" and any(p.get("content") == "Say hello" for p in m.get("parts", []))
        for m in input_messages
    )
    output_messages = json.loads(attrs["gen_ai.output.messages"])
    assert any(
        any(p.get("content") == "Hello from mock provider" for p in m.get("parts", []))
        for m in output_messages
    )

    # The Last9 bridge promoted the same payloads onto the span.
    assert json.loads(attrs["gen_ai.prompt"]) == [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "Say hello"},
    ]
    completion = json.loads(attrs["gen_ai.completion"])
    assert completion == [
        {
            "role": "assistant",
            "content": "Hello from mock provider",
            "finish_reason": "stop",
            "index": 0,
        }
    ]
    assert attrs["gen_ai.prompt.0.content"] == "You are terse."
    assert attrs["gen_ai.completion.0.content"] == "Hello from mock provider"

    # Span events on the exported span carry the promoted payloads.
    span_events = {e.name: dict(e.attributes or {}) for e in spans[0].events}
    assert json.loads(span_events["gen_ai.content.prompt"]["content"])[1] == {
        "role": "user",
        "content": "Say hello",
    }
    assert json.loads(span_events["gen_ai.content.completion"]["completion"]) == [
        {
            "role": "assistant",
            "content": "Hello from mock provider",
            "finish_reason": "stop",
            "index": 0,
        }
    ]

    # The exported log records include the new-convention details event with
    # the input messages, which is what the bridge promotes.
    details = [
        exported.log_record
        for exported in log_exporter.get_finished_logs()
        if getattr(exported.log_record, "event_name", None)
        == "gen_ai.client.inference.operation.details"
    ]
    assert details, "details event was not exported"
    input_messages = details[0].attributes.get("gen_ai.input.messages")
    assert any(isinstance(m, dict) and m.get("role") == "user" for m in input_messages or [])


def test_install_capture_content_false_leaves_content_out(stack, mock_openai_server):
    """With content capture off, no message content may appear anywhere in the
    exported payloads: not in native GenAI span attributes, not in span events,
    not in exported log records. Metadata (model, tokens) must still be present."""
    span_exporter, log_exporter, tracer_provider, logger_provider = stack
    handle = install(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        capture_content=False,
        set_global=False,
    )
    assert handle.openai_instrumented is True

    response = _chat_completion(mock_openai_server)
    assert response.choices[0].message.content == "Hello from mock provider"
    handle.shutdown()

    spans = _llm_spans(span_exporter)
    assert spans
    span = spans[0]
    attrs = dict(span.attributes or {})

    # Native new-convention attributes: absent.
    assert "gen_ai.input.messages" not in attrs
    assert "gen_ai.output.messages" not in attrs
    # Bridge-promoted attributes and indexed variants: absent.
    assert "gen_ai.prompt" not in attrs
    assert "gen_ai.completion" not in attrs
    assert not [k for k in attrs if k.startswith("gen_ai.prompt.")]
    assert not [k for k in attrs if k.startswith("gen_ai.completion.")]

    # Span events: none may carry message content.
    for event in span.events:
        event_values = json.dumps({"name": event.name, "attributes": dict(event.attributes or {})})
        assert "Say hello" not in event_values
        assert "Hello from mock provider" not in event_values
        assert "You are terse." not in event_values

    # Exported log records: the details event is not emitted, and no record
    # body or attribute carries message content.
    records = log_exporter.get_finished_logs()
    for exported in records:
        record = exported.log_record
        record_payload = json.dumps(
            {
                "event": getattr(record, "event_name", None),
                "body": record.body,
                "attributes": dict(record.attributes or {}),
            },
            default=str,
        )
        assert "Say hello" not in record_payload
        assert "Hello from mock provider" not in record_payload

    # Metadata still present.
    assert attrs.get("gen_ai.request.model") == "gpt-4o-mini"
    assert attrs.get("gen_ai.usage.input_tokens") == 10


def test_install_upgrades_legacy_true_env_value(stack, mock_openai_server, caplog):
    """The value older Last9 docs recommended must not silently disable capture."""
    span_exporter, _, tracer_provider, logger_provider = stack
    os.environ["OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"] = "true"
    handle = install(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        set_global=False,
    )
    assert os.environ["OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"] == ("SPAN_AND_EVENT")

    with caplog.at_level(logging.INFO, logger="last9_genai"):
        response = _chat_completion(mock_openai_server)
    assert response.choices[0].message.content == "Hello from mock provider"
    handle.shutdown()

    spans = _llm_spans(span_exporter)
    assert spans
    attrs = dict(spans[0].attributes or {})
    assert "gen_ai.input.messages" in attrs
    assert "gen_ai.prompt" in attrs


def test_install_without_instrumentation_warns_and_runs(
    stack, mock_openai_server, monkeypatch, caplog
):
    """A broken instrumentation stack must not look like a successful install."""
    import builtins

    span_exporter, _, tracer_provider, logger_provider = stack
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "opentelemetry.instrumentation.openai_v2":
            raise ModuleNotFoundError("No module named 'opentelemetry.util.genai.instruments'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    with caplog.at_level("WARNING", logger="last9_genai"):
        handle = install(
            tracer_provider=tracer_provider,
            logger_provider=logger_provider,
            set_global=False,
        )

    assert handle.openai_instrumented is False
    assert "opentelemetry-util-genai" in (handle.openai_instrumentation_error or "")
    assert any("OpenAI instrumentation not enabled" in record.message for record in caplog.records)

    # The app still works, just without GenAI spans.
    response = _chat_completion(mock_openai_server)
    assert response.choices[0].message.content == "Hello from mock provider"
    handle.shutdown()
    assert _llm_spans(span_exporter) == []


def test_install_streaming_produces_single_promotion(stack, mock_openai_stream_server):
    """Wire-level streamed response: the supported stack emits exactly one
    details log event per streamed call (no gen_ai.choice events), and the
    bridge promotes prompt and completion exactly once."""
    from openai import OpenAI

    span_exporter, log_exporter, tracer_provider, logger_provider = stack
    handle = install(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        set_global=False,
    )
    assert handle.openai_instrumented is True

    client = OpenAI(base_url=mock_openai_stream_server, api_key="test-key")
    stream = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "Say hello"}],
        stream=True,
    )
    text = "".join(chunk.choices[0].delta.content or "" for chunk in stream if chunk.choices)
    assert text == "Hello from mock provider"
    handle.shutdown()

    spans = _llm_spans(span_exporter)
    assert spans
    attrs = dict(spans[0].attributes or {})

    # Native attributes carry the assembled content.
    output_messages = json.loads(attrs["gen_ai.output.messages"])
    assert any(
        any(p.get("content") == "Hello from mock provider" for p in m.get("parts", []))
        for m in output_messages
    )

    # Bridge promoted each side exactly once.
    assert json.loads(attrs["gen_ai.prompt"]) == [{"role": "user", "content": "Say hello"}]
    assert json.loads(attrs["gen_ai.completion"]) == [
        {
            "role": "assistant",
            "content": "Hello from mock provider",
            "finish_reason": "stop",
            "index": 0,
        }
    ]
    assert "gen_ai.prompt.1.role" not in attrs
    assert "gen_ai.completion.1.role" not in attrs

    # Exactly one details event, no gen_ai.choice events, on the exported
    # log records.
    event_names = [
        getattr(exported.log_record, "event_name", None)
        for exported in log_exporter.get_finished_logs()
    ]
    assert event_names.count("gen_ai.client.inference.operation.details") == 1
    assert event_names.count("gen_ai.choice") == 0
