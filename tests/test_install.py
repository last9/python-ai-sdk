"""Unit tests for last9_genai.install."""

import os

from opentelemetry.sdk._logs import LoggerProvider
from opentelemetry.sdk.trace import TracerProvider

from last9_genai import (
    InstallHandle,
    Last9LogToSpanProcessor,
    Last9SpanProcessor,
    install,
)


def test_install_creates_providers_and_processors():
    handle = install(instrument_openai=False, set_global=False)

    assert isinstance(handle, InstallHandle)
    assert isinstance(handle.tracer_provider, TracerProvider)
    assert isinstance(handle.logger_provider, LoggerProvider)
    assert isinstance(handle.span_processor, Last9SpanProcessor)
    assert isinstance(handle.log_processor, Last9LogToSpanProcessor)
    assert handle.span_processor.log_processor is handle.log_processor


def test_install_uses_provided_tracer_provider():
    tp = TracerProvider()
    handle = install(tracer_provider=tp, instrument_openai=False, set_global=False)
    assert handle.tracer_provider is tp


def test_install_uses_provided_logger_provider():
    lp = LoggerProvider()
    handle = install(logger_provider=lp, instrument_openai=False, set_global=False)
    assert handle.logger_provider is lp


def test_install_sets_capture_content_env_var(monkeypatch):
    monkeypatch.delenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", raising=False)
    install(instrument_openai=False, set_global=False)
    assert os.environ.get("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT") == "SPAN_AND_EVENT"


def test_install_does_not_override_capture_content_env_var(monkeypatch):
    monkeypatch.setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "false")
    install(instrument_openai=False, set_global=False)
    assert os.environ.get("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT") == "false"


def test_install_preserves_explicit_capture_mode(monkeypatch):
    monkeypatch.setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "EVENT_ONLY")
    install(instrument_openai=False, set_global=False)
    assert os.environ.get("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT") == "EVENT_ONLY"


def test_install_upgrades_legacy_true_value(monkeypatch, caplog):
    # The value Last9 docs <= 1.3.0 recommended; the util-genai handler used by
    # opentelemetry-instrumentation-openai-v2 >= 2.4b0 rejects it and silently
    # disables content capture.
    monkeypatch.setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "true")
    with caplog.at_level("INFO", logger="last9_genai"):
        install(instrument_openai=False, set_global=False)
    assert os.environ.get("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT") == "SPAN_AND_EVENT"
    assert any(
        "SPAN_AND_EVENT" in record.message and '"true"' in record.message
        for record in caplog.records
    )


def test_install_respects_capture_content_false(monkeypatch):
    monkeypatch.delenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", raising=False)
    install(instrument_openai=False, set_global=False, capture_content=False)
    assert os.environ.get("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT") is None


def test_install_forwards_span_processor_kwargs():
    from last9_genai import ModelPricing

    handle = install(
        instrument_openai=False,
        set_global=False,
        custom_pricing={"gpt-4o": ModelPricing(input=2.5, output=10.0)},
        enable_cost_tracking=False,
    )
    assert handle.span_processor.enable_cost_tracking is False
    assert handle.span_processor.custom_pricing is not None
    assert "gpt-4o" in handle.span_processor.custom_pricing


def test_install_shutdown_does_not_raise():
    handle = install(instrument_openai=False, set_global=False)
    handle.shutdown()


def test_instrument_openai_skipped_when_package_missing(monkeypatch, caplog):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "opentelemetry.instrumentation.openai_v2":
            raise ImportError("simulated")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    with caplog.at_level("WARNING", logger="last9_genai"):
        handle = install(instrument_openai=True, set_global=False)

    assert isinstance(handle, InstallHandle)
    # The failure must be actionable, not silent: log a warning and expose the
    # state on the handle.
    assert handle.openai_instrumented is False
    assert handle.openai_instrumentation_error is not None
    assert 'pip install "last9-genai[openai]"' in handle.openai_instrumentation_error
    assert any("OpenAI instrumentation not enabled" in record.message for record in caplog.records)


def test_instrument_openai_warns_on_incompatible_util_genai(monkeypatch, caplog):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "opentelemetry.instrumentation.openai_v2":
            raise ModuleNotFoundError("No module named 'opentelemetry.util.genai.instruments'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    with caplog.at_level("WARNING", logger="last9_genai"):
        handle = install(instrument_openai=True, set_global=False)

    error = handle.openai_instrumentation_error or ""
    assert "opentelemetry-util-genai>=1.1b0,<1.2b0" in error
    assert any(
        "opentelemetry.util.genai.instruments" in record.message for record in caplog.records
    )


def test_instrument_openai_passes_providers_to_instrumentor(monkeypatch):
    """The instrumentor must use install()'s providers, not the OTel globals,
    so it works with set_global=False and keeps the bridge's logger provider."""
    import sys
    import types

    recorded = {}

    class FakeInstrumentor:
        def __init__(self):
            self._is_instrumented_by_opentelemetry = False

        @property
        def is_instrumented_by_opentelemetry(self):
            return self._is_instrumented_by_opentelemetry

        def instrument(self, **kwargs):
            recorded.update(kwargs)
            self._is_instrumented_by_opentelemetry = True

    fake_module = types.ModuleType("opentelemetry.instrumentation.openai_v2")
    fake_module.OpenAIInstrumentor = FakeInstrumentor
    monkeypatch.setitem(sys.modules, "opentelemetry.instrumentation.openai_v2", fake_module)

    handle = install(instrument_openai=True, set_global=False)

    assert handle.openai_instrumented is True
    assert handle.openai_instrumentation_error is None
    assert recorded["tracer_provider"] is handle.tracer_provider
    assert recorded["logger_provider"] is handle.logger_provider


def test_install_reports_admission_failure(monkeypatch, caplog):
    """instrument() can return without attaching (OTel dependency-conflict
    admission check); install() must not report that as success."""
    import sys
    import types

    class RefusingInstrumentor:
        def __init__(self):
            self._is_instrumented_by_opentelemetry = False

        @property
        def is_instrumented_by_opentelemetry(self):
            return self._is_instrumented_by_opentelemetry

        def instrument(self, **kwargs):
            # Simulates BaseInstrumentor's dependency-conflict path: returns
            # without installing anything.
            pass

    fake_module = types.ModuleType("opentelemetry.instrumentation.openai_v2")
    fake_module.OpenAIInstrumentor = RefusingInstrumentor
    monkeypatch.setitem(sys.modules, "opentelemetry.instrumentation.openai_v2", fake_module)

    with caplog.at_level("WARNING", logger="last9_genai"):
        handle = install(instrument_openai=True, set_global=False)

    assert handle.openai_instrumented is False
    error = handle.openai_instrumentation_error or ""
    assert "not attached" in error
    assert "dependency conflict" in error
    assert any("OpenAI instrumentation not attached" in record.message for record in caplog.records)


def test_install_without_openai_instrumentation_reports_not_instrumented():
    handle = install(instrument_openai=False, set_global=False)
    assert handle.openai_instrumented is False
    assert handle.openai_instrumentation_error is None
