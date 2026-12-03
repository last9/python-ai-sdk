"""
One-call setup helper that wires up the full Last9 GenAI observability stack.

Collapses the six-line boilerplate (TracerProvider + Last9SpanProcessor +
LoggerProvider + Last9LogToSpanProcessor + capture-content env var +
OpenAI instrumentation) into a single ``install()`` call.
"""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass, field
from typing import Optional

from opentelemetry import _logs, trace
from opentelemetry.sdk._logs import LoggerProvider
from opentelemetry.sdk.trace import TracerProvider

from .log_processor import Last9LogToSpanProcessor
from .processor import Last9SpanProcessor

_logger = logging.getLogger("last9_genai")

# The util-genai TelemetryHandler used by opentelemetry-instrumentation-openai-v2
# >= 2.4b0 parses this variable as a ContentCapturingMode enum name
# (NO_CONTENT / SPAN_ONLY / EVENT_ONLY / SPAN_AND_EVENT); the legacy "true" is
# rejected with a warning and content capture silently stays off. SPAN_AND_EVENT
# captures message content on spans (gen_ai.input.messages / gen_ai.output.messages)
# and as events (gen_ai.client.inference.operation.details, gen_ai.choice), which
# is what Last9LogToSpanProcessor and the Last9 LLM dashboard consume.
CAPTURE_CONTENT_MODE_SPAN_AND_EVENT = "SPAN_AND_EVENT"

_OPENAI_INSTRUMENTATION_PACKAGE = "opentelemetry-instrumentation-openai-v2"

# OpenAIInstrumentor is a process-wide singleton and BaseInstrumentor's
# check-then-wrap is unsynchronized: concurrent install() calls could both see
# it unattached, both report success and route each request to both handles.
_openai_attach_lock = threading.Lock()

_INSTRUMENTATION_HINT = (
    "Install the OpenAI instrumentation extra: "
    'pip install "last9-genai[openai]" '
    f"(needs {_OPENAI_INSTRUMENTATION_PACKAGE} with a compatible "
    "opentelemetry-util-genai, openai, and httpx). "
    "Until then OpenAI calls run without Last9 GenAI spans."
)


@dataclass
class InstallHandle:
    """Handles returned by :func:`install` so callers can flush or tear down."""

    tracer_provider: TracerProvider
    logger_provider: LoggerProvider
    span_processor: Last9SpanProcessor
    log_processor: Last9LogToSpanProcessor
    openai_instrumented: bool = False
    openai_instrumentation_error: Optional[str] = field(default=None)

    def shutdown(self) -> None:
        self.tracer_provider.shutdown()
        self.logger_provider.shutdown()


def install(
    *,
    tracer_provider: Optional[TracerProvider] = None,
    logger_provider: Optional[LoggerProvider] = None,
    instrument_openai: bool = True,
    capture_content: bool = True,
    set_global: bool = True,
    **span_processor_kwargs,
) -> InstallHandle:
    """Wire up Last9 GenAI observability in one call.

    Args:
        tracer_provider: Existing provider to enrich. A new one is created if
            omitted and, when ``set_global`` is true, registered as the global
            tracer provider.
        logger_provider: Existing logger provider to attach the log-to-span
            bridge to. A new one is created if omitted and, when ``set_global``
            is true, registered as the global logger provider.
        instrument_openai: If true and ``opentelemetry-instrumentation-openai-v2``
            is importable, call ``OpenAIInstrumentor().instrument()`` with this
            handle's tracer and logger providers so message / completion / tool-call
            events flow through the bridge. When the instrumentor cannot be imported
            a warning is logged (see ``handle.openai_instrumentation_error``) and
            the app keeps running without GenAI spans.
        capture_content: If true, sets
            ``OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=SPAN_AND_EVENT``
            so the OTel GenAI instrumentations emit message bodies (required for the
            bridge to have something to promote). A value already present in the
            environment is preserved — passing ``capture_content=False`` keeps an
            existing environment policy rather than force-disabling capture —
            except the legacy ``true`` which the current util-genai handler
            rejects: it is upgraded to ``SPAN_AND_EVENT``.
        set_global: Register the freshly created provider(s) as OTel globals.
            Pass ``False`` when you manage providers yourself or when running
            tests in parallel.
        **span_processor_kwargs: Extra kwargs forwarded to
            :class:`Last9SpanProcessor` (``custom_pricing``,
            ``enable_cost_tracking``, ``workflow_tracker``).

        Returns:
            An :class:`InstallHandle` exposing both providers and both Last9
            processors so callers can add exporters or call ``shutdown()``.
            When ``instrument_openai`` is true, ``openai_instrumented`` reports
            whether the OpenAI instrumentor actually attached, and
            ``openai_instrumentation_error`` holds the diagnostic when it did not.

    Example:
        ```python
        from last9_genai import install

        handle = install()
        # add OTLP exporter
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
            OTLPSpanExporter,
        )
        handle.tracer_provider.add_span_processor(
            BatchSpanProcessor(OTLPSpanExporter())
        )
        ```
    """
    if capture_content:
        current = os.environ.get("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT")
        if current is None:
            os.environ["OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"] = (
                CAPTURE_CONTENT_MODE_SPAN_AND_EVENT
            )
        elif current.strip().lower() == "true":
            # The documented legacy value is rejected by the util-genai
            # handler that openai-v2 >= 2.4b0 emits through, leaving content
            # capture silently off. Upgrade it to the equivalent valid mode.
            os.environ["OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"] = (
                CAPTURE_CONTENT_MODE_SPAN_AND_EVENT
            )
            _logger.info(
                "Upgraded OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT from "
                '"true" to "SPAN_AND_EVENT": the util-genai handler used by '
                'opentelemetry-instrumentation-openai-v2 rejects "true" and '
                "defaults to NO_CONTENT."
            )
        # Any other explicit value is the caller's choice and is left untouched.

    tp_created = False
    if tracer_provider is None:
        tracer_provider = TracerProvider()
        tp_created = True

    lp_created = False
    if logger_provider is None:
        logger_provider = LoggerProvider()
        lp_created = True

    log_bridge = Last9LogToSpanProcessor()
    logger_provider.add_log_record_processor(log_bridge)

    span_processor = Last9SpanProcessor(log_processor=log_bridge, **span_processor_kwargs)
    tracer_provider.add_span_processor(span_processor)

    if set_global:
        if tp_created:
            trace.set_tracer_provider(tracer_provider)
        if lp_created:
            _logs.set_logger_provider(logger_provider)

    instrumented = False
    instrumentation_error: Optional[str] = None
    if instrument_openai:
        instrumented, instrumentation_error = _maybe_instrument_openai(
            tracer_provider, logger_provider
        )

    return InstallHandle(
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
        span_processor=span_processor,
        log_processor=log_bridge,
        openai_instrumented=instrumented,
        openai_instrumentation_error=instrumentation_error,
    )


def _maybe_instrument_openai(
    tracer_provider: TracerProvider, logger_provider: LoggerProvider
) -> tuple[bool, Optional[str]]:
    """Call OpenAIInstrumentor().instrument() when the package is installed.

    Returns ``(instrumented, error)``. When the instrumentor cannot be imported,
    logs an actionable warning instead of failing the app: the most common cause
    is a missing or mutually incompatible instrumentation dependency, and every
    OpenAI call then runs without GenAI spans.
    """
    try:
        from opentelemetry.instrumentation.openai_v2 import OpenAIInstrumentor
    except ImportError as exc:
        hint = _INSTRUMENTATION_HINT
        if "opentelemetry.util.genai.instruments" in str(exc):
            # opentelemetry-instrumentation-openai-v2 2.4b0 imports
            # opentelemetry.util.genai.instruments, which
            # opentelemetry-util-genai 1.2b0/1.3b0 renamed to a private module;
            # a resolver picking one of those versions breaks the import.
            hint = (
                "opentelemetry-instrumentation-openai-v2 needs "
                "opentelemetry-util-genai 1.1b0: pip install "
                '"opentelemetry-util-genai>=1.1b0,<1.2b0", or reinstall with '
                'pip install "last9-genai[openai]" which pins a compatible set. '
                "Until then OpenAI calls run without Last9 GenAI spans."
            )
        message = (
            "Last9 GenAI: OpenAI instrumentation not enabled — could not import "
            f"{_OPENAI_INSTRUMENTATION_PACKAGE} ({exc.__class__.__name__}: {exc}). " + hint
        )
        _logger.warning(message)
        return False, message

    with _openai_attach_lock:
        return _attach_openai_instrumentor(OpenAIInstrumentor(), tracer_provider, logger_provider)


def _attach_openai_instrumentor(
    instrumentor, tracer_provider: TracerProvider, logger_provider: LoggerProvider
) -> tuple[bool, Optional[str]]:
    """Attach ``instrumentor`` unless another handle already owns it.

    Callers must hold ``_openai_attach_lock``.
    """
    if instrumentor.is_instrumented_by_opentelemetry:
        # The OpenAI instrumentor is process-wide and does not expose the
        # providers it captured when it attached. Reusing it cannot establish
        # that telemetry will flow through this handle's providers, so do not
        # report this handle as successfully instrumented.
        message = (
            "Last9 GenAI: OpenAI instrumentation not attached to this handle — "
            "the process-wide OpenAI instrumentor is already attached to different "
            "providers (or its provider ownership cannot be verified). Reuse the "
            "original InstallHandle, or uninstrument OpenAI before installing with "
            "new providers."
        )
        _logger.warning(message)
        return False, message
    # Pass the providers explicitly: instrumentation must use the same
    # LoggerProvider the bridge is attached to, and must not depend on
    # install()'s providers having been registered as OTel globals.
    instrumentor.instrument(logger_provider=logger_provider, tracer_provider=tracer_provider)
    if not instrumentor.is_instrumented_by_opentelemetry:
        # BaseInstrumentor.instrument() can return without attaching: it skips
        # installation when its dependency-conflict check fails (it logs the
        # conflict itself through the opentelemetry logger).
        message = (
            "Last9 GenAI: OpenAI instrumentation not attached — "
            f"{_OPENAI_INSTRUMENTATION_PACKAGE}.instrument() completed without "
            "instrumenting, usually an instrumentation dependency conflict "
            "(opentelemetry-instrumentation logged the details). " + _INSTRUMENTATION_HINT
        )
        _logger.warning(message)
        return False, message
    return True, None
