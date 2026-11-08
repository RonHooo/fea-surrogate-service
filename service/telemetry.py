"""Tracing (OpenTelemetry) and structured JSON logs.

OTEL_EXPORTER=gcp sends spans to Cloud Trace, =console prints them, anything else keeps them in
process only (the stage timings are still measured). On Cloud Run, JSON lines on stdout become
structured log entries; the trace field links a log line to its trace.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from contextlib import contextmanager

from opentelemetry import trace

_tracer = trace.get_tracer("fea-surrogate-service")
PROJECT = os.environ.get("GOOGLE_CLOUD_PROJECT", "")


def setup_tracing() -> str:
    exporter = os.environ.get("OTEL_EXPORTER", "none")
    if exporter not in ("gcp", "console"):
        return "none"
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
    provider = TracerProvider(resource=Resource.create({"service.name": os.environ.get("K_SERVICE", "fea-surrogate")}))
    if exporter == "gcp":
        from opentelemetry.exporter.cloud_trace import CloudTraceSpanExporter
        from opentelemetry.propagate import set_global_textmap
        from opentelemetry.propagators.cloud_trace_propagator import CloudTraceFormatPropagator
        provider.add_span_processor(BatchSpanProcessor(CloudTraceSpanExporter()))
        set_global_textmap(CloudTraceFormatPropagator())     # join the trace Cloud Run starts
    else:
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    trace.set_tracer_provider(provider)
    return exporter


def tracer():
    return trace.get_tracer("fea-surrogate-service")


@contextmanager
def stage(name: str, timing: dict, **attrs):
    """Span named `name`; its wall time in ms is written to timing[name]."""
    t0 = time.perf_counter()
    with tracer().start_as_current_span(name) as span:
        for k, v in attrs.items():
            span.set_attribute(k, v)
        try:
            yield span
        finally:
            timing[name] = 1000.0 * (time.perf_counter() - t0)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        d = dict(severity=record.levelname, message=record.getMessage(), logger=record.name)
        d.update(getattr(record, "fields", {}))
        ctx = trace.get_current_span().get_span_context()
        if ctx.is_valid and PROJECT:
            d["logging.googleapis.com/trace"] = f"projects/{PROJECT}/traces/{ctx.trace_id:032x}"
            d["logging.googleapis.com/spanId"] = f"{ctx.span_id:016x}"
        return json.dumps(d, default=str)


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    log = logging.getLogger("service")
    if not log.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(JsonFormatter())
        log.addHandler(h)
        log.setLevel(level)
        log.propagate = False
    return log


def log_event(log: logging.Logger, message: str, **fields) -> None:
    log.info(message, extra={"fields": fields})
