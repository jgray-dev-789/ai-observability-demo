"""OpenTelemetry setup.

Vendor-neutral: spans go to any OTLP/HTTP backend named by the standard
OTEL_EXPORTER_OTLP_ENDPOINT variable (Jaeger, Phoenix, Langfuse, Datadog Agent,
Honeycomb, Grafana, an OTel Collector...). With no endpoint set, spans print to
the console so the demo works with nothing else running.

The tracer provider must be registered BEFORE the Anthropic client is created,
because the SDK picks up the globally registered provider.
"""

from __future__ import annotations

import atexit
import os

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)

_provider: TracerProvider | None = None


def setup_tracing(service_name: str = "support-agent-demo") -> TracerProvider:
    global _provider
    if _provider is not None:
        return _provider

    resource = Resource.create(
        {
            "service.name": os.getenv("OTEL_SERVICE_NAME", service_name),
            "service.version": "0.1.0",
            "deployment.environment.name": os.getenv("DEMO_ENV", "demo"),
        }
    )
    provider = TracerProvider(resource=resource)

    if os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT") or os.getenv(
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"
    ):
        # Reads endpoint + headers (e.g. API keys for SaaS backends) from the
        # standard OTEL_EXPORTER_OTLP_* environment variables.
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    else:
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))

    trace.set_tracer_provider(provider)
    atexit.register(provider.shutdown)  # flush the last batch on exit
    _provider = provider
    return provider


def tracer() -> trace.Tracer:
    return trace.get_tracer("support-agent-demo")
