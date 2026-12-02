"""OpenTelemetry tracing, enabled when OTEL_EXPORTER_OTLP_ENDPOINT is set (Jaeger, Tempo, Honeycomb...).

Every request gets a trace; the RAG pipeline adds child spans (``rag.retrieve``, ``rag.generate``)
with attributes such as hit counts and model, so slow answers can be attributed to search or LLM.
"""

import os


def setup_tracing() -> None:
    from opentelemetry import trace
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.instrumentation.django import DjangoInstrumentor
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": os.environ.get("OTEL_SERVICE_NAME", "sanad")}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    DjangoInstrumentor().instrument()
