

from contextlib import contextmanager
from typing import Iterator

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

from app.config import Settings


def configure_tracing(settings: Settings) -> None:
    resource = Resource.create(
        {
            "service.name": settings.APP_NAME,
            "service.environment": settings.APP_ENV,
        }
    )

    provider = TracerProvider(resource=resource)
    provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    trace.set_tracer_provider(provider)


def get_tracer(name: str = "rag_observability_sandbox"):
    return trace.get_tracer(name)


@contextmanager
def start_stage_span(
    tracer_name: str,
    span_name: str,
    *,
    attributes: dict[str, object] | None = None,
) -> Iterator[object]:
    tracer = get_tracer(tracer_name)
    with tracer.start_as_current_span(span_name) as span:
        if attributes:
            for key, value in attributes.items():
                span.set_attribute(key, value)
        yield span
        