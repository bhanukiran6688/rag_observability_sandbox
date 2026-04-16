

from opentelemetry.metrics import get_meter

from app.schemas.trace import CostEstimate, TokenUsage


class MetricsTracker:
    def __init__(self, meter_name: str = "rag_observability_sandbox") -> None:
        meter = get_meter(meter_name)

        self.request_counter = meter.create_counter(
            name="rag_requests_total",
            description="Total RAG requests",
            unit="1",
        )
        self.error_counter = meter.create_counter(
            name="rag_request_errors_total",
            description="Total failed RAG requests",
            unit="1",
        )
        self.latency_histogram = meter.create_histogram(
            name="rag_request_latency_ms",
            description="End-to-end request latency in milliseconds",
            unit="ms",
        )
        self.input_tokens_histogram = meter.create_histogram(
            name="rag_input_tokens",
            description="Input token count",
            unit="1",
        )
        self.output_tokens_histogram = meter.create_histogram(
            name="rag_output_tokens",
            description="Output token count",
            unit="1",
        )
        self.total_tokens_histogram = meter.create_histogram(
            name="rag_total_tokens",
            description="Total token count",
            unit="1",
        )
        self.cost_histogram = meter.create_histogram(
            name="rag_estimated_cost_usd",
            description="Estimated request cost in USD",
            unit="usd",
        )

    def record_request(self, attributes: dict[str, object] | None = None) -> None:
        self.request_counter.add(1, attributes=attributes)

    def record_error(self, attributes: dict[str, object] | None = None) -> None:
        self.error_counter.add(1, attributes=attributes)

    def record_latency(
        self,
        latency_ms: float,
        attributes: dict[str, object] | None = None,
    ) -> None:
        self.latency_histogram.record(latency_ms, attributes=attributes)

    def record_token_usage(
        self,
        token_usage: TokenUsage,
        attributes: dict[str, object] | None = None,
    ) -> None:
        self.input_tokens_histogram.record(token_usage.input_tokens, attributes=attributes)
        self.output_tokens_histogram.record(token_usage.output_tokens, attributes=attributes)
        self.total_tokens_histogram.record(token_usage.total_tokens, attributes=attributes)

    def record_cost(
        self,
        cost_estimate: CostEstimate,
        attributes: dict[str, object] | None = None,
    ) -> None:
        self.cost_histogram.record(cost_estimate.total_cost, attributes=attributes)
        