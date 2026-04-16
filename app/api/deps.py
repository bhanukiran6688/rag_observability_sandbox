

from functools import lru_cache

from app.config import Settings, get_settings
from app.observability.cost_estimator import CostEstimator
from app.observability.metrics_tracker import MetricsTracker
from app.observability.token_usage import TokenUsageEstimator
from app.observability.trace_store import TraceStore
from app.rag.pipeline import RagPipeline


@lru_cache(maxsize=1)
def get_app_settings() -> Settings:
    return get_settings()


@lru_cache(maxsize=1)
def get_trace_store() -> TraceStore:
    settings = get_app_settings()
    return TraceStore(trace_dir=settings.TRACE_DIR)


@lru_cache(maxsize=1)
def get_token_usage_estimator() -> TokenUsageEstimator:
    return TokenUsageEstimator()


@lru_cache(maxsize=1)
def get_cost_estimator() -> CostEstimator:
    return CostEstimator()


@lru_cache(maxsize=1)
def get_metrics_tracker() -> MetricsTracker:
    return MetricsTracker()


@lru_cache(maxsize=1)
def get_rag_pipeline() -> RagPipeline:
    settings = get_app_settings()
    return RagPipeline(
        settings=settings,
        trace_store=get_trace_store(),
        token_usage_estimator=get_token_usage_estimator(),
        cost_estimator=get_cost_estimator(),
        metrics_tracker=get_metrics_tracker()
    )
