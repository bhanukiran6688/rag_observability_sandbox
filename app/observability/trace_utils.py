

from app.schemas.documents import RetrievedChunk
from app.schemas.trace import (
    CostEstimate,
    RetrievedChunkTrace,
    StageLatency,
    TokenUsage,
    TraceFailureToggles,
    TraceRecord
)
from app.config import utc_now


def build_common_attributes(
    *,
    request_id: str,
    query: str,
    model_name: str,
    llm_provider: str,
    top_k: int,
    max_context_chunks: int,
    reranking_enabled: bool,
) -> dict[str, object]:
    return {
        "rag.request_id": request_id,
        "rag.query": query,
        "rag.model_name": model_name,
        "rag.llm_provider": llm_provider,
        "rag.top_k": top_k,
        "rag.max_context_chunks": max_context_chunks,
        "rag.reranking_enabled": reranking_enabled,
    }


def build_retrieved_chunk_traces(
    chunks: list[RetrievedChunk],
) -> list[RetrievedChunkTrace]:
    return [
        RetrievedChunkTrace(
            chunk_id=chunk.chunk_id,
            doc_id=chunk.doc_id,
            score=chunk.score,
            rank=chunk.rank,
            metadata=chunk.metadata.model_dump(mode="json"),
        )
        for chunk in chunks
    ]


def build_trace_record(
    *,
    request_id: str,
    raw_query: str,
    retrieved_chunks: list[RetrievedChunk],
    selected_chunks: list[RetrievedChunk],
    final_prompt: str,
    answer: str,
    model_name: str,
    token_usage: TokenUsage,
    cost_estimate: CostEstimate,
    total_latency_ms: float,
    metadata_filters: dict[str, object],
    corpus_folders: list[str],
    failure_toggles: dict[str, object],
    stage_latencies: list[tuple[str, float]],
    error_message: str | None = None,
) -> TraceRecord:
    return TraceRecord(
        request_id=request_id,
        created_at=utc_now(),
        raw_query=raw_query,
        rewritten_query=None,
        retrieved_chunks=build_retrieved_chunk_traces(retrieved_chunks),
        reranked_chunks=[],
        selected_context_chunk_ids=[chunk.chunk_id for chunk in selected_chunks],
        final_prompt=final_prompt,
        answer=answer,
        model_name=model_name,
        token_usage=token_usage,
        cost_estimate=cost_estimate,
        stage_latencies=[
            StageLatency(stage_name=stage_name, latency_ms=latency_ms)
            for stage_name, latency_ms in stage_latencies
        ],
        total_latency_ms=total_latency_ms,
        metadata_filters=metadata_filters,
        corpus_folders=corpus_folders,
        failure_toggles=TraceFailureToggles(toggles=failure_toggles),
        error_message=error_message,
    )
