from typing import Any
from datetime import datetime
from pydantic import BaseModel, Field


class StageLatency(BaseModel):
    stage_name: str = Field(..., description="Pipeline stage name.")
    latency_ms: float = Field(..., ge=0, description="Stage latency in milliseconds.")


class TokenUsage(BaseModel):
    input_tokens: int = Field(default=0, ge=0, description="Approximate prompt/input token count.")
    output_tokens: int = Field(default=0, ge=0, description="Approximate completion/output token count.")
    total_tokens: int = Field(default=0, ge=0, description="Total token count.")


class CostEstimate(BaseModel):
    input_cost: float = Field(default=0.0, ge=0, description="Estimated input token cost.")
    output_cost: float = Field(default=0.0, ge=0, description="Estimated output token cost.")
    total_cost: float = Field(default=0.0, ge=0, description="Estimated total request cost.")
    currency: str = Field(default="USD", description="Currency used for cost estimation.")


class RetrievedChunkTrace(BaseModel):
    chunk_id: str = Field(..., description="Retrieved chunk identifier.")
    doc_id: str = Field(..., description="Document identifier.")
    score: float = Field(..., description="Retriever score.")
    rank: int = Field(..., ge=1, description="Retriever rank.")
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Chunk metadata snapshot useful for debugging.",
    )


class RerankedChunkTrace(BaseModel):
    chunk_id: str = Field(..., description="Reranked chunk identifier.")
    original_rank: int = Field(..., ge=1, description="Original retrieval rank.")
    new_rank: int = Field(..., ge=1, description="Rank after reranking.")
    score: float = Field(..., description="Reranker score.")


class TraceFailureToggles(BaseModel):
    toggles: dict[str, Any] = Field(
        default_factory=dict,
        description="Failure injection toggles active for the request.",
    )


class TraceRecord(BaseModel):
    request_id: str = Field(..., description="Unique request identifier.")
    created_at: datetime = Field(..., description="UTC timestamp when trace was created.")
    raw_query: str = Field(..., description="Original user query.")
    rewritten_query: str | None = Field(
        default=None,
        description="Rewritten query if rewrite step was used.",
    )
    retrieved_chunks: list[RetrievedChunkTrace] = Field(
        default_factory=list,
        description="Retrieved chunks with scores and ranks.",
    )
    reranked_chunks: list[RerankedChunkTrace] = Field(
        default_factory=list,
        description="Reranked chunks if reranking was applied.",
    )
    selected_context_chunk_ids: list[str] = Field(
        default_factory=list,
        description="Chunk ids selected into final context.",
    )
    final_prompt: str = Field(..., description="Prompt sent to generate_text.")
    answer: str = Field(..., description="Final model answer.")
    model_name: str = Field(..., description="Configured model identifier.")
    token_usage: TokenUsage = Field(
        default_factory=TokenUsage,
        description="Token usage details for the request.",
    )
    cost_estimate: CostEstimate = Field(
        default_factory=CostEstimate,
        description="Estimated request cost.",
    )
    stage_latencies: list[StageLatency] = Field(
        default_factory=list,
        description="Per-stage latency measurements.",
    )
    total_latency_ms: float = Field(..., ge=0, description="Total end-to-end latency in milliseconds.")
    metadata_filters: dict[str, Any] = Field(
        default_factory=dict,
        description="Filters applied during retrieval.",
    )
    corpus_folders: list[str] = Field(
        default_factory=list,
        description="Corpus folders used for this run.",
    )
    failure_toggles: TraceFailureToggles = Field(
        default_factory=TraceFailureToggles,
        description="Failure injection settings used in the request.",
    )
    error_message: str | None = Field(
        default=None,
        description="Error details when request failed.",
    )
    