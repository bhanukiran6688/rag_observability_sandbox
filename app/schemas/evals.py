from typing import Any
from datetime import datetime
from pydantic import BaseModel, Field

from app.schemas.metrics import RequestMetrics


class EvalQuestion(BaseModel):
    question_id: str = Field(..., description="Stable evaluation question identifier.")
    question: str = Field(..., description="Evaluation query text.")
    relevant_chunks: list[str] = Field(
        default_factory=list,
        description="Gold relevant chunk ids for retrieval evaluation.",
    )
    relevant_docs: list[str] = Field(
        default_factory=list,
        description="Gold relevant document ids.",
    )
    query_type: str = Field(..., description="Query type such as factual or multihop.")
    difficulty: str = Field(..., description="Difficulty label.")
    expected_answer: str = Field(..., description="Reference expected answer.")


class EvalRunConfig(BaseModel):
    run_name: str = Field(..., description="Human-readable evaluation run name.")
    corpus_folders: list[str] = Field(
        default_factory=lambda: ["clean"],
        description="Corpus folders included in this run.",
    )
    top_k: int = Field(default=5, ge=1, description="Top-k used in retrieval.")
    max_context_chunks: int = Field(
        default=4,
        ge=1,
        description="Maximum context chunks used in this run.",
    )
    enable_reranking: bool = Field(
        default=False,
        description="Whether reranking was enabled.",
    )
    failure_toggles: dict[str, Any] = Field(
        default_factory=dict,
        description="Failure injection toggles applied to the run.",
    )


class EvalQuestionResult(BaseModel):
    question_id: str = Field(..., description="Evaluation question identifier.")
    request_id: str = Field(..., description="Request trace identifier for this run.")
    answer: str = Field(..., description="Generated answer.")
    expected_answer: str = Field(..., description="Reference answer.")
    retrieved_chunk_ids: list[str] = Field(
        default_factory=list,
        description="Retrieved chunk ids for the question.",
    )
    selected_context_chunk_ids: list[str] = Field(
        default_factory=list,
        description="Selected chunk ids used in final context.",
    )
    metrics: RequestMetrics = Field(..., description="Computed metrics for this question.")
    query_type: str = Field(..., description="Query type label for slicing.")
    difficulty: str = Field(..., description="Difficulty label for slicing.")
    corpus_folders: list[str] = Field(
        default_factory=list,
        description="Corpus folders used for the question run.",
    )
    error_message: str | None = Field(
        default=None,
        description="Failure information if the evaluation item errored.",
    )


class EvalAggregateMetrics(BaseModel):
    total_questions: int = Field(default=0, ge=0, description="Number of evaluated questions.")
    avg_recall_at_k: float = Field(default=0.0, ge=0.0, le=1.0)
    avg_precision_at_k: float = Field(default=0.0, ge=0.0, le=1.0)
    avg_mrr: float = Field(default=0.0, ge=0.0, le=1.0)
    avg_context_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    avg_faithfulness: float | None = Field(default=None, ge=0.0, le=1.0)
    avg_answer_relevance: float | None = Field(default=None, ge=0.0, le=1.0)
    avg_completeness: float | None = Field(default=None, ge=0.0, le=1.0)
    avg_latency_ms: float = Field(default=0.0, ge=0.0)
    total_estimated_cost: float = Field(default=0.0, ge=0.0)


class EvalRunResult(BaseModel):
    run_id: str = Field(..., description="Unique evaluation run identifier.")
    created_at: datetime = Field(..., description="UTC timestamp of run creation.")
    config: EvalRunConfig = Field(..., description="Configuration used for the run.")
    aggregate_metrics: EvalAggregateMetrics = Field(..., description="Run-level aggregate metrics.")
    results: list[EvalQuestionResult] = Field(
        default_factory=list,
        description="Per-question evaluation results.",
    )
    