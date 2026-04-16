from pydantic import BaseModel, Field


class RetrievalMetrics(BaseModel):
    recall_at_k: float = Field(default=0.0, ge=0.0, le=1.0, description="Recall@K.")
    precision_at_k: float = Field(default=0.0, ge=0.0, le=1.0, description="Precision@K.")
    mrr: float = Field(default=0.0, ge=0.0, le=1.0, description="Mean Reciprocal Rank for a single query.")
    context_coverage: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="How much selected context covers gold relevant chunks.",
    )


class AnswerQualityMetrics(BaseModel):
    faithfulness: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Faithfulness score from judge or heuristic.",
    )
    answer_relevance: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Answer relevance score.",
    )
    completeness: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Answer completeness score.",
    )


class RuntimeMetrics(BaseModel):
    latency_ms: float = Field(default=0.0, ge=0.0, description="End-to-end latency.")
    input_tokens: int = Field(default=0, ge=0, description="Input token count.")
    output_tokens: int = Field(default=0, ge=0, description="Output token count.")
    total_tokens: int = Field(default=0, ge=0, description="Total token count.")
    estimated_cost: float = Field(default=0.0, ge=0.0, description="Estimated request cost.")


class RequestMetrics(BaseModel):
    request_id: str = Field(..., description="Request identifier.")
    retrieval: RetrievalMetrics = Field(default_factory=RetrievalMetrics)
    answer_quality: AnswerQualityMetrics = Field(default_factory=AnswerQualityMetrics)
    runtime: RuntimeMetrics = Field(default_factory=RuntimeMetrics)
    