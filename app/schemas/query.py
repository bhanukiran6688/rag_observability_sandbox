from typing import Any, Literal
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User query to run through the RAG pipeline.")
    top_k: int = Field(default=5, ge=1, le=50, description="Number of chunks to retrieve.")
    max_context_chunks: int = Field(
        default=4,
        ge=1,
        le=20,
        description="Maximum number of chunks to place into final context.",
    )
    corpus_folders: list[str] = Field(
        default_factory=lambda: ["clean"],
        description="Dataset folders to include, such as clean or clean+conflicting.",
    )
    enable_reranking: bool = Field(
        default=False,
        description="Whether the reranking hook should be used.",
    )
    metadata_filters: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional metadata filters applied during retrieval.",
    )
    failure_toggles: dict[str, Any] = Field(
        default_factory=dict,
        description="Config-driven failure injection toggles for the request.",
    )


class QueryDebugView(BaseModel):
    request_id: str = Field(..., description="Request identifier.")
    rewritten_query: str | None = Field(
        default=None,
        description="Rewritten query, if rewrite step is used.",
    )
    selected_context_chunk_ids: list[str] = Field(
        default_factory=list,
        description="Final selected chunk ids used in prompt context.",
    )
    prompt: str = Field(..., description="Final prompt sent to generate_text.")
    model_name: str = Field(..., description="Configured model used for generation.")


class QueryResponse(BaseModel):
    request_id: str = Field(..., description="Request identifier.")
    query: str = Field(..., description="Original raw query.")
    answer: str = Field(..., description="Final generated answer.")
    retrieved_chunk_ids: list[str] = Field(
        default_factory=list,
        description="Chunk ids returned by retrieval stage.",
    )
    selected_context_chunk_ids: list[str] = Field(
        default_factory=list,
        description="Chunk ids selected for final context.",
    )
    latency_ms: float = Field(..., ge=0, description="End-to-end request latency in milliseconds.")
    model_name: str = Field(..., description="Configured model used for generation.")
    status: Literal["success", "error"] = Field(
        default="success",
        description="Pipeline status for the request.",
    )
    debug: QueryDebugView | None = Field(
        default=None,
        description="Optional debug payload for observability and inspection.",
    )
    