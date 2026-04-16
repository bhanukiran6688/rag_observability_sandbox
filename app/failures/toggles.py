from pydantic import BaseModel, Field


class RetrievalFailureToggles(BaseModel):
    reduce_top_k_to: int | None = Field(
        default=None,
        ge=1,
        description="Override top_k with a smaller value.",
    )
    drop_top_result: bool = Field(
        default=False,
        description="Drop the highest-ranked retrieved result.",
    )
    apply_wrong_metadata_filter: bool = Field(
        default=False,
        description="Apply an intentionally incorrect metadata filter.",
    )
    disable_reranking: bool = Field(
        default=False,
        description="Disable reranking even if enabled in the request.",
    )


class ContextFailureToggles(BaseModel):
    limit_max_context_chunks_to: int | None = Field(
        default=None,
        ge=1,
        description="Override the maximum number of selected context chunks.",
    )
    shuffle_chunk_order: bool = Field(
        default=False,
        description="Shuffle selected chunk order before prompt construction.",
    )
    allow_duplicates: bool = Field(
        default=False,
        description="Allow duplicate chunks in final context.",
    )
    truncate_context_to_chars: int | None = Field(
        default=None,
        ge=1,
        description="Truncate each context chunk aggressively.",
    )


class PromptFailureToggles(BaseModel):
    remove_grounding_instruction: bool = Field(default=False)
    remove_abstain_instruction: bool = Field(default=False)
    weaken_prompt_quality: bool = Field(default=False)


class GenerationFailureToggles(BaseModel):
    raise_temperature_to: float | None = Field(default=None, ge=0.0, le=2.0)
    reduce_max_tokens_to: int | None = Field(default=None, ge=1)


class DataModeToggles(BaseModel):
    include_conflicting_docs: bool = Field(default=False)
    include_noisy_docs: bool = Field(default=False)
    include_partial_docs: bool = Field(default=False)
    include_duplicates: bool = Field(default=False)


class FailureToggles(BaseModel):
    retrieval: RetrievalFailureToggles = Field(default_factory=RetrievalFailureToggles)
    context: ContextFailureToggles = Field(default_factory=ContextFailureToggles)
    prompt: PromptFailureToggles = Field(default_factory=PromptFailureToggles)
    generation: GenerationFailureToggles = Field(default_factory=GenerationFailureToggles)
    data: DataModeToggles = Field(default_factory=DataModeToggles)

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "FailureToggles":
        return cls.model_validate(payload or {})
