

from dataclasses import dataclass

from app.failures.toggles import FailureToggles


@dataclass(frozen=True)
class ContextFailureConfig:
    max_context_chunks: int
    allow_duplicates: bool
    shuffle_chunk_order: bool
    truncate_each_chunk_to_chars: int | None


class ContextFailureApplier:
    @staticmethod
    def build_config(requested_max_context_chunks: int, toggles: FailureToggles) -> ContextFailureConfig:
        max_context_chunks = requested_max_context_chunks
        if toggles.context.limit_max_context_chunks_to is not None:
            max_context_chunks = min(
                requested_max_context_chunks,
                toggles.context.limit_max_context_chunks_to,
            )

        return ContextFailureConfig(
            max_context_chunks=max_context_chunks,
            allow_duplicates=toggles.context.allow_duplicates,
            shuffle_chunk_order=toggles.context.shuffle_chunk_order,
            truncate_each_chunk_to_chars=toggles.context.truncate_context_to_chars,
        )
    