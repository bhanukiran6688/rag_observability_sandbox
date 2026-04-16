from app.failures.toggles import FailureToggles
from app.schemas.documents import RetrievedChunk


class RetrievalFailureApplier:
    @staticmethod
    def adjust_top_k(requested_top_k: int, toggles: FailureToggles) -> int:
        override = toggles.retrieval.reduce_top_k_to
        if override is None:
            return requested_top_k
        return min(requested_top_k, override)

    @staticmethod
    def build_metadata_filters(base_filters: dict[str, object], toggles: FailureToggles) -> dict[str, object]:
        filters = dict(base_filters)

        if toggles.retrieval.apply_wrong_metadata_filter:
            filters["domain"] = "intentionally_wrong_domain"

        return filters

    @staticmethod
    def maybe_drop_top_result(chunks: list[RetrievedChunk], toggles: FailureToggles) -> list[RetrievedChunk]:
        if not toggles.retrieval.drop_top_result or not chunks:
            return chunks

        remaining = chunks[1:]

        return [
            RetrievedChunk(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                text=chunk.text,
                score=chunk.score,
                rank=index,
                metadata=chunk.metadata,
            )
            for index, chunk in enumerate(remaining, start=1)
        ]

    @staticmethod
    def should_disable_reranking(request_enable_reranking: bool, toggles: FailureToggles) -> bool:
        if toggles.retrieval.disable_reranking:
            return True
        return not request_enable_reranking
 