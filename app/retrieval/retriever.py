from app.config import Settings
from app.schemas.documents import ChunkRecord, RetrievedChunk
from app.schemas.documents import RetrievalResult
from app.retrieval.embeddings import EmbeddingClient
from app.retrieval.filters import filter_chunks
from app.retrieval.vector_store import FaissVectorStore


class Retriever:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.embedding_client = EmbeddingClient(settings=settings)
        self.vector_store = FaissVectorStore(index_dir=settings.FAISS_INDEX_DIR)

    def index_chunks(self, chunk_records: list[ChunkRecord]) -> None:
        filtered_chunk_records = filter_chunks(chunk_records, {})
        embeddings = self.embedding_client.embed_texts(
            [chunk.text for chunk in filtered_chunk_records]
        )
        self.vector_store.build(
            chunk_records=filtered_chunk_records,
            embeddings=embeddings,
        )
        self.vector_store.save()

    def load_index(self) -> None:
        self.vector_store.load()

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        metadata_filters: dict[str, object] | None = None,
    ) -> RetrievalResult:
        if not self.vector_store.is_ready():
            self.load_index()

        requested_top_k = top_k or self.settings.DEFAULT_TOP_K
        query_embedding = self.embedding_client.embed_query(query)
        raw_results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=max(requested_top_k * 3, requested_top_k),
        )

        filtered_results = self._apply_result_filters(
            results=raw_results,
            metadata_filters=metadata_filters or {},
            requested_top_k=requested_top_k,
        )

        return RetrievalResult(
            query=query,
            top_k=requested_top_k,
            chunks=filtered_results,
        )

    def _apply_result_filters(
        self,
        results: list[RetrievedChunk],
        metadata_filters: dict[str, object],
        requested_top_k: int,
    ) -> list[RetrievedChunk]:
        accepted_results: list[RetrievedChunk] = []

        for result in results:
            chunk_record = ChunkRecord(
                chunk_id=result.chunk_id,
                doc_id=result.doc_id,
                text=result.text,
                metadata=result.metadata,
            )

            if metadata_filters and not filter_chunks([chunk_record], metadata_filters):
                continue

            if result.score < self.settings.RETRIEVAL_SCORE_THRESHOLD:
                continue

            accepted_results.append(result)

            if len(accepted_results) >= requested_top_k:
                break

        return [
            RetrievedChunk(
                chunk_id=result.chunk_id,
                doc_id=result.doc_id,
                text=result.text,
                score=result.score,
                rank=index,
                metadata=result.metadata,
            )
            for index, result in enumerate(accepted_results, start=1)
        ]
    