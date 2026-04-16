import re

from app.schemas.documents import RetrievedChunk


_WORD_PATTERN = re.compile(r"\b\w+\b")


class SimpleReranker:
    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        enabled: bool = True,
    ) -> list[RetrievedChunk]:
        if not enabled or not chunks:
            return chunks

        query_terms = self._tokenize(query)
        scored_chunks: list[tuple[float, RetrievedChunk]] = []

        for chunk in chunks:
            overlap_score = self._overlap_score(query_terms, chunk.text)
            combined_score = overlap_score - chunk.score
            scored_chunks.append((combined_score, chunk))

        reranked_chunks = [
            chunk
            for _, chunk in sorted(scored_chunks, key=lambda item: item[0], reverse=True)
        ]

        return [
            RetrievedChunk(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                text=chunk.text,
                score=chunk.score,
                rank=index,
                metadata=chunk.metadata,
            )
            for index, chunk in enumerate(reranked_chunks, start=1)
        ]

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        return {token.lower() for token in _WORD_PATTERN.findall(text)}

    def _overlap_score(self, query_terms: set[str], text: str) -> float:
        chunk_terms = self._tokenize(text)
        if not query_terms or not chunk_terms:
            return 0.0
        return float(len(query_terms.intersection(chunk_terms)))
    