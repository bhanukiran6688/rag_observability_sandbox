

import random

from app.schemas.documents import RetrievedChunk


class ContextBuilder:
    def build(
        self,
        chunks: list[RetrievedChunk],
        max_context_chunks: int,
        allow_duplicates: bool = False,
        shuffle_chunks: bool = False,
        truncate_each_chunk_to_chars: int | None = None,
    ) -> list[RetrievedChunk]:
        if max_context_chunks < 1:
            return []

        working_chunks = list(chunks)

        if not allow_duplicates:
            working_chunks = self._deduplicate_chunks(working_chunks)

        if shuffle_chunks:
            random.shuffle(working_chunks)

        selected_chunks = working_chunks[:max_context_chunks]

        if truncate_each_chunk_to_chars is not None and truncate_each_chunk_to_chars > 0:
            selected_chunks = [
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    text=chunk.text[:truncate_each_chunk_to_chars].strip(),
                    score=chunk.score,
                    rank=chunk.rank,
                    metadata=chunk.metadata,
                )
                for chunk in selected_chunks
            ]

        return selected_chunks

    @staticmethod
    def _deduplicate_chunks(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        seen_chunk_ids: set[str] = set()
        deduplicated_chunks: list[RetrievedChunk] = []

        for chunk in chunks:
            if chunk.chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk.chunk_id)
            deduplicated_chunks.append(chunk)

        return deduplicated_chunks

    @staticmethod
    def render_context(chunks: list[RetrievedChunk]) -> str:
        sections: list[str] = []

        for index, chunk in enumerate(chunks, start=1):
            title = str(chunk.metadata.extra.get("title", "Untitled"))
            section = str(chunk.metadata.extra.get("section", "Unknown"))
            source = chunk.metadata.file_name

            sections.append(
                "\n".join(
                    [
                        f"[Context Chunk {index}]",
                        f"chunk_id: {chunk.chunk_id}",
                        f"doc_id: {chunk.doc_id}",
                        f"title: {title}",
                        f"section: {section}",
                        f"source_file: {source}",
                        "content:",
                        chunk.text,
                    ]
                )
            )

        return "\n\n".join(sections)
