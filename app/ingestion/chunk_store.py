

from app.ingestion.validator import IngestedChunk
from app.schemas.documents import ChunkMetadata, ChunkRecord, DocumentMetadata, DocumentRecord


class ChunkStoreBuilder:
    @staticmethod
    def build_chunk_records(chunks: list[IngestedChunk]) -> list[ChunkRecord]:
        chunk_records: list[ChunkRecord] = []

        for index, chunk in enumerate(chunks):
            metadata = ChunkMetadata(
                doc_id=chunk.doc_id,
                chunk_id=chunk.chunk_id,
                chunk_index=index,
                start_char=0,
                end_char=len(chunk.content),
                source="dataset_json",
                file_path=chunk.source_file,
                file_name=chunk.source_file,
                extra={
                    "title": chunk.title,
                    "section": chunk.section,
                    "domain": chunk.domain,
                    "version": chunk.version,
                    "last_updated": chunk.last_updated,
                    "tags": chunk.tags,
                },
            )

            chunk_records.append(
                ChunkRecord(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    text=chunk.content,
                    metadata=metadata,
                )
            )

        return chunk_records

    @staticmethod
    def build_document_records(chunks: list[IngestedChunk]) -> list[DocumentRecord]:
        documents_by_id: dict[str, DocumentRecord] = {}

        for chunk in chunks:
            if chunk.doc_id in documents_by_id:
                existing = documents_by_id[chunk.doc_id]
                existing.text = f"{existing.text}\n\n{chunk.content}"
                continue

            metadata = DocumentMetadata(
                source="dataset_json",
                file_path=chunk.source_file,
                file_name=chunk.source_file,
                doc_id=chunk.doc_id,
                tags=chunk.tags,
                extra={
                    "title": chunk.title,
                    "domain": chunk.domain,
                    "version": chunk.version,
                    "last_updated": chunk.last_updated,
                },
            )

            documents_by_id[chunk.doc_id] = DocumentRecord(
                doc_id=chunk.doc_id,
                text=chunk.content,
                metadata=metadata,
            )

        return list(documents_by_id.values())
    