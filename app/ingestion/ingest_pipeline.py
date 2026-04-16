

from pathlib import Path

from pydantic import BaseModel, Field

from app.ingestion.chunk_store import ChunkStoreBuilder
from app.ingestion.loader import DatasetLoader
from app.schemas.documents import ChunkRecord, DocumentRecord


class IngestionResult(BaseModel):
    corpus_folders: list[str] = Field(
        default_factory=list,
        description="Dataset folders included in this ingestion run.",
    )
    chunk_count: int = Field(..., ge=0, description="Total number of chunk records.")
    document_count: int = Field(..., ge=0, description="Total number of document records.")
    chunk_records: list[ChunkRecord] = Field(
        default_factory=list,
        description="Validated and transformed chunk records.",
    )
    document_records: list[DocumentRecord] = Field(
        default_factory=list,
        description="Merged document records.",
    )


class IngestPipeline:
    def __init__(self, data_dir: Path) -> None:
        self.loader = DatasetLoader(data_dir=data_dir)
        self.chunk_store_builder = ChunkStoreBuilder()

    def run(self, folder_names: list[str]) -> IngestionResult:
        validated_chunks = self.loader.load_chunks(folder_names=folder_names)
        chunk_records = self.chunk_store_builder.build_chunk_records(validated_chunks)
        document_records = self.chunk_store_builder.build_document_records(validated_chunks)

        return IngestionResult(
            corpus_folders=folder_names,
            chunk_count=len(chunk_records),
            document_count=len(document_records),
            chunk_records=chunk_records,
            document_records=document_records,
        )
