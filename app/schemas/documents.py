from typing import Any
from pydantic import BaseModel, Field


class DocumentMetadata(BaseModel):
    source: str = Field(..., description="Logical source identifier such as folder or file origin.")
    file_path: str = Field(..., description="Relative or absolute path to the source file.")
    file_name: str = Field(..., description="Original file name.")
    doc_id: str = Field(..., description="Stable document identifier.")
    tags: list[str] = Field(default_factory=list, description="Optional tags for grouping/filtering.")
    extra: dict[str, Any] = Field(default_factory=dict, description="Additional metadata.")


class DocumentRecord(BaseModel):
    doc_id: str = Field(..., description="Stable document identifier.")
    text: str = Field(..., description="Full document text.")
    metadata: DocumentMetadata


class ChunkMetadata(BaseModel):
    doc_id: str = Field(..., description="Parent document identifier.")
    chunk_id: str = Field(..., description="Stable chunk identifier.")
    chunk_index: int = Field(..., ge=0, description="Zero-based chunk index within document.")
    start_char: int = Field(..., ge=0, description="Start character offset in parent text.")
    end_char: int = Field(..., ge=0, description="End character offset in parent text.")
    source: str = Field(..., description="Logical source identifier.")
    file_path: str = Field(..., description="Original file path.")
    file_name: str = Field(..., description="Original file name.")
    extra: dict[str, Any] = Field(default_factory=dict, description="Additional metadata.")


class ChunkRecord(BaseModel):
    chunk_id: str = Field(..., description="Stable chunk identifier.")
    doc_id: str = Field(..., description="Parent document identifier.")
    text: str = Field(..., description="Chunk text.")
    metadata: ChunkMetadata


class RetrievedChunk(BaseModel):
    chunk_id: str = Field(..., description="Retrieved chunk identifier.")
    doc_id: str = Field(..., description="Parent document identifier.")
    text: str = Field(..., description="Retrieved chunk text.")
    score: float = Field(..., description="Retriever score or similarity value.")
    rank: int = Field(..., ge=1, description="1-based rank in retrieved results.")
    metadata: ChunkMetadata


class RetrievalResult(BaseModel):
    query: str = Field(..., description="Original retrieval query.")
    top_k: int = Field(..., ge=1, description="Requested top-k.")
    chunks: list[RetrievedChunk] = Field(default_factory=list, description="Ranked retrieved chunks.")
    