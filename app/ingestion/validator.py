

from typing import Any

from pydantic import BaseModel, Field, field_validator


class IngestedChunk(BaseModel):
    chunk_id: str = Field(..., description="Unique chunk identifier.")
    doc_id: str = Field(..., description="Parent document identifier.")
    title: str = Field(..., description="Document title.")
    section: str = Field(..., description="Section name within the document.")
    domain: str = Field(..., description="Business or topical domain.")
    version: str = Field(..., description="Version label for the chunk source.")
    last_updated: str = Field(..., description="Source update date as provided in dataset.")
    source_file: str = Field(..., description="Original JSON source filename.")
    tags: list[str] = Field(default_factory=list, description="Tags for filtering and analysis.")
    content: str = Field(..., min_length=1, description="Chunk content text.")

    @field_validator(
        "chunk_id",
        "doc_id",
        "title",
        "section",
        "domain",
        "version",
        "last_updated",
        "source_file",
        "content",
    )
    @classmethod
    def _must_not_be_blank(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Field must not be blank.")
        return normalized

    @field_validator("tags", mode="before")
    @classmethod
    def _normalize_tags(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("tags must be a list of strings.")
        normalized_tags: list[str] = []
        for item in value:
            if not isinstance(item, str):
                raise ValueError("Each tag must be a string.")
            tag = item.strip()
            if tag:
                normalized_tags.append(tag)
        return normalized_tags


def validate_chunk_record(record: dict[str, Any]) -> IngestedChunk:
    return IngestedChunk.model_validate(record)
