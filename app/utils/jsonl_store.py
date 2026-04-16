import json
from pathlib import Path
from typing import Any
from pydantic import BaseModel

from app.utils.file_io import ensure_directory


class JsonlStore:
    def __init__(self, file_path: Path) -> None:
        self.file_path = file_path
        ensure_directory(self.file_path.parent)

    def append(self, record: dict[str, Any] | BaseModel) -> None:
        serialized = self._serialize_record(record)
        with self.file_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(serialized, ensure_ascii=False) + "\n")

    def read_all(self) -> list[dict[str, Any]]:
        if not self.file_path.exists():
            return []

        records: list[dict[str, Any]] = []
        with self.file_path.open("r", encoding="utf-8") as file:
            for line in file:
                stripped = line.strip()
                if not stripped:
                    continue
                records.append(json.loads(stripped))
        return records

    def exists(self) -> bool:
        return self.file_path.exists()

    @staticmethod
    def _serialize_record(record: dict[str, Any] | BaseModel) -> dict[str, Any]:
        if isinstance(record, BaseModel):
            return record.model_dump(mode="json")
        return record
    