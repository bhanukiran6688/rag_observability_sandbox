

from pathlib import Path

from app.ingestion.validator import IngestedChunk, validate_chunk_record
from app.utils.file_io import list_json_files, read_json_file


class DatasetLoader:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir

    def load_chunks(self, folder_names: list[str]) -> list[IngestedChunk]:
        chunks: list[IngestedChunk] = []

        for folder_name in folder_names:
            folder_path = self.data_dir / folder_name
            if not folder_path.exists() or not folder_path.is_dir():
                continue

            for json_file in list_json_files(folder_path):
                loaded = read_json_file(json_file)
                file_chunks = self._load_json_payload(loaded, json_file.name)
                chunks.extend(file_chunks)

        return chunks

    def _load_json_payload(self, payload: object, file_name: str) -> list[IngestedChunk]:
        if isinstance(payload, dict):
            return [self._validate_single_record(payload, file_name)]

        if isinstance(payload, list):
            validated_chunks: list[IngestedChunk] = []
            for item in payload:
                if not isinstance(item, dict):
                    raise ValueError(f"Invalid record in {file_name}: each item must be a JSON object.")
                validated_chunks.append(self._validate_single_record(item, file_name))
            return validated_chunks

        raise ValueError(f"Unsupported JSON structure in {file_name}: expected object or array.")

    @staticmethod
    def _validate_single_record(record: dict[str, object], file_name: str) -> IngestedChunk:
        enriched_record = dict(record)
        if not enriched_record.get("source_file"):
            enriched_record["source_file"] = file_name
        return validate_chunk_record(enriched_record)
    