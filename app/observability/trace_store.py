

from pathlib import Path

from app.schemas.trace import TraceRecord
from app.utils.jsonl_store import JsonlStore


class TraceStore:
    def __init__(self, trace_dir: Path) -> None:
        self.store = JsonlStore(trace_dir / "traces.jsonl")

    def append(self, trace_record: TraceRecord) -> None:
        self.store.append(trace_record)

    def read_all(self) -> list[dict]:
        return self.store.read_all()
    