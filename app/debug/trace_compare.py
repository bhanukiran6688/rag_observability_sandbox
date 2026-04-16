

from pathlib import Path
from typing import Any

from app.debug.trace_inspector import TraceInspector


class TraceComparator:
    def __init__(self, trace_dir: Path) -> None:
        self.inspector = TraceInspector(trace_dir=trace_dir)

    def compare(
        self,
        left_request_id: str,
        right_request_id: str,
    ) -> dict[str, Any] | None:
        left = self.inspector.get_trace_by_request_id(left_request_id)
        right = self.inspector.get_trace_by_request_id(right_request_id)

        if left is None or right is None:
            return None

        return {
            "left_request_id": left_request_id,
            "right_request_id": right_request_id,
            "raw_query_changed": left.get("raw_query") != right.get("raw_query"),
            "model_changed": left.get("model_name") != right.get("model_name"),
            "retrieved_chunk_ids_left": [
                chunk.get("chunk_id") for chunk in left.get("retrieved_chunks", [])
            ],
            "retrieved_chunk_ids_right": [
                chunk.get("chunk_id") for chunk in right.get("retrieved_chunks", [])
            ],
            "selected_context_left": left.get("selected_context_chunk_ids", []),
            "selected_context_right": right.get("selected_context_chunk_ids", []),
            "prompt_left": left.get("final_prompt"),
            "prompt_right": right.get("final_prompt"),
            "answer_left": left.get("answer"),
            "answer_right": right.get("answer"),
            "latency_ms_left": left.get("total_latency_ms"),
            "latency_ms_right": right.get("total_latency_ms"),
            "error_left": left.get("error_message"),
            "error_right": right.get("error_message")
        }
    