

from pathlib import Path
from typing import Any

from app.observability.trace_store import TraceStore


class TraceInspector:
    def __init__(self, trace_dir: Path) -> None:
        self.trace_store = TraceStore(trace_dir=trace_dir)

    def get_trace_by_request_id(self, request_id: str) -> dict[str, Any] | None:
        for trace in self.trace_store.read_all():
            if trace.get("request_id") == request_id:
                return trace
        return None

    def summarize_trace(self, request_id: str) -> dict[str, Any] | None:
        trace = self.get_trace_by_request_id(request_id)
        if trace is None:
            return None

        retrieved_chunks = trace.get("retrieved_chunks", [])
        selected_chunk_ids = trace.get("selected_context_chunk_ids", [])

        return {
            "request_id": trace.get("request_id"),
            "raw_query": trace.get("raw_query"),
            "model_name": trace.get("model_name"),
            "answer": trace.get("answer"),
            "retrieved_chunk_count": len(retrieved_chunks),
            "selected_chunk_count": len(selected_chunk_ids),
            "selected_context_chunk_ids": selected_chunk_ids,
            "stage_latencies": trace.get("stage_latencies", []),
            "token_usage": trace.get("token_usage", {}),
            "cost_estimate": trace.get("cost_estimate", {}),
            "error_message": trace.get("error_message"),
        }

    def show_retrieved_vs_selected(self, request_id: str) -> dict[str, Any] | None:
        trace = self.get_trace_by_request_id(request_id)
        if trace is None:
            return None

        retrieved_chunks = trace.get("retrieved_chunks", [])
        selected_chunk_ids = set(trace.get("selected_context_chunk_ids", []))

        return {
            "request_id": request_id,
            "retrieved": [
                {
                    "chunk_id": chunk.get("chunk_id"),
                    "doc_id": chunk.get("doc_id"),
                    "rank": chunk.get("rank"),
                    "score": chunk.get("score"),
                    "selected": chunk.get("chunk_id") in selected_chunk_ids,
                }
                for chunk in retrieved_chunks
            ],
            "selected_context_chunk_ids": list(selected_chunk_ids),
        }
    