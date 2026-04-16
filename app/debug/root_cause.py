

from typing import Any


class RootCauseAnalyzer:
    @staticmethod
    def analyze_trace(trace: dict[str, Any], gold_chunk_ids: list[str] | None = None) -> dict[str, Any]:
        retrieved_chunks = trace.get("retrieved_chunks", [])
        selected_chunk_ids = trace.get("selected_context_chunk_ids", [])
        final_prompt = trace.get("final_prompt", "") or ""
        answer = trace.get("answer", "") or ""
        error_message = trace.get("error_message")

        retrieved_chunk_ids = [
            chunk.get("chunk_id")
            for chunk in retrieved_chunks
            if chunk.get("chunk_id") is not None
        ]
        gold_chunk_ids = gold_chunk_ids or []

        likely_component = "unknown"
        reason = "No clear dominant failure signal detected."

        if error_message:
            likely_component = "generation"
            reason = f"Request failed with runtime error: {error_message}"
        elif gold_chunk_ids and not any(chunk_id in gold_chunk_ids for chunk_id in retrieved_chunk_ids):
            likely_component = "retrieval"
            reason = "Gold chunks were not retrieved at all."
        elif gold_chunk_ids and any(chunk_id in gold_chunk_ids for chunk_id in retrieved_chunk_ids):
            if not any(chunk_id in gold_chunk_ids for chunk_id in selected_chunk_ids):
                likely_component = "context_selection"
                reason = "Relevant chunks were retrieved but not selected into final context."
        elif not retrieved_chunk_ids:
            likely_component = "retrieval"
            reason = "No chunks were retrieved."
        elif not selected_chunk_ids:
            likely_component = "context_selection"
            reason = "Chunks were retrieved but none were selected for context."
        elif "only the provided context" not in final_prompt.lower():
            likely_component = "prompting"
            reason = "Grounding instruction appears to be missing from the final prompt."
        elif not answer.strip():
            likely_component = "generation"
            reason = "Generated answer is empty."
        else:
            if len(selected_chunk_ids) < len(retrieved_chunk_ids) and len(retrieved_chunk_ids) > 0:
                likely_component = "ranking"
                reason = ("Retrieval returned candidates, but ranking/context narrowing may have reduced useful "
                          "evidence.")
            else:
                likely_component = "generation"
                reason = "Upstream pipeline looks populated; answer quality issue likely emerged during generation."

        return {
            "likely_component": likely_component,
            "reason": reason,
            "retrieved_chunk_ids": retrieved_chunk_ids,
            "selected_context_chunk_ids": selected_chunk_ids,
            "gold_chunk_ids": gold_chunk_ids,
        }
    