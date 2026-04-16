

from typing import Any

from app.debug.root_cause import RootCauseAnalyzer


class FailureExplainer:
    def __init__(self) -> None:
        self.root_cause_analyzer = RootCauseAnalyzer()

    def explain(
        self,
        trace: dict[str, Any],
        gold_chunk_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        analysis = self.root_cause_analyzer.analyze_trace(
            trace=trace,
            gold_chunk_ids=gold_chunk_ids,
        )

        component = analysis["likely_component"]
        reason = analysis["reason"]

        recommendation = self._recommendation_for(component)

        return {
            "likely_component": component,
            "reason": reason,
            "recommendation": recommendation,
            "retrieved_chunk_ids": analysis["retrieved_chunk_ids"],
            "selected_context_chunk_ids": analysis["selected_context_chunk_ids"],
            "gold_chunk_ids": analysis["gold_chunk_ids"],
        }

    def explain_as_text(
        self,
        trace: dict[str, Any],
        gold_chunk_ids: list[str] | None = None,
    ) -> str:
        explanation = self.explain(trace=trace, gold_chunk_ids=gold_chunk_ids)

        lines = [
            f"Likely failure component: {explanation['likely_component']}",
            f"Reason: {explanation['reason']}",
            f"Recommendation: {explanation['recommendation']}",
        ]

        retrieved_chunk_ids = explanation["retrieved_chunk_ids"]
        selected_chunk_ids = explanation["selected_context_chunk_ids"]
        gold_ids = explanation["gold_chunk_ids"]

        if retrieved_chunk_ids:
            lines.append(f"Retrieved chunks: {', '.join(retrieved_chunk_ids)}")
        if selected_chunk_ids:
            lines.append(f"Selected context chunks: {', '.join(selected_chunk_ids)}")
        if gold_ids:
            lines.append(f"Gold chunks: {', '.join(gold_ids)}")

        return "\n".join(lines)

    @staticmethod
    def _recommendation_for(component: str) -> str:
        if component == "retrieval":
            return (
                "Inspect top-k, metadata filters, embedding/index quality, and corpus selection. "
                "Compare retrieved chunks against gold chunks."
            )
        if component == "ranking":
            return (
                "Inspect reranking behavior and compare retrieved vs selected chunks to see whether "
                "useful evidence was deprioritized."
            )
        if component == "context_selection":
            return (
                "Inspect max_context_chunks, truncation, duplicate handling, and final selected chunk ids."
            )
        if component == "prompting":
            return (
                "Inspect the final prompt for missing grounding or abstention instructions and confirm "
                "the context is rendered clearly."
            )
        if component == "generation":
            return (
                "Inspect model settings, max tokens, temperature, runtime errors, and whether the prompt "
                "contained enough grounded evidence."
            )
        return "Inspect the full trace, retrieved chunks, selected context, prompt, and answer together."
    