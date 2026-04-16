from pathlib import Path

from app.evaluation.answer_metrics import AnswerMetricsEvaluator
from app.evaluation.retrieval_metrics import (
    context_coverage,
    mean_reciprocal_rank,
    precision_at_k,
    recall_at_k
)
from app.rag.pipeline import RagPipeline
from app.schemas.evals import (
    EvalAggregateMetrics,
    EvalQuestion,
    EvalQuestionResult,
    EvalRunConfig,
    EvalRunResult
)
from app.schemas.metrics import AnswerQualityMetrics, RequestMetrics, RetrievalMetrics, RuntimeMetrics
from app.schemas.query import QueryRequest
from app.utils.file_io import read_json_file
from app.utils.ids import generate_run_id
from app.config import utc_now


class Evaluator:
    def __init__(self, pipeline: RagPipeline) -> None:
        self.pipeline = pipeline
        self.answer_metrics_evaluator = AnswerMetricsEvaluator()

    @staticmethod
    def load_question_bank(question_bank_path: Path) -> list[EvalQuestion]:
        payload = read_json_file(question_bank_path)
        if not isinstance(payload, list):
            raise ValueError("question_bank.json must contain a list of questions.")
        return [EvalQuestion.model_validate(item) for item in payload]

    def run(self, questions: list[EvalQuestion], config: EvalRunConfig,) -> EvalRunResult:
        results: list[EvalQuestionResult] = []

        for question in questions:
            request = QueryRequest(
                query=question.question,
                top_k=config.top_k,
                max_context_chunks=config.max_context_chunks,
                corpus_folders=config.corpus_folders,
                enable_reranking=config.enable_reranking,
                failure_toggles=config.failure_toggles,
            )

            try:
                response = self.pipeline.run(request)

                retrieval = RetrievalMetrics(
                    recall_at_k=round(
                        recall_at_k(response.retrieved_chunk_ids, question.relevant_chunks),
                        4,
                    ),
                    precision_at_k=round(
                        precision_at_k(response.retrieved_chunk_ids, question.relevant_chunks),
                        4,
                    ),
                    mrr=round(
                        mean_reciprocal_rank(response.retrieved_chunk_ids, question.relevant_chunks),
                        4,
                    ),
                    context_coverage=round(
                        context_coverage(
                            response.selected_context_chunk_ids,
                            question.relevant_chunks,
                        ),
                        4,
                    ),
                )

                prompt_text = response.debug.prompt if response.debug is not None else ""
                answer_quality = self.answer_metrics_evaluator.evaluate(
                    answer=response.answer,
                    expected_answer=question.expected_answer,
                    context_text=prompt_text,
                )

                runtime = RuntimeMetrics(
                    latency_ms=round(response.latency_ms, 4),
                    input_tokens=0,
                    output_tokens=0,
                    total_tokens=0,
                    estimated_cost=0.0,
                )

                results.append(
                    EvalQuestionResult(
                        question_id=question.question_id,
                        request_id=response.request_id,
                        answer=response.answer,
                        expected_answer=question.expected_answer,
                        retrieved_chunk_ids=response.retrieved_chunk_ids,
                        selected_context_chunk_ids=response.selected_context_chunk_ids,
                        metrics=RequestMetrics(
                            request_id=response.request_id,
                            retrieval=retrieval,
                            answer_quality=answer_quality,
                            runtime=runtime,
                        ),
                        query_type=question.query_type,
                        difficulty=question.difficulty,
                        corpus_folders=config.corpus_folders,
                    )
                )

            except Exception as exc:
                results.append(
                    EvalQuestionResult(
                        question_id=question.question_id,
                        request_id="error",
                        answer="",
                        expected_answer=question.expected_answer,
                        retrieved_chunk_ids=[],
                        selected_context_chunk_ids=[],
                        metrics=RequestMetrics(
                            request_id="error",
                            retrieval=RetrievalMetrics(),
                            answer_quality=AnswerQualityMetrics(),
                            runtime=RuntimeMetrics(),
                        ),
                        query_type=question.query_type,
                        difficulty=question.difficulty,
                        corpus_folders=config.corpus_folders,
                        error_message=str(exc),
                    )
                )

        aggregate_metrics = self._build_aggregate_metrics(results)

        return EvalRunResult(
            run_id=generate_run_id(),
            created_at=utc_now(),
            config=config,
            aggregate_metrics=aggregate_metrics,
            results=results,
        )

    @staticmethod
    def _build_aggregate_metrics(results: list[EvalQuestionResult]) -> EvalAggregateMetrics:
        total_questions = len(results)
        if total_questions == 0:
            return EvalAggregateMetrics(total_questions=0)

        recall_values = [result.metrics.retrieval.recall_at_k for result in results]
        precision_values = [result.metrics.retrieval.precision_at_k for result in results]
        mrr_values = [result.metrics.retrieval.mrr for result in results]
        coverage_values = [result.metrics.retrieval.context_coverage for result in results]
        faithfulness_values = [
            result.metrics.answer_quality.faithfulness
            for result in results
            if result.metrics.answer_quality.faithfulness is not None
        ]
        relevance_values = [
            result.metrics.answer_quality.answer_relevance
            for result in results
            if result.metrics.answer_quality.answer_relevance is not None
        ]
        completeness_values = [
            result.metrics.answer_quality.completeness
            for result in results
            if result.metrics.answer_quality.completeness is not None
        ]
        latency_values = [result.metrics.runtime.latency_ms for result in results]
        cost_values = [result.metrics.runtime.estimated_cost for result in results]

        return EvalAggregateMetrics(
            total_questions=total_questions,
            avg_recall_at_k=round(sum(recall_values) / total_questions, 4),
            avg_precision_at_k=round(sum(precision_values) / total_questions, 4),
            avg_mrr=round(sum(mrr_values) / total_questions, 4),
            avg_context_coverage=round(sum(coverage_values) / total_questions, 4),
            avg_faithfulness=round(sum(faithfulness_values) / len(faithfulness_values), 4)
            if faithfulness_values
            else None,
            avg_answer_relevance=round(sum(relevance_values) / len(relevance_values), 4)
            if relevance_values
            else None,
            avg_completeness=round(sum(completeness_values) / len(completeness_values), 4)
            if completeness_values
            else None,
            avg_latency_ms=round(sum(latency_values) / total_questions, 4),
            total_estimated_cost=round(sum(cost_values), 8),
        )
    