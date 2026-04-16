import logging
from time import perf_counter

from app.config import Settings
from app.failures.context_failures import ContextFailureApplier
from app.failures.generation_failures import GenerationFailureApplier
from app.failures.prompt_failures import PromptFailureApplier
from app.failures.retrieval_failures import RetrievalFailureApplier
from app.failures.toggles import FailureToggles
from app.observability.cost_estimator import CostEstimator
from app.observability.logger import get_logger, log_event
from app.observability.metrics_tracker import MetricsTracker
from app.observability.token_usage import TokenUsageEstimator
from app.observability.trace_store import TraceStore
from app.observability.trace_utils import build_common_attributes, build_trace_record
from app.observability.tracer import start_stage_span
from app.rag.context_builder import ContextBuilder
from app.rag.prompt_builder import PromptBuilder
from app.retrieval.reranker import SimpleReranker
from app.retrieval.retriever import Retriever
from app.schemas.query import QueryDebugView, QueryRequest, QueryResponse
from app.utils.ids import generate_request_id
from app.rag.llm_client import generate_text

logger = get_logger(__name__)


class AnswerPostprocessor:
    @staticmethod
    def clean(answer: str) -> str:
        normalized = answer.strip()
        
        if not normalized:
            return "I do not have enough grounded information to answer."
        
        normalized = normalized.replace("\r\n", "\n").strip()
        
        while "\n\n\n" in normalized:
            normalized = normalized.replace("\n\n\n", "\n\n")
        
        return normalized


class RagPipeline:
    def __init__(
        self,
        settings: Settings,
        trace_store: TraceStore,
        token_usage_estimator: TokenUsageEstimator,
        cost_estimator: CostEstimator,
        metrics_tracker: MetricsTracker,
    ) -> None:
        self.settings = settings
        self.trace_store = trace_store
        self.token_usage_estimator = token_usage_estimator
        self.cost_estimator = cost_estimator
        self.metrics_tracker = metrics_tracker

        self.retriever = Retriever(settings=settings)
        self.reranker = SimpleReranker()
        self.context_builder = ContextBuilder()
        self.prompt_builder = PromptBuilder()
        self.answer_postprocessor = AnswerPostprocessor()

        self.retrieval_failures = RetrievalFailureApplier()
        self.context_failures = ContextFailureApplier()
        self.prompt_failures = PromptFailureApplier()
        self.generation_failures = GenerationFailureApplier()

    def run(self, request: QueryRequest) -> QueryResponse:
        request_id = generate_request_id()
        started_at = perf_counter()

        failure_toggles = FailureToggles.from_dict(request.failure_toggles)

        effective_metadata_filters = self.retrieval_failures.build_metadata_filters(
            base_filters=request.metadata_filters,
            toggles=failure_toggles,
        )
        effective_top_k = self.retrieval_failures.adjust_top_k(
            requested_top_k=request.top_k,
            toggles=failure_toggles,
        )
        reranking_disabled = self.retrieval_failures.should_disable_reranking(
            request_enable_reranking=request.enable_reranking,
            toggles=failure_toggles,
        )

        context_config = self.context_failures.build_config(
            requested_max_context_chunks=request.max_context_chunks,
            toggles=failure_toggles,
        )
        prompt_config = self.prompt_failures.build_config(toggles=failure_toggles)
        generation_config = self.generation_failures.build_config(
            settings=self.settings,
            toggles=failure_toggles,
        )

        model_name = self._resolve_model_name()
        common_attributes = build_common_attributes(
            request_id=request_id,
            query=request.query,
            model_name=model_name,
            llm_provider=self.settings.LLM_PROVIDER,
            top_k=effective_top_k,
            max_context_chunks=context_config.max_context_chunks,
            reranking_enabled=not reranking_disabled,
        )

        self.metrics_tracker.record_request(attributes=common_attributes)

        log_event(
            logger,
            logging.INFO,
            "RAG request started",
            event="rag.request.started",
            request_id=request_id,
        )

        try:
            with start_stage_span(
                "rag.pipeline",
                "rag.request",
                attributes=common_attributes,
            ):
                retrieval_started = perf_counter()
                with start_stage_span(
                    "rag.pipeline",
                    "retrieval",
                    attributes={
                        "rag.request_id": request_id,
                        "rag.metadata_filters": str(effective_metadata_filters),
                    },
                ):
                    retrieval_result = self.retriever.retrieve(
                        query=request.query,
                        top_k=effective_top_k,
                        metadata_filters=effective_metadata_filters,
                    )
                    retrieved_chunks = self.retrieval_failures.maybe_drop_top_result(
                        chunks=retrieval_result.chunks,
                        toggles=failure_toggles,
                    )
                retrieval_latency_ms = (perf_counter() - retrieval_started) * 1000

                rerank_started = perf_counter()
                with start_stage_span(
                    "rag.pipeline",
                    "reranking",
                    attributes={"rag.request_id": request_id},
                ):
                    reranked_chunks = self.reranker.rerank(
                        query=request.query,
                        chunks=retrieved_chunks,
                        enabled=not reranking_disabled,
                    )
                rerank_latency_ms = (perf_counter() - rerank_started) * 1000

                context_started = perf_counter()
                with start_stage_span(
                    "rag.pipeline",
                    "context_selection",
                    attributes={"rag.request_id": request_id},
                ):
                    selected_chunks = self.context_builder.build(
                        chunks=reranked_chunks,
                        max_context_chunks=context_config.max_context_chunks,
                        allow_duplicates=context_config.allow_duplicates,
                        shuffle_chunks=context_config.shuffle_chunk_order,
                        truncate_each_chunk_to_chars=context_config.truncate_each_chunk_to_chars,
                    )
                    rendered_context = self.context_builder.render_context(selected_chunks)
                context_latency_ms = (perf_counter() - context_started) * 1000

                prompt_started = perf_counter()
                with start_stage_span(
                    "rag.pipeline",
                    "prompt_construction",
                    attributes={"rag.request_id": request_id},
                ):
                    prompt = self.prompt_builder.build(
                        query=request.query,
                        rendered_context=rendered_context,
                        remove_grounding_instruction=prompt_config.remove_grounding_instruction,
                        remove_abstain_instruction=prompt_config.remove_abstain_instruction,
                        weaken_prompt_quality=prompt_config.weaken_prompt_quality,
                    )
                prompt_latency_ms = (perf_counter() - prompt_started) * 1000

                generation_started = perf_counter()
                with start_stage_span(
                    "rag.pipeline",
                    "generation",
                    attributes={
                        "rag.request_id": request_id,
                        "rag.model_name": model_name,
                    },
                ):
                    answer = generate_text(
                        prompt=prompt,
                        temperature=generation_config.temperature,
                        max_output_tokens=generation_config.max_tokens
                    )
                    cleaned_answer = self.answer_postprocessor.clean(answer)
                generation_latency_ms = (perf_counter() - generation_started) * 1000

            total_latency_ms = (perf_counter() - started_at) * 1000

            token_usage = self.token_usage_estimator.estimate(
                prompt=prompt,
                answer=cleaned_answer,
            )
            cost_estimate = self.cost_estimator.estimate(
                token_usage=token_usage,
                settings=self.settings,
            )

            trace_record = build_trace_record(
                request_id=request_id,
                raw_query=request.query,
                retrieved_chunks=retrieved_chunks,
                selected_chunks=selected_chunks,
                final_prompt=prompt,
                answer=cleaned_answer,
                model_name=model_name,
                token_usage=token_usage,
                cost_estimate=cost_estimate,
                total_latency_ms=total_latency_ms,
                metadata_filters=effective_metadata_filters,
                corpus_folders=request.corpus_folders,
                failure_toggles=failure_toggles.model_dump(mode="json"),
                stage_latencies=[
                    ("retrieval", retrieval_latency_ms),
                    ("reranking", rerank_latency_ms),
                    ("context_selection", context_latency_ms),
                    ("prompt_construction", prompt_latency_ms),
                    ("generation", generation_latency_ms),
                ],
            )
            self.trace_store.append(trace_record)

            metric_attributes = dict(common_attributes)
            metric_attributes.update(
                {
                    "rag.status": "success",
                    "rag.retrieved_chunk_count": len(retrieved_chunks),
                    "rag.selected_chunk_count": len(selected_chunks),
                }
            )

            self.metrics_tracker.record_latency(total_latency_ms, attributes=metric_attributes)
            self.metrics_tracker.record_token_usage(token_usage, attributes=metric_attributes)
            self.metrics_tracker.record_cost(cost_estimate, attributes=metric_attributes)

            log_event(
                logger,
                logging.INFO,
                "RAG request completed",
                event="rag.request.completed",
                request_id=request_id,
            )

            return QueryResponse(
                request_id=request_id,
                query=request.query,
                answer=cleaned_answer,
                retrieved_chunk_ids=[chunk.chunk_id for chunk in retrieved_chunks],
                selected_context_chunk_ids=[chunk.chunk_id for chunk in selected_chunks],
                latency_ms=round(total_latency_ms, 3),
                model_name=model_name,
                status="success",
                debug=QueryDebugView(
                    request_id=request_id,
                    rewritten_query=None,
                    selected_context_chunk_ids=[chunk.chunk_id for chunk in selected_chunks],
                    prompt=prompt,
                    model_name=model_name,
                ),
            )

        except Exception as exc:
            total_latency_ms = (perf_counter() - started_at) * 1000

            error_attributes = dict(common_attributes)
            error_attributes.update({"rag.status": "error"})
            self.metrics_tracker.record_error(attributes=error_attributes)
            self.metrics_tracker.record_latency(total_latency_ms, attributes=error_attributes)

            log_event(
                logger,
                logging.ERROR,
                f"RAG request failed: {exc}",
                event="rag.request.failed",
                request_id=request_id,
            )
            raise

    def _resolve_model_name(self) -> str:
        if self.settings.LLM_PROVIDER == "azure_openai":
            return self.settings.AZURE_OPENAI_CHAT_DEPLOYMENT or "azure_openai"
        if self.settings.LLM_PROVIDER == "gemini":
            return self.settings.GEMINI_MODEL
        return self.settings.OPENAI_CHAT_MODEL
