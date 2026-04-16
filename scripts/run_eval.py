import json
import typer
from pathlib import Path
from typing import Any
from rich import print

from app.api.deps import get_app_settings, get_rag_pipeline
from app.evaluation.benchmark_runner import BenchmarkRunner
from app.evaluation.evaluator import Evaluator
from app.schemas.evals import EvalRunConfig


app = typer.Typer(help="Run the evaluation benchmark from the command line.")


def _load_failure_toggles(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


@app.command()
def main(
    run_name: str = typer.Option("baseline", "--run-name"),
    question_bank: Path = typer.Option(
        Path("evals/question_bank.json"),
        "--question-bank",
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
    ),
    folders: str = typer.Option("clean", "--folders"),
    top_k: int = typer.Option(5, "--top-k", min=1),
    max_context_chunks: int = typer.Option(4, "--max-context-chunks", min=1),
    enable_reranking: bool = typer.Option(False, "--enable-reranking"),
    failure_toggles_file: Path | None = typer.Option(
        None,
        "--failure-toggles-file",
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
    ),
) -> None:
    settings = get_app_settings()
    pipeline = get_rag_pipeline()
    evaluator = Evaluator(pipeline=pipeline)
    benchmark_runner = BenchmarkRunner(
        evaluator=evaluator,
        output_dir=settings.EVAL_DEFAULT_OUTPUT_DIR,
    )

    config = EvalRunConfig(
        run_name=run_name,
        corpus_folders=[item.strip() for item in folders.split(",") if item.strip()],
        top_k=top_k,
        max_context_chunks=max_context_chunks,
        enable_reranking=enable_reranking,
        failure_toggles=_load_failure_toggles(failure_toggles_file),
    )

    result = benchmark_runner.run_from_question_bank(
        question_bank_path=question_bank,
        config=config,
    )

    print("\n[bold]Eval Run Summary[/bold]")
    print(
        {
            "run_id": result.run_id,
            "run_name": result.config.run_name,
            "total_questions": result.aggregate_metrics.total_questions,
            "avg_recall_at_k": result.aggregate_metrics.avg_recall_at_k,
            "avg_precision_at_k": result.aggregate_metrics.avg_precision_at_k,
            "avg_mrr": result.aggregate_metrics.avg_mrr,
            "avg_context_coverage": result.aggregate_metrics.avg_context_coverage,
            "avg_faithfulness": result.aggregate_metrics.avg_faithfulness,
            "avg_answer_relevance": result.aggregate_metrics.avg_answer_relevance,
            "avg_completeness": result.aggregate_metrics.avg_completeness,
            "avg_latency_ms": result.aggregate_metrics.avg_latency_ms,
            "total_estimated_cost": result.aggregate_metrics.total_estimated_cost,
            "saved_to": str(settings.EVAL_DEFAULT_OUTPUT_DIR / f"{result.run_id}.json"),
        }
    )


if __name__ == "__main__":
    app()
    