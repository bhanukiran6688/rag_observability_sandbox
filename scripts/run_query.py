import typer
import json
from pathlib import Path
from typing import Any
from rich import print

from app.api.deps import get_rag_pipeline
from app.debug.trace_inspector import TraceInspector
from app.schemas.query import QueryRequest


app = typer.Typer(help="Run a single RAG query from the command line.")


def _load_failure_toggles(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


@app.command()
def main(
    query: str = typer.Argument(..., help="Query to run."),
    top_k: int = typer.Option(5, "--top-k", min=1),
    max_context_chunks: int = typer.Option(4, "--max-context-chunks", min=1),
    folders: str = typer.Option("clean", "--folders"),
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
    pipeline = get_rag_pipeline()
    request = QueryRequest(
        query=query,
        top_k=top_k,
        max_context_chunks=max_context_chunks,
        corpus_folders=[item.strip() for item in folders.split(",") if item.strip()],
        enable_reranking=enable_reranking,
        failure_toggles=_load_failure_toggles(failure_toggles_file),
    )

    response = pipeline.run(request)

    print("\n[bold]Answer[/bold]")
    print(response.answer)

    print("\n[bold]Retrieved Chunks[/bold]")
    print(response.retrieved_chunk_ids)

    print("\n[bold]Selected Context Chunks[/bold]")
    print(response.selected_context_chunk_ids)

    if response.debug is not None:
        print("\n[bold]Prompt[/bold]")
        print(response.debug.prompt)

    inspector = TraceInspector(trace_dir=get_rag_pipeline().trace_store.store.file_path.parent)
    trace_summary = inspector.summarize_trace(response.request_id)

    print("\n[bold]Trace Summary[/bold]")
    print(trace_summary)


if __name__ == "__main__":
    app()
    