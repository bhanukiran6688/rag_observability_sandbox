import typer
from rich import print

from app.api.deps import get_app_settings
from app.debug.explain_failure import FailureExplainer
from app.debug.trace_inspector import TraceInspector


app = typer.Typer(help="Inspect a single trace by request ID.")


def _parse_gold_chunk_ids(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


@app.command()
def main(
    request_id: str = typer.Argument(..., help="Trace request_id to inspect."),
    show_retrieved_vs_selected: bool = typer.Option(
        False,
        "--show-retrieved-vs-selected",
        help="Show retrieved chunks and whether they were selected into final context.",
    ),
    explain_failure: bool = typer.Option(
        False,
        "--explain-failure",
        help="Produce a simple failure explanation for the trace.",
    ),
    gold_chunk_ids: str | None = typer.Option(
        None,
        "--gold-chunk-ids",
        help="Comma-separated gold chunk ids for diagnosis support.",
    ),
) -> None:
    settings = get_app_settings()
    inspector = TraceInspector(trace_dir=settings.TRACE_DIR)

    summary = inspector.summarize_trace(request_id)
    if summary is None:
        print({"status": "not_found", "request_id": request_id})
        raise typer.Exit(code=1)

    print("\n[bold]Trace Summary[/bold]")
    print(summary)

    if show_retrieved_vs_selected:
        comparison = inspector.show_retrieved_vs_selected(request_id)
        print("\n[bold]Retrieved vs Selected[/bold]")
        print(comparison)

    if explain_failure:
        full_trace = inspector.get_trace_by_request_id(request_id)
        if full_trace is None:
            print({"status": "not_found", "request_id": request_id})
            raise typer.Exit(code=1)

        explainer = FailureExplainer()
        explanation = explainer.explain_as_text(
            trace=full_trace,
            gold_chunk_ids=_parse_gold_chunk_ids(gold_chunk_ids),
        )
        print("\n[bold]Failure Explanation[/bold]")
        print(explanation)


if __name__ == "__main__":
    app()
    