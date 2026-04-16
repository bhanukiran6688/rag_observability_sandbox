

import typer
from rich import print

from app.api.deps import get_app_settings
from app.debug.explain_failure import FailureExplainer
from app.debug.trace_compare import TraceComparator
from app.debug.trace_inspector import TraceInspector


app = typer.Typer(help="Compare two traces side by side.")


@app.command()
def main(
    left_request_id: str = typer.Argument(..., help="Left trace request_id."),
    right_request_id: str = typer.Argument(..., help="Right trace request_id."),
    explain_failures: bool = typer.Option(
        False,
        "--explain-failures",
        help="Also produce likely-failure explanations for both traces.",
    ),
) -> None:
    settings = get_app_settings()
    comparator = TraceComparator(trace_dir=settings.TRACE_DIR)

    comparison = comparator.compare(
        left_request_id=left_request_id,
        right_request_id=right_request_id,
    )
    if comparison is None:
        print(
            {
                "status": "not_found",
                "left_request_id": left_request_id,
                "right_request_id": right_request_id,
            }
        )
        raise typer.Exit(code=1)

    print("\n[bold]Trace Comparison[/bold]")
    print(comparison)

    if explain_failures:
        inspector = TraceInspector(trace_dir=settings.TRACE_DIR)
        explainer = FailureExplainer()

        left_trace = inspector.get_trace_by_request_id(left_request_id)
        right_trace = inspector.get_trace_by_request_id(right_request_id)

        if left_trace is not None:
            print(f"\n[bold]Failure Explanation: {left_request_id}[/bold]")
            print(explainer.explain_as_text(left_trace))

        if right_trace is not None:
            print(f"\n[bold]Failure Explanation: {right_request_id}[/bold]")
            print(explainer.explain_as_text(right_trace))


if __name__ == "__main__":
    app()
    