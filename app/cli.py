import json
from pathlib import Path
import typer
from rich import print
from rich.panel import Panel
from app.ingestion import ingest
from app.pipeline import answer_question
from app.evaluation import run_evaluation

cli = typer.Typer(help="Corrective RAG project CLI")


@cli.command()
def ingest_cmd(
    reset: bool = typer.Option(False, "--reset", help="Delete existing collection before indexing"),
    data_dir: str = typer.Option(None, "--data-dir"),
):
    try:
        result = ingest(data_dir=data_dir, reset=reset)
        print(Panel.fit(f"[green]Ingestion complete[/green]\n{json.dumps(result, indent=2)}"))
    except Exception as exc:
        raise typer.Exit(code=1) from exc


@cli.command()
def ask(
    question: str = typer.Argument(...),
    mode: str = typer.Option("crag", "--mode", help="rag or crag"),
    use_web: bool = typer.Option(True, "--web/--no-web"),
):
    try:
        result = answer_question(question, mode, use_web)
        print(Panel(result["answer"], title=f"{mode.upper()} · route={result['route']}"))
        print("[bold]Sources[/bold]")
        for source in result["sources"]:
            print(f"[{source['label']}] {source['title']} ({source['type']}) {source.get('url') or ''}")
        print("[bold]Trace[/bold]")
        print_json(result["trace"])
    except Exception as exc:
        print(f"[red]Error: {exc}[/red]")
        raise typer.Exit(code=1) from exc


@cli.command()
def evaluate(
    dataset: Path = typer.Argument(..., exists=True, readable=True),
    mode: str = typer.Option("crag", "--mode"),
    output: Path = typer.Option(Path("evaluation/results.json"), "--output"),
):
    result = run_evaluation(dataset, mode)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(Panel.fit(f"Evaluation complete: {output}\n{json.dumps(result['summary'], indent=2)}"))


def print_json(data):
    print(json.dumps(data, indent=2, default=str))


def main():
    cli()


if __name__ == "__main__":
    main()
