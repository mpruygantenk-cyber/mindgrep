"""Command-line interface for mindgrep.

Why: argparse + rich gives a familiar CLI surface with beautiful
terminal output. Each subcommand maps directly to a pipeline stage
so the user can compose them mentally: index → search → ask.
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional

from . import __version__
from .config import Config
from .embedder import EmbedderError, SentenceTransformersEmbedder
from .indexer import index_directory
from .llm import LLMError
from .searcher import ask, search
from .store import VectorStore


def _console():
    from rich.console import Console
    return Console()


def _handle_index(args: argparse.Namespace, cfg: Config) -> None:
    console = _console()
    notes_dir = os.path.abspath(args.dir)

    if not os.path.isdir(notes_dir):
        console.print(f"[red]Error:[/red] '{notes_dir}' is not a directory.")
        sys.exit(1)

    store = VectorStore(cfg.index_dir)
    embedder = SentenceTransformersEmbedder(cfg.embed_model)

    console.print(
        f"[dim]Loading embedding model [bold]{cfg.embed_model}[/bold] ...[/dim]"
    )
    try:
        dims = embedder.dim()
        console.print(f"[dim]Embedding dimension: {dims}[/dim]")
    except EmbedderError as exc:
        console.print(f"[red]Failed to load embedding model:[/red] {exc}")
        sys.exit(1)

    console.print(f"[bold]Indexing[/bold] {notes_dir}\n")

    from rich.progress import Progress, SpinnerColumn, TextColumn

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
        transient=False,
    ) as progress:
        task = progress.add_task("Discovering markdown files...", total=None)

        def on_file(filepath: str, chunk_count: int) -> None:
            rel = os.path.relpath(filepath, notes_dir)
            progress.update(
                task, description=f"[dim]{rel}[/dim] ({chunk_count} chunks)"
            )

        try:
            stats = index_directory(notes_dir, store, embedder, cfg, on_progress=on_file)
        except EmbedderError as exc:
            console.print(f"\n[red]Embedding failed:[/red] {exc}")
            sys.exit(1)

    console.print(
        f"\n[green]Done.[/green] "
        f"Indexed [bold]{stats['files']}[/bold] files, "
        f"[bold]{stats['chunks']}[/bold] chunks."
    )
    console.print(f"Index stored at [dim]{cfg.index_dir}[/dim]")


def _handle_search(args: argparse.Namespace, cfg: Config) -> None:
    console = _console()
    store = VectorStore(cfg.index_dir)

    if not store.load():
        console.print(
            "[red]No index found.[/red] "
            "Run [bold]mindgrep index <dir>[/bold] first."
        )
        sys.exit(1)

    embedder = SentenceTransformersEmbedder(cfg.embed_model)
    top_k = args.top_k if args.top_k is not None else cfg.top_k

    try:
        results = search(args.query, store, embedder, top_k=top_k)
    except EmbedderError as exc:
        console.print(f"[red]Search failed:[/red] {exc}")
        sys.exit(1)

    if not results:
        console.print("[yellow]No matching notes found.[/yellow]")
        return

    from rich.panel import Panel
    from rich.text import Text

    console.print(
        f"\n[bold]{len(results)} result(s)[/bold] for [italic]\"{args.query}\"[/italic]\n"
    )

    for i, (chunk, score) in enumerate(results, 1):
        heading_str = " > ".join(chunk.headings) if chunk.headings else "(top-level)"
        title = Text(f"#{i}  {heading_str}", style="bold cyan")
        title.append(f"  (score: {score:.3f})", style="dim")

        display = chunk.content
        if len(display) > 600:
            display = display[:600] + "\n\n[dim]... truncated[/dim]"

        panel = Panel(
            display,
            title=title,
            subtitle=f"[dim]{chunk.file_path}  lines {chunk.start_line}-{chunk.end_line}[/dim]",
        )
        console.print(panel)
        console.print()


def _handle_ask(args: argparse.Namespace, cfg: Config) -> None:
    console = _console()
    store = VectorStore(cfg.index_dir)

    if not store.load():
        console.print(
            "[red]No index found.[/red] "
            "Run [bold]mindgrep index <dir>[/bold] first."
        )
        sys.exit(1)

    # Allow CLI override of provider
    if args.provider:
        cfg.llm_provider = args.provider

    warnings = cfg.warnings()
    if warnings:
        for w in warnings:
            console.print(f"[yellow]Warning:[/yellow] {w}")

    embedder = SentenceTransformersEmbedder(cfg.embed_model)

    console.print("[dim]Searching notes for relevant context ...[/dim]")
    try:
        result = ask(args.question, store, embedder, cfg)
    except EmbedderError as exc:
        console.print(f"[red]Embedding failed:[/red] {exc}")
        sys.exit(1)

    from rich.markdown import Markdown
    from rich.panel import Panel

    console.print()
    console.print(
        Panel(Markdown(result["answer"]), title="Answer", border_style="green")
    )

    sources = result.get("sources", [])
    if sources:
        console.print("\n[bold]Sources:[/bold]")
        for src in sources:
            headings = " > ".join(src["headings"]) if src["headings"] else "—"
            console.print(
                f"  [cyan]{src['file']}[/cyan] "
                f"\\[score: {src['score']:.3f}] "
                f"\\[{headings}]"
            )


def _handle_status(args: argparse.Namespace, cfg: Config) -> None:
    console = _console()
    store = VectorStore(cfg.index_dir)

    from rich.table import Table

    table = Table(title="mindgrep Index Status")

    if not os.path.exists(os.path.join(cfg.index_dir, "index.json")):
        console.print(
            "[yellow]No index found.[/yellow] "
            "Run [bold]mindgrep index <dir>[/bold] to create one."
        )
        return

    store.load()
    st = store.stats()

    table.add_column("Metric", style="cyan", no_wrap=True)
    table.add_column("Value", style="green")
    table.add_row("Index directory", cfg.index_dir)
    table.add_row("Embedding model", cfg.embed_model)
    table.add_row("Total chunks", str(st["num_chunks"]))
    table.add_row("Total files", str(st["num_files"]))
    table.add_row("Embedding dimension", str(st["embedding_dim"]))
    table.add_row("LLM provider", cfg.llm_provider)

    console.print(table)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        prog="mindgrep",
        description="AI-powered semantic search for your markdown notes.",
    )
    parser.add_argument(
        "--version", action="version", version=f"mindgrep {__version__}"
    )
    sub = parser.add_subparsers(dest="command", title="commands")

    # ---- index ----
    p_idx = sub.add_parser("index", help="Index markdown files in a directory")
    p_idx.add_argument("dir", help="Directory containing .md / .markdown files")

    # ---- search ----
    p_src = sub.add_parser("search", help="Semantic search over indexed notes")
    p_src.add_argument("query", help="Natural-language search query")
    p_src.add_argument(
        "-k", "--top-k", type=int, default=None,
        help="Number of results (default: MINDGREP_TOP_K or 5)",
    )

    # ---- ask ----
    p_ask = sub.add_parser("ask", help="Ask a question answered from your notes (RAG)")
    p_ask.add_argument("question", help="Your question")
    p_ask.add_argument(
        "-p", "--provider",
        choices=["anthropic", "openai", "mimo"],
        help="Override the LLM provider for this query",
    )

    # ---- status ----
    sub.add_parser("status", help="Show index statistics")

    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    if args.command is None:
        parser.print_help()
        return

    cfg = Config()

    if args.command == "index":
        _handle_index(args, cfg)
    elif args.command == "search":
        _handle_search(args, cfg)
    elif args.command == "ask":
        _handle_ask(args, cfg)
    elif args.command == "status":
        _handle_status(args, cfg)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
