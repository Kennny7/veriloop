"""Command-line interface for VeriLoop (`veriloop` entrypoint)."""

from __future__ import annotations

import json

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from veriloop import __version__
from veriloop.api.app import build_services, create_app
from veriloop.config import get_settings
from veriloop.ingestion.nobel_loader import seed_all_stores
from veriloop.schemas import QueryRequest

app = typer.Typer(
    name="veriloop",
    help="VeriLoop: Adaptive Agentic RAG & Verification Gateway.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def version() -> None:
    """Print the installed VeriLoop version."""
    console.print(f"VeriLoop v{__version__}")


def _apply_runtime_overrides(
    settings,
    token_mode: str = "",
    chunk_size: int = 0,
    chunk_overlap: int = 0,
):
    updates = {}
    if token_mode:
        updates["llm_token_mode"] = token_mode.strip().lower()
    if chunk_size > 0:
        updates["chunk_size"] = chunk_size
    if chunk_overlap > 0:
        updates["chunk_overlap"] = chunk_overlap
    return settings.model_copy(update=updates) if updates else settings


@app.command()
def serve(
    host: str = typer.Option("", help="Override bind host from .env."),
    port: int = typer.Option(0, help="Override bind port from .env."),
    reload: bool = typer.Option(False, help="Enable auto-reload for development."),
    token_mode: str = typer.Option("", "--token-mode", help="auto | unlimited | fixed"),
    chunk_size: int = typer.Option(0, "--chunk-size", help="Override chunk size (0 = auto)."),
    chunk_overlap: int = typer.Option(0, "--chunk-overlap", help="Override chunk overlap (0 = auto)."),
) -> None:
    """Start the VeriLoop FastAPI microservice."""
    settings = _apply_runtime_overrides(get_settings(), token_mode, chunk_size, chunk_overlap)
    bind_host = host or settings.veriloop_host
    bind_port = port or settings.veriloop_port
    console.print(
        f"Starting VeriLoop v{__version__} at http://{bind_host}:{bind_port} "
        f"(mode={settings.veriloop_backend_mode}, token_mode={settings.llm_token_mode}, "
        f"chunk_size={settings.chunk_size or 'auto'}, chunk_overlap={settings.chunk_overlap or 'auto'})"
    )
    if reload:
        uvicorn.run("veriloop.api.app:app", host=bind_host, port=bind_port, reload=True)
    else:
        fastapi_app = create_app(settings=settings, auto_seed=True)
        uvicorn.run(fastapi_app, host=bind_host, port=bind_port)


@app.command()
def seed(
    force_download: bool = typer.Option(
        False, "--force-download", help="Re-download fresh data from Nobel Prize API and Wikipedia."
    ),
) -> None:
    """Download (if needed) and load the real Nobel Prize dataset into all configured stores."""
    settings = get_settings()
    services = build_services(settings, auto_seed=False)
    result = seed_all_stores(
        settings,
        services.sql_store,
        services.vector_store,
        services.bm25_index,
        services.object_store,
        force_download=force_download,
    )
    console.print_json(data=result)


@app.command()
def query(
    prompt: str = typer.Argument(..., help="Question to run through the VeriLoop gateway."),
    max_retries: int = typer.Option(2, help="Maximum System 2 rewrite retries."),
    token_mode: str = typer.Option("", "--token-mode", help="auto | unlimited | fixed"),
    chunk_size: int = typer.Option(0, "--chunk-size", help="Override chunk size (0 = auto)."),
    chunk_overlap: int = typer.Option(0, "--chunk-overlap", help="Override chunk overlap (0 = auto)."),
    json_output: bool = typer.Option(False, "--json", help="Print full JSON response."),
) -> None:
    """Run a query through retrieval, reranking, NLI auditing, and rule learning."""
    settings = _apply_runtime_overrides(get_settings(), token_mode, chunk_size, chunk_overlap)
    services = build_services(settings, auto_seed=True)
    resp = services.gateway.run(QueryRequest(query=prompt, max_retries=max_retries))
    if json_output:
        console.print(json.dumps(resp.model_dump(mode="json"), indent=2))
        return
    console.print(f"[bold]Status:[/bold] {resp.status}  [bold]Grounding Score:[/bold] {resp.grounding_score:.2f}  [bold]Iterations:[/bold] {resp.iterations}")
    console.print(f"[bold]Route:[/bold] {resp.retrieval_plan.route} (threshold={resp.retrieval_plan.vector_threshold}, top_k={resp.retrieval_plan.top_k})")
    console.print(f"\n[bold]Answer:[/bold]\n{resp.final_answer}\n")
    table = Table(title="Thinking Trace")
    table.add_column("Iter")
    table.add_column("Stage")
    table.add_column("Status")
    table.add_column("Summary")
    for step in resp.thinking_trace:
        table.add_row(str(step.iteration), step.stage, step.status, step.summary)
    console.print(table)


@app.command()
def verify(
    claim: str = typer.Argument(..., help="Draft answer or claim to verify against DB records."),
    context_query: str = typer.Option("", "--context-query", help="Optional lookup query."),
) -> None:
    """Verify a factual claim against retrieved database records."""
    settings = get_settings()
    services = build_services(settings, auto_seed=True)
    lookup = context_query or claim
    from veriloop.pipelines.retrieval import build_retrieval_plan

    plan = build_retrieval_plan(lookup, lookup, services.memory.match_rules(lookup), settings, "hybrid")
    raw, _ = services.retriever.retrieve_hybrid(plan)
    evidence = services.retriever.reranker.rerank(lookup, raw, top_k=settings.rerank_top_k)
    report = services.auditor.audit(claim, evidence, query=lookup, strict_mode=True)
    console.print_json(data=report.model_dump(mode="json"))


@app.command()
def rules() -> None:
    """List all active and inactive ontology/disambiguation rules."""
    settings = get_settings()
    services = build_services(settings, auto_seed=False)
    items = services.sql_store.list_rules()
    table = Table(title="Ontology & Disambiguation Rules")
    table.add_column("ID")
    table.add_column("Pattern")
    table.add_column("Type")
    table.add_column("Source")
    table.add_column("Hits")
    table.add_column("Active")
    for r in items:
        table.add_row(r.rule_id, r.pattern, r.rule_type, r.source, str(r.hit_count), str(r.active))
    console.print(table)


@app.command()
def status() -> None:
    """Inspect active backend connections and dataset counts."""
    settings = get_settings()
    services = build_services(settings, auto_seed=False)
    report = {
        "version": __version__,
        "mode": settings.veriloop_backend_mode,
        "sql": services.sql_store.health(),
        "vector": services.vector_store.health(),
        "object_store": services.object_store.health(),
        "cache": services.cache_store.health(),
        "llm": services.llm_client.check_health(),
        "llm_profile": services.llm_client.get_active_profile(probe_remote=True).to_dict(),
    }
    console.print_json(data=report)
