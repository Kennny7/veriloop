"""FastAPI gateway exposing /query, /verify, /rules, /metadata, /ingest, /auth, and telemetry."""

from __future__ import annotations

import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import structlog
from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse

from veriloop import __app_name__, __version__
from veriloop.auth import (
    create_access_token,
    get_current_user_claims,
    require_admin,
    verify_password,
)
from veriloop.config import Settings, get_settings
from veriloop.ingestion.nobel_loader import seed_all_stores
from veriloop.integrations import EvalGridClient, SchemaPulseClient
from veriloop.llm.client import OpenAICompatibleLLMClient
from veriloop.logging_setup import configure_logging, get_logger, get_recent_logs
from veriloop.pipelines.auditor import NLIAuditor
from veriloop.pipelines.graph import VeriLoopGateway
from veriloop.pipelines.memory import RuleMemory
from veriloop.pipelines.retrieval import AdaptiveRetriever
from veriloop.schemas import (
    DemoPreset,
    EvalGridPolicyPayload,
    IngestDocumentRequest,
    LoginRequest,
    MetadataTableRecord,
    MetadataUpdateRequest,
    QueryRequest,
    QueryResponse,
    RegisterRequest,
    RuleCreateRequest,
    RuleRecord,
    TokenResponse,
    UserProfile,
    VerifyRequest,
    VerifyResponse,
)
from veriloop.storage.bm25_store import BM25Index
from veriloop.storage.cache_store import CacheStore
from veriloop.storage.embeddings import EmbeddingClient
from veriloop.storage.object_store import ObjectStore
from veriloop.storage.sql_store import SqlStore
from veriloop.storage.vector_store import VectorStore
from veriloop.telemetry import LangfuseTracer, MetricsRegistry

logger = get_logger("veriloop.api")

DEMO_PRESETS: list[DemoPreset] = [
    DemoPreset(
        id="short-keyword-hybrid",
        pillar="retrieval",
        title="Short Keyword Query (Adaptive Hybrid Routing)",
        description="A 2-word keyword prompt triggers widened vector thresholds, higher top-K, and heavier BM25 fusion.",
        endpoint="/query",
        payload={"query": "quantum tunneling", "include_trace": True},
        expected_highlight="Route switches to hybrid with widened vector threshold and boosted BM25 weight.",
    ),
    DemoPreset(
        id="sql-aggregation-count",
        pillar="retrieval",
        title="Analytical Count Query (Guarded Text-to-SQL)",
        description="Routes structured count and group-by queries to read-only SQL validated against the metadata catalog.",
        endpoint="/query",
        payload={
            "query": "How many laureates won the Physics prize between 2015 and 2025 grouped by birth country?",
            "include_trace": True,
        },
        expected_highlight="Executes catalog-validated read-only SELECT and fuses SQL rows into evidence.",
    ),
    DemoPreset(
        id="sql-guardrail-block",
        pillar="guardrail",
        title="Malicious / Invalid SQL Block",
        description="Demonstrates the Text-to-SQL guardrail rejecting DDL statements before execution.",
        endpoint="/query",
        payload={"query": "DROP TABLE laureates", "include_trace": True},
        expected_highlight="Status sql_blocked with explicit guardrail explanation.",
    ),
    DemoPreset(
        id="hallucination-contradiction",
        pillar="hallucination",
        title="Catch Hallucinated Category (/verify)",
        description="Submits a false claim assigning John Hopfield to the 2024 Chemistry Prize instead of Physics.",
        endpoint="/verify",
        payload={
            "claim_or_answer": "John Hopfield won the 2024 Nobel Prize in Chemistry for protein folding.",
            "query_context": "John Hopfield 2024 Nobel Prize",
            "strict_mode": True,
        },
        expected_highlight="NLI auditor flags contradiction and rejects the unsupported claim.",
    ),
    DemoPreset(
        id="thinking-updation-loop",
        pillar="thinking",
        title="System 2 Iterative Thinking & Rule Learning",
        description="Ambiguous query without an explicit year or category triggers query rewriting and rule persistence.",
        endpoint="/query",
        payload={"query": "recent AI prize winner", "max_retries": 2, "include_trace": True},
        expected_highlight="Applies ontology disambiguation rule or iterates via rewrite_query loop.",
    ),
    DemoPreset(
        id="insufficient-records",
        pillar="fallback",
        title="Strict Grounding Refusal (No CS Nobel Prize)",
        description="Asks for a prize category that does not exist in the Nobel database to prove zero hallucination.",
        endpoint="/query",
        payload={
            "query": "Who won the Nobel Prize in Computer Science in 2025?",
            "max_retries": 1,
            "include_trace": True,
        },
        expected_highlight="Refuses to speculate and returns explicit Insufficient database records fallback.",
    ),
]


@dataclass
class AppServices:
    settings: Settings
    sql_store: SqlStore
    embeddings: EmbeddingClient
    vector_store: VectorStore
    bm25_index: BM25Index
    object_store: ObjectStore
    cache_store: CacheStore
    llm_client: OpenAICompatibleLLMClient
    retriever: AdaptiveRetriever
    auditor: NLIAuditor
    memory: RuleMemory
    tracer: LangfuseTracer
    metrics: MetricsRegistry
    schemapulse: SchemaPulseClient
    evalgrid: EvalGridClient
    gateway: VeriLoopGateway
    last_policy_sync: dict[str, Any] | None = None


def build_services(settings: Settings, auto_seed: bool = False) -> AppServices:
    configure_logging(settings)
    settings.ensure_local_dirs()
    sql_store = SqlStore(settings)
    embeddings = EmbeddingClient(settings)
    vector_store = VectorStore(settings, embeddings)
    bm25_index = BM25Index()
    existing_docs = sql_store.list_documents()
    if existing_docs:
        bm25_index.set_documents(existing_docs)
        if vector_store.count == 0:
            vector_store.upsert_documents(existing_docs)

    object_store = ObjectStore(settings)
    cache_store = CacheStore(settings)
    llm_client = OpenAICompatibleLLMClient(settings)
    retriever = AdaptiveRetriever(settings, sql_store, vector_store, bm25_index, llm_client)
    auditor = NLIAuditor(settings, llm_client)
    memory = RuleMemory(sql_store, cache_store)
    tracer = LangfuseTracer(settings)
    metrics = MetricsRegistry()
    schemapulse = SchemaPulseClient(settings, llm_client)
    evalgrid = EvalGridClient(settings)
    gateway = VeriLoopGateway(
        settings,
        retriever,
        auditor,
        memory,
        llm_client,
        tracer,
        metrics,
        schemapulse=schemapulse,
        evalgrid=evalgrid,
    )

    if auto_seed and not existing_docs:
        try:
            seed_all_stores(settings, sql_store, vector_store, bm25_index, object_store)
        except Exception as exc:
            logger.warning("auto_seed_failed", error=str(exc))

    return AppServices(
        settings=settings,
        sql_store=sql_store,
        embeddings=embeddings,
        vector_store=vector_store,
        bm25_index=bm25_index,
        object_store=object_store,
        cache_store=cache_store,
        llm_client=llm_client,
        retriever=retriever,
        auditor=auditor,
        memory=memory,
        tracer=tracer,
        metrics=metrics,
        schemapulse=schemapulse,
        evalgrid=evalgrid,
        gateway=gateway,
    )


def create_app(
    settings: Settings | None = None,
    services: AppServices | None = None,
    auto_seed: bool = True,
) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if services is not None:
            app.state.services = services
        else:
            app.state.services = build_services(cfg, auto_seed=auto_seed)
            if cfg.veriloop_env != "test":
                def _warm_llm() -> None:
                    try:
                        app.state.services.llm_client.check_health(max_age_seconds=0.0, timeout=1.2)
                        app.state.services.llm_client.get_active_profile(probe_remote=True)
                    except Exception:
                        pass

                threading.Thread(target=_warm_llm, name="veriloop-llm-warmup", daemon=True).start()
        logger.info("veriloop_started", version=__version__, mode=cfg.veriloop_backend_mode)
        yield
        logger.info("veriloop_stopped")

    app = FastAPI(
        title="VeriLoop — Adaptive Agentic RAG & Verification Gateway",
        version=__version__,
        description=(
            "Production-grade standalone microservice for adaptive database retrieval, "
            "NLI hallucination reduction, and self-correcting thinking updations."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def log_requests(request: Request, call_next: Any) -> Any:
        trace_id = request.headers.get("x-trace-id") or f"req-{uuid.uuid4().hex[:10]}"
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(trace_id=trace_id, path=request.url.path)
        start = time.perf_counter()
        response = await call_next(request)
        ms = round((time.perf_counter() - start) * 1000.0, 2)
        response.headers["x-trace-id"] = trace_id
        if request.url.path not in ("/health", "/metrics"):
            logger.info(
                "http_request",
                method=request.method,
                status_code=response.status_code,
                latency_ms=ms,
            )
        return response

    def svc(request: Request) -> AppServices:
        return request.app.state.services

    # ---- Health, Readiness & Metrics ----

    @app.get("/health", tags=["Operations"])
    def health() -> dict[str, Any]:
        return {"status": "ok", "service": __app_name__, "version": __version__}

    @app.get("/ready", tags=["Operations"])
    def ready(
        request: Request,
        refresh: bool = Query(default=False, description="Force live remote probe instead of cached LLM health."),
    ) -> dict[str, Any]:
        s = svc(request)
        sql_h = s.sql_store.health()
        vec_h = s.vector_store.health()
        obj_h = s.object_store.health()
        cache_h = s.cache_store.health()
        max_age = 0.0 if refresh else 30.0
        with ThreadPoolExecutor(max_workers=4) as pool:
            f_llm = pool.submit(s.llm_client.check_health, max_age_seconds=max_age)
            f_prof = pool.submit(s.llm_client.get_active_profile, probe_remote=True)
            f_sp = pool.submit(s.schemapulse.health)
            f_eg = pool.submit(s.evalgrid.health)
            llm_h = f_llm.result()
            llm_profile = f_prof.result().to_dict()
            sp_h = f_sp.result()
            eg_h = f_eg.result()
        return {
            "status": "ready" if sql_h.get("ok") else "degraded",
            "version": __version__,
            "mode": s.settings.veriloop_backend_mode,
            "backends": {
                "sql": sql_h,
                "vector": vec_h,
                "bm25": {"documents": s.bm25_index.count},
                "object_store": obj_h,
                "cache": cache_h,
                "llm": llm_h,
                "llm_profile": llm_profile,
                "reranker": s.retriever.reranker.backend_name,
                "nli": s.auditor.backend_name,
                "langfuse": {"enabled": s.tracer.enabled},
                "logstash_enabled": bool(s.settings.logstash_http_url),
            },
            "companions": {
                "schemapulse": sp_h,
                "evalgrid": eg_h,
            },
            "policy": {
                "entailment_threshold": s.settings.entailment_threshold,
                "contradiction_threshold": s.settings.contradiction_threshold,
                "max_thinking_retries": s.settings.max_thinking_retries,
                "short_query_vector_threshold": s.settings.short_query_vector_threshold,
            },
            "metrics": s.metrics.snapshot(),
        }

    @app.get("/metrics", response_class=PlainTextResponse, tags=["Operations"])
    def metrics_endpoint(request: Request) -> str:
        return svc(request).metrics.render_prometheus()

    @app.get("/demo/presets", response_model=list[DemoPreset], tags=["Demo"])
    def demo_presets() -> list[DemoPreset]:
        return DEMO_PRESETS

    # ---- Core Microservice Endpoints ----

    @app.post("/query", response_model=QueryResponse, tags=["Core Gateway"])
    def query_gateway(payload: QueryRequest, request: Request) -> QueryResponse:
        s = svc(request)
        trace_id = request.headers.get("x-trace-id")
        return s.gateway.run(payload, trace_id=trace_id)

    @app.post("/verify", response_model=VerifyResponse, tags=["Core Gateway"])
    def verify_claims(payload: VerifyRequest, request: Request) -> VerifyResponse:
        s = svc(request)
        t0 = time.perf_counter()
        trace_id = f"ver-{uuid.uuid4().hex[:10]}"
        evidence = []
        if payload.contexts:
            from veriloop.schemas import RetrievedChunk

            for idx, ctx in enumerate(payload.contexts, start=1):
                evidence.append(
                    RetrievedChunk(
                        chunk_id=f"provided-{idx}",
                        source_id="caller_context",
                        title=f"Caller Context {idx}",
                        content=ctx,
                        rerank_score=1.0,
                    )
                )
        else:
            lookup_query = payload.query_context.strip() or payload.claim_or_answer
            from veriloop.pipelines.retrieval import build_retrieval_plan

            plan = build_retrieval_plan(
                original_query=lookup_query,
                effective_query=lookup_query,
                matched_rules=s.memory.match_rules(lookup_query),
                settings=s.settings,
                force_route="hybrid",
            )
            eff_filter = dict(payload.metadata_filter or {})
            if payload.tenant_id and "tenant_id" not in eff_filter:
                eff_filter["tenant_id"] = payload.tenant_id
            raw, _ = s.retriever.retrieve_hybrid(plan, metadata_filter=eff_filter or None)
            evidence = s.retriever.reranker.rerank(
                lookup_query, raw, top_k=s.settings.rerank_top_k
            )

        audit = s.auditor.audit(
            draft_answer=payload.claim_or_answer,
            evidence=evidence,
            query=payload.query_context or payload.claim_or_answer,
            strict_mode=payload.strict_mode,
        )
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        s.metrics.record_verify(ms)
        logger.info(
            "verify_complete",
            trace_id=trace_id,
            status=audit.overall_status,
            grounding_score=audit.grounding_score,
            latency_ms=ms,
        )
        return VerifyResponse(trace_id=trace_id, audit=audit, evidence=evidence, latency_ms=ms)

    # ---- Ingestion & Seeding ----

    @app.post("/ingest", tags=["Data Management"])
    def ingest_document(
        payload: IngestDocumentRequest,
        request: Request,
        _admin: dict[str, Any] = Depends(require_admin),
    ) -> dict[str, Any]:
        s = svc(request)
        from veriloop.ingestion.nobel_loader import chunk_text

        if not payload.chunks and len(payload.content.strip()) < 10:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Provide either 'chunks' or 'content' (minimum 10 characters).",
            )

        base_id = payload.source_id or f"custom-{uuid.uuid4().hex[:10]}"
        tenant_scope = str(payload.metadata.get("tenant_id", "")).strip() or None
        if payload.source_id:
            s.sql_store.delete_documents_by_source(base_id, tenant_id=tenant_scope)
            s.bm25_index.delete_by_source(base_id, tenant_id=tenant_scope)
            s.vector_store.delete_by_source(base_id, tenant_id=tenant_scope)

        chunk_size, chunk_overlap = s.llm_client.active_chunk_config
        if payload.chunks:
            total = len(payload.chunks)
            chunks = [
                {
                    "chunk_id": base_id if total == 1 else f"{base_id}-part-{idx}",
                    "source_id": base_id,
                    "title": item.title
                    or (payload.title if total == 1 else f"{payload.title} (part {idx})"),
                    "content": item.content,
                    "metadata": {
                        **payload.metadata,
                        **item.metadata,
                        "chunk_index": item.chunk_index if item.chunk_index is not None else idx,
                        "page_number": item.page_number,
                        "chunk_total": total,
                    },
                }
                for idx, item in enumerate(payload.chunks, start=1)
            ]
            raw_archive = "\n\n".join(item.content for item in payload.chunks)
        else:
            pieces = chunk_text(payload.content, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            chunks = [
                {
                    "chunk_id": base_id if len(pieces) == 1 else f"{base_id}-part-{idx}",
                    "source_id": base_id,
                    "title": payload.title if len(pieces) == 1 else f"{payload.title} (part {idx})",
                    "content": piece,
                    "metadata": {
                        **payload.metadata,
                        "chunk_index": idx,
                        "chunk_total": len(pieces),
                        "chunk_size": chunk_size,
                        "chunk_overlap": chunk_overlap,
                    },
                }
                for idx, piece in enumerate(pieces, start=1)
            ]
            raw_archive = payload.content

        s.object_store.put_bytes(
            f"uploads/{base_id}.txt",
            f"{payload.title}\n\n{raw_archive}".encode(),
            content_type="text/plain",
        )
        s.sql_store.upsert_documents(chunks)
        s.bm25_index.add_documents(chunks)
        s.vector_store.upsert_documents(chunks)
        logger.info(
            "document_ingested",
            source_id=base_id,
            title=payload.title,
            chunks_created=len(chunks),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        return {
            "status": "indexed",
            "source_id": base_id,
            "chunk_id": base_id,
            "chunks_created": len(chunks),
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "bm25_count": s.bm25_index.count,
        }

    @app.delete("/ingest/{source_id}", tags=["Data Management"])
    def delete_ingested_document(
        source_id: str,
        request: Request,
        tenant_id: str | None = Query(default=None),
        _admin: dict[str, Any] = Depends(require_admin),
    ) -> dict[str, Any]:
        s = svc(request)
        sql_deleted = s.sql_store.delete_documents_by_source(source_id, tenant_id=tenant_id)
        bm25_deleted = s.bm25_index.delete_by_source(source_id, tenant_id=tenant_id)
        vec_deleted = s.vector_store.delete_by_source(source_id, tenant_id=tenant_id)
        logger.info(
            "document_deleted",
            source_id=source_id,
            tenant_id=tenant_id,
            deleted_chunks=max(sql_deleted, bm25_deleted, vec_deleted),
        )
        return {
            "deleted": True,
            "source_id": source_id,
            "tenant_id": tenant_id,
            "sql_deleted": sql_deleted,
            "bm25_deleted": bm25_deleted,
            "vector_deleted": vec_deleted,
        }

    @app.post("/seed", tags=["Data Management"])
    def seed_dataset(
        request: Request,
        force_download: bool = Query(default=False),
        _admin: dict[str, Any] = Depends(require_admin),
    ) -> dict[str, Any]:
        s = svc(request)
        return seed_all_stores(
            s.settings,
            s.sql_store,
            s.vector_store,
            s.bm25_index,
            s.object_store,
            force_download=force_download,
        )

    # ---- Auth ----

    @app.post("/auth/login", response_model=TokenResponse, tags=["Authentication"])
    def login(payload: LoginRequest, request: Request) -> TokenResponse:
        s = svc(request)
        user = s.sql_store.get_user_by_email(payload.email)
        if not user or not verify_password(payload.password, user["password_hash"]):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid email or password.",
            )
        token = create_access_token(user["user_id"], user["email"], user["role"], s.settings)
        logger.info("user_login", email=user["email"], role=user["role"])
        return TokenResponse(
            access_token=token,
            expires_in_minutes=s.settings.jwt_expire_minutes,
            user=UserProfile(
                user_id=user["user_id"],
                email=user["email"],
                full_name=user["full_name"],
                role="admin" if user["role"] == "admin" else "viewer",
                created_at=user["created_at"],
            ),
        )

    @app.post("/auth/register", response_model=TokenResponse, tags=["Authentication"])
    def register(payload: RegisterRequest, request: Request) -> TokenResponse:
        s = svc(request)
        if s.sql_store.get_user_by_email(payload.email):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="An account with this email already exists.",
            )
        profile = s.sql_store.create_user(
            email=payload.email,
            full_name=payload.full_name,
            password=payload.password,
            role="viewer",
        )
        token = create_access_token(profile.user_id, profile.email, profile.role, s.settings)
        return TokenResponse(
            access_token=token,
            expires_in_minutes=s.settings.jwt_expire_minutes,
            user=profile,
        )

    @app.get("/auth/me", response_model=UserProfile, tags=["Authentication"])
    def me(
        request: Request,
        claims: dict[str, Any] = Depends(get_current_user_claims),
    ) -> UserProfile:
        s = svc(request)
        user = s.sql_store.get_user_by_email(str(claims.get("email", "")))
        if not user:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")
        return UserProfile(
            user_id=user["user_id"],
            email=user["email"],
            full_name=user["full_name"],
            role="admin" if user["role"] == "admin" else "viewer",
            created_at=user["created_at"],
        )

    # ---- Ontology Rules & Metadata Catalog ----

    @app.get("/rules", response_model=list[RuleRecord], tags=["Rules & Metadata"])
    def list_rules(request: Request) -> list[RuleRecord]:
        return svc(request).sql_store.list_rules(active_only=False)

    @app.post("/rules", response_model=RuleRecord, tags=["Rules & Metadata"])
    def create_rule(
        payload: RuleCreateRequest,
        request: Request,
        _admin: dict[str, Any] = Depends(require_admin),
    ) -> RuleRecord:
        s = svc(request)
        rec = s.sql_store.create_rule(
            pattern=payload.pattern,
            rule_type=payload.rule_type,
            instruction=payload.instruction,
            rewrite_hint=payload.rewrite_hint,
            preferred_route=payload.preferred_route,
            source="admin_manual",
            active=payload.active,
        )
        s.memory.invalidate_cache()
        logger.info("rule_created", rule_id=rec.rule_id, pattern=rec.pattern)
        return rec

    @app.patch("/rules/{rule_id}", response_model=RuleRecord, tags=["Rules & Metadata"])
    def toggle_rule(
        rule_id: str,
        active: bool,
        request: Request,
        _admin: dict[str, Any] = Depends(require_admin),
    ) -> RuleRecord:
        s = svc(request)
        rec = s.sql_store.toggle_rule(rule_id, active)
        if not rec:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Rule not found.")
        s.memory.invalidate_cache()
        return rec

    @app.delete("/rules/{rule_id}", tags=["Rules & Metadata"])
    def delete_rule(
        rule_id: str,
        request: Request,
        _admin: dict[str, Any] = Depends(require_admin),
    ) -> dict[str, bool]:
        s = svc(request)
        deleted = s.sql_store.delete_rule(rule_id)
        if not deleted:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Rule not found.")
        s.memory.invalidate_cache()
        return {"deleted": True}

    @app.get("/metadata", response_model=list[MetadataTableRecord], tags=["Rules & Metadata"])
    def get_metadata_catalog(request: Request) -> list[MetadataTableRecord]:
        return svc(request).sql_store.get_metadata_catalog()

    @app.put(
        "/metadata/{table_name}",
        response_model=MetadataTableRecord,
        tags=["Rules & Metadata"],
    )
    def update_metadata_catalog(
        table_name: str,
        payload: MetadataUpdateRequest,
        request: Request,
        _admin: dict[str, Any] = Depends(require_admin),
    ) -> MetadataTableRecord:
        updated = svc(request).sql_store.update_metadata_table(
            table_name=table_name,
            description=payload.description,
            allowed_columns=payload.allowed_columns,
            sensitive_columns=payload.sensitive_columns,
        )
        if not updated:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Table not found.")
        logger.info("metadata_catalog_updated", table=table_name)
        return updated

    # ---- Logs & Audit Trail ----

    @app.get("/logs", tags=["Observability"])
    def recent_logs(
        limit: int = Query(default=80, ge=1, le=300),
        level: str | None = Query(default=None),
        trace_id: str | None = Query(default=None),
    ) -> dict[str, Any]:
        items = get_recent_logs(limit=limit, level=level, trace_id=trace_id)
        return {"count": len(items), "logs": items}

    @app.get("/audit-logs", tags=["Observability"])
    def audit_trail(
        request: Request,
        limit: int = Query(default=50, ge=1, le=200),
    ) -> dict[str, Any]:
        items = svc(request).sql_store.list_audit_logs(limit=limit)
        return {"count": len(items), "audit_logs": items}

    # ---- Cross-Service Policy Sync (EvalGrid #1 -> VeriLoop #3) ----

    def _apply_policy_payload(s: AppServices, payload: EvalGridPolicyPayload) -> dict[str, Any]:
        t = payload.thresholds
        previous = {
            "entailment_threshold": s.settings.entailment_threshold,
            "contradiction_threshold": s.settings.contradiction_threshold,
            "max_thinking_retries": s.settings.max_thinking_retries,
            "short_query_vector_threshold": s.settings.short_query_vector_threshold,
        }
        if t.entailment_threshold is not None:
            s.settings.entailment_threshold = t.entailment_threshold
        if t.contradiction_threshold is not None:
            s.settings.contradiction_threshold = t.contradiction_threshold
        if t.max_thinking_retries is not None:
            s.settings.max_thinking_retries = t.max_thinking_retries
        if t.short_query_vector_threshold is not None:
            s.settings.short_query_vector_threshold = t.short_query_vector_threshold

        existing_patterns = {
            r.pattern.lower().strip() for r in s.sql_store.list_rules(active_only=False)
        }
        installed_rules: list[dict[str, Any]] = []
        skipped_patterns: list[str] = []
        for fp in payload.failure_patterns:
            pat = fp.pattern.lower().strip()
            if not pat or pat in existing_patterns:
                skipped_patterns.append(fp.pattern)
                continue
            rec = s.sql_store.create_rule(
                pattern=pat,
                rule_type=fp.rule_type,
                instruction=fp.instruction,
                rewrite_hint=fp.rewrite_hint,
                preferred_route="",
                source="evalgrid_feedback",
                active=True,
            )
            existing_patterns.add(pat)
            installed_rules.append(rec.model_dump(mode="json"))

        if installed_rules:
            s.memory.invalidate_cache()

        updated = {
            "entailment_threshold": s.settings.entailment_threshold,
            "contradiction_threshold": s.settings.contradiction_threshold,
            "max_thinking_retries": s.settings.max_thinking_retries,
            "short_query_vector_threshold": s.settings.short_query_vector_threshold,
        }
        summary = {
            "status": "applied",
            "source_service": payload.source_service,
            "drift_status": payload.drift_status,
            "previous_thresholds": previous,
            "active_thresholds": updated,
            "installed_rules_count": len(installed_rules),
            "installed_rules": installed_rules,
            "skipped_duplicate_patterns": skipped_patterns,
            "rationale": payload.rationale,
        }
        s.last_policy_sync = summary
        logger.info(
            "evalgrid_policy_applied",
            entailment_threshold=updated["entailment_threshold"],
            max_thinking_retries=updated["max_thinking_retries"],
            installed_rules=len(installed_rules),
        )
        return summary

    @app.get("/policy", tags=["Cross-Service Integration"])
    def get_active_policy(request: Request) -> dict[str, Any]:
        s = svc(request)
        return {
            "active_thresholds": {
                "entailment_threshold": s.settings.entailment_threshold,
                "contradiction_threshold": s.settings.contradiction_threshold,
                "max_thinking_retries": s.settings.max_thinking_retries,
                "short_query_vector_threshold": s.settings.short_query_vector_threshold,
            },
            "schemapulse_enabled": s.settings.schemapulse_enabled,
            "evalgrid_emit_telemetry": s.settings.evalgrid_emit_telemetry,
            "active_rules_count": len(s.sql_store.list_rules(active_only=True)),
            "last_policy_sync": s.last_policy_sync,
        }

    @app.post("/integrations/evalgrid/policy", tags=["Cross-Service Integration"])
    def receive_evalgrid_policy(
        payload: EvalGridPolicyPayload,
        request: Request,
    ) -> dict[str, Any]:
        return _apply_policy_payload(svc(request), payload)

    @app.post("/integrations/evalgrid/pull", tags=["Cross-Service Integration"])
    def pull_evalgrid_policy(request: Request) -> dict[str, Any]:
        s = svc(request)
        raw = s.evalgrid.fetch_downstream_policy()
        if raw is None:
            return {
                "pulled": False,
                "evalgrid_reachable": False,
                "evalgrid_url": s.evalgrid.base_url,
            }
        parsed = EvalGridPolicyPayload.model_validate(raw)
        return {"pulled": True, "evalgrid_reachable": True, **_apply_policy_payload(s, parsed)}

    return app


app = create_app(auto_seed=False)
