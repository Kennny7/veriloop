"""Pydantic data contracts shared across pipelines, CLI, and REST API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class RetrievedChunk(BaseModel):
    """A single document or SQL row retrieved as grounding evidence."""

    chunk_id: str
    source_id: str
    source_type: Literal["document", "sql_row"] = "document"
    title: str
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    dense_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0


class RetrievalPlan(BaseModel):
    """Dynamic retrieval strategy computed from incoming query characteristics."""

    original_query: str
    effective_query: str
    token_count: int
    route: Literal["hybrid", "sql", "hybrid_plus_sql"]
    is_short_query: bool
    vector_threshold: float
    top_k: int
    dense_weight: float
    bm25_weight: float
    applied_rules: list[str] = Field(default_factory=list)
    reasoning: str


class SqlExecutionTrace(BaseModel):
    """Trace for validated read-only Text-to-SQL execution."""

    generated_sql: str | None = None
    validated: bool = False
    blocked_reason: str | None = None
    referenced_tables: list[str] = Field(default_factory=list)
    referenced_columns: list[str] = Field(default_factory=list)
    row_count: int = 0
    rows_preview: list[dict[str, Any]] = Field(default_factory=list)


class ClaimAudit(BaseModel):
    """Entailment verification result for one extracted factual claim."""

    claim: str
    verdict: Literal["entailed", "contradicted", "unsupported"]
    entailment_score: float
    contradiction_score: float
    neutral_score: float
    supporting_chunk_ids: list[str] = Field(default_factory=list)
    method: str
    note: str = ""


class AuditReport(BaseModel):
    """Aggregate NLI and citation audit outcome for a draft answer."""

    draft_answer: str
    final_answer: str
    overall_status: Literal["grounded", "partially_grounded", "rejected", "insufficient_records"]
    grounding_score: float
    entailed_count: int
    contradicted_count: int
    unsupported_count: int
    claims: list[ClaimAudit] = Field(default_factory=list)
    failure_reasons: list[str] = Field(default_factory=list)
    suggested_rewrite_hint: str | None = None


class ThinkingStep(BaseModel):
    """One recorded step in the LangGraph System 2 execution trace."""

    iteration: int
    stage: str
    status: Literal["ok", "warning", "retry", "blocked", "fallback"] = "ok"
    duration_ms: float = 0.0
    summary: str
    details: dict[str, Any] = Field(default_factory=dict)


class QueryRequest(BaseModel):
    """Input payload for POST /query."""

    query: str = Field(..., min_length=1, max_length=2000)
    max_retries: int | None = Field(default=None, ge=0, le=5)
    strict_mode: bool = True
    force_route: Literal["auto", "hybrid", "sql", "hybrid_plus_sql"] = "auto"
    include_trace: bool = True
    metadata_filter: dict[str, Any] = Field(default_factory=dict)
    tenant_id: str | None = None
    use_schemapulse: bool | None = None
    emit_telemetry: bool | None = None


class QueryResponse(BaseModel):
    """Output payload for POST /query."""

    trace_id: str
    query: str
    final_answer: str
    status: Literal["grounded", "partially_grounded", "insufficient_records", "sql_blocked"]
    grounding_score: float
    iterations: int
    rule_ids_applied: list[str] = Field(default_factory=list)
    new_rule_learned: dict[str, Any] | None = None
    retrieval_plan: RetrievalPlan
    sql_trace: SqlExecutionTrace | None = None
    evidence: list[RetrievedChunk] = Field(default_factory=list)
    audit: AuditReport
    thinking_trace: list[ThinkingStep] = Field(default_factory=list)
    latency_ms: float
    backends: dict[str, str] = Field(default_factory=dict)
    tenant_id: str | None = None
    schemapulse_used: bool = False
    telemetry_emitted: bool = False
    evalgrid_message_id: str | None = None


class VerifyRequest(BaseModel):
    """Input payload for POST /verify (standalone claim auditing)."""

    claim_or_answer: str = Field(..., min_length=1, max_length=4000)
    query_context: str = Field(
        default="",
        description="Optional question to drive DB retrieval when explicit contexts are omitted.",
    )
    contexts: list[str] = Field(default_factory=list)
    strict_mode: bool = True
    tenant_id: str | None = None
    metadata_filter: dict[str, Any] = Field(default_factory=dict)


class VerifyResponse(BaseModel):
    """Output payload for POST /verify."""

    trace_id: str
    audit: AuditReport
    evidence: list[RetrievedChunk] = Field(default_factory=list)
    latency_ms: float


class IngestChunkItem(BaseModel):
    """Pre-split chunk payload preserving caller page/chunk metadata."""

    content: str = Field(..., min_length=1, max_length=100000)
    title: str | None = None
    chunk_index: int | None = None
    page_number: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestDocumentRequest(BaseModel):
    """Input payload for POST /ingest."""

    title: str = Field(..., min_length=1, max_length=300)
    content: str = Field(default="", max_length=500000)
    source_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    chunks: list[IngestChunkItem] = Field(default_factory=list)


class RuleCreateRequest(BaseModel):
    """Manual creation or correction of an ontology/disambiguation rule."""

    pattern: str = Field(..., min_length=2, max_length=300)
    rule_type: Literal["synonym", "disambiguation", "date_scope", "routing", "correction"] = (
        "disambiguation"
    )
    instruction: str = Field(..., min_length=5, max_length=1000)
    rewrite_hint: str = ""
    preferred_route: Literal["", "hybrid", "sql", "hybrid_plus_sql"] = ""
    active: bool = True


class RuleRecord(BaseModel):
    """Stored ontology/disambiguation rule."""

    rule_id: str
    pattern: str
    rule_type: str
    instruction: str
    rewrite_hint: str
    preferred_route: str
    source: str
    hit_count: int
    active: bool
    created_at: datetime
    updated_at: datetime


class MetadataTableRecord(BaseModel):
    """Registered SQL table/column entry used by Text-to-SQL guardrails."""

    table_name: str
    description: str
    allowed_columns: list[str]
    sensitive_columns: list[str] = Field(default_factory=list)
    row_count: int = 0


class MetadataUpdateRequest(BaseModel):
    """Admin payload for updating metadata catalog table definitions."""

    description: str = Field(..., min_length=3, max_length=500)
    allowed_columns: list[str] = Field(..., min_length=1)
    sensitive_columns: list[str] = Field(default_factory=list)


class LoginRequest(BaseModel):
    email: str
    password: str


class RegisterRequest(BaseModel):
    email: str
    full_name: str = Field(..., min_length=2, max_length=120)
    password: str = Field(..., min_length=8, max_length=128)


class UserProfile(BaseModel):
    user_id: str
    email: str
    full_name: str
    role: Literal["admin", "viewer"]
    created_at: datetime


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in_minutes: int
    user: UserProfile


class DemoPreset(BaseModel):
    id: str
    pillar: Literal["retrieval", "hallucination", "thinking", "guardrail", "fallback"]
    title: str
    description: str
    endpoint: Literal["/query", "/verify"]
    payload: dict[str, Any]
    expected_highlight: str


class FailurePatternRule(BaseModel):
    pattern: str = Field(..., min_length=2, max_length=300)
    rule_type: Literal["synonym", "disambiguation", "date_scope", "routing", "correction"] = "correction"
    instruction: str = Field(..., min_length=4, max_length=1000)
    rewrite_hint: str = ""
    source_eval_id: str = ""
    observed_score: float = 0.0
    failure_reason: str = ""


class PolicyThresholds(BaseModel):
    entailment_threshold: float | None = Field(default=None, ge=0.1, le=0.99)
    contradiction_threshold: float | None = Field(default=None, ge=0.1, le=0.99)
    max_thinking_retries: int | None = Field(default=None, ge=0, le=5)
    short_query_vector_threshold: float | None = Field(default=None, ge=0.05, le=0.9)


class EvalGridPolicyPayload(BaseModel):
    source_service: str = "evalgrid"
    drift_status: str = "healthy"
    thresholds: PolicyThresholds = Field(default_factory=PolicyThresholds)
    failure_patterns: list[FailurePatternRule] = Field(default_factory=list)
    rationale: list[str] = Field(default_factory=list)
