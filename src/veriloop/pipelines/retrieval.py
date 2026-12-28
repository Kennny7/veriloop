"""Pillar 1: Adaptive Retrieval Engine, Cross-Encoder Reranker, and Text-to-SQL Guardrails."""

from __future__ import annotations

import re
from typing import Any

import sqlparse
from sqlparse.sql import Identifier, IdentifierList
from sqlparse.tokens import Keyword

from veriloop.config import Settings
from veriloop.llm.client import OpenAICompatibleLLMClient
from veriloop.logging_setup import get_logger
from veriloop.schemas import (
    RetrievalPlan,
    RetrievedChunk,
    RuleRecord,
    SqlExecutionTrace,
)
from veriloop.storage.bm25_store import BM25Index, reciprocal_rank_fusion, tokenize
from veriloop.storage.sql_store import SqlStore
from veriloop.storage.vector_store import VectorStore

logger = get_logger("veriloop.retrieval")

_SQL_INTENT_PATTERNS = re.compile(
    r"\b(how many|count|total|number of|group by|grouped by|average|avg|sum|per country|by country|"
    r"by category|by year|most|top \d+|between \d{4} and \d{4}|statistics|breakdown|list all|"
    r"select |drop |delete |update |insert |alter |truncate )\b",
    re.IGNORECASE,
)
_DANGEROUS_SQL_PATTERN = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|TRUNCATE|CREATE|GRANT|REVOKE|ATTACH|DETACH|PRAGMA|COPY|EXEC|EXECUTE|CALL|MERGE|REPLACE)\b",
    re.IGNORECASE,
)
_SQL_KEYWORDS = {
    "select",
    "from",
    "where",
    "join",
    "inner",
    "left",
    "right",
    "outer",
    "full",
    "cross",
    "on",
    "and",
    "or",
    "not",
    "in",
    "is",
    "null",
    "as",
    "group",
    "by",
    "order",
    "asc",
    "desc",
    "limit",
    "offset",
    "having",
    "distinct",
    "count",
    "sum",
    "avg",
    "min",
    "max",
    "lower",
    "upper",
    "coalesce",
    "cast",
    "case",
    "when",
    "then",
    "else",
    "end",
    "between",
    "like",
    "ilike",
    "true",
    "false",
    "with",
    "union",
    "all",
    "int",
    "integer",
    "text",
    "varchar",
    "float",
    "numeric",
}
_CATEGORY_ALIASES = {
    "physics": "Physics",
    "chemistry": "Chemistry",
    "medicine": "Physiology or Medicine",
    "physiology": "Physiology or Medicine",
    "literature": "Literature",
    "peace": "Peace",
    "economics": "Economic Sciences",
    "economic": "Economic Sciences",
}


class CrossEncoderReranker:
    """Optional sentence-transformers cross-encoder with deterministic lexical fallback."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model: Any = None
        self.backend_name = "lexical-rrf-reranker"
        if settings.ml_models_enabled:
            self._load_model()

    def _load_model(self) -> None:
        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.settings.reranker_model)
            self.backend_name = f"cross-encoder:{self.settings.reranker_model}"
            logger.info("reranker_loaded", model=self.settings.reranker_model)
        except Exception as exc:
            logger.warning("reranker_load_failed_fallback", error=str(exc))
            self._model = None

    def rerank(self, query: str, chunks: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        if not chunks:
            return []
        if self._model is not None:
            try:
                pairs = [(query, f"{c.title}. {c.content}") for c in chunks]
                scores = self._model.predict(pairs)
                for chunk, score in zip(chunks, scores, strict=False):
                    chunk.rerank_score = round(float(score), 4)
                ordered = sorted(chunks, key=lambda c: c.rerank_score, reverse=True)
                return ordered[:top_k]
            except Exception as exc:
                logger.warning("reranker_predict_failed", error=str(exc))

        q_tokens = set(tokenize(query))
        q_years = set(re.findall(r"\b(19\d{2}|20\d{2})\b", query))
        for chunk in chunks:
            text_blob = f"{chunk.title} {chunk.content}".lower()
            doc_tokens = set(tokenize(text_blob))
            overlap = len(q_tokens & doc_tokens) / max(1, len(q_tokens))
            year_bonus = 0.25 if (q_years and any(y in text_blob for y in q_years)) else 0.0
            sql_bonus = 0.40 if chunk.source_type == "sql_row" else 0.0
            base = chunk.rrf_score * 15.0 + chunk.dense_score * 0.35 + chunk.bm25_score * 0.25
            chunk.rerank_score = round(float(min(1.0, 0.45 * overlap + 0.35 * base + year_bonus + sql_bonus)), 4)

        ordered = sorted(chunks, key=lambda c: c.rerank_score, reverse=True)
        return ordered[:top_k]


def build_retrieval_plan(
    original_query: str,
    effective_query: str,
    matched_rules: list[RuleRecord],
    settings: Settings,
    force_route: str = "auto",
) -> RetrievalPlan:
    """Dynamically compute thresholds, top-K, hybrid weights, and routing strategy."""
    tokens = tokenize(effective_query)
    token_count = len(tokens)
    is_short = token_count <= settings.short_query_token_limit
    needs_sql = bool(_SQL_INTENT_PATTERNS.search(effective_query))

    if force_route in ("hybrid", "sql", "hybrid_plus_sql"):
        route = force_route
        reason = f"Route forced to '{force_route}' by caller."
    else:
        preferred = next((r.preferred_route for r in matched_rules if r.preferred_route), "")
        if preferred in ("hybrid", "sql", "hybrid_plus_sql"):
            route = preferred
            reason = f"Route '{preferred}' injected from matched ontology rule."
        elif needs_sql and is_short:
            route = "hybrid_plus_sql"
            reason = "Short analytical query benefits from both SQL exact records and hybrid text search."
        elif needs_sql:
            route = "hybrid_plus_sql"
            reason = "Detected structured aggregation/filter intent; pairing guarded Text-to-SQL with hybrid RAG."
        else:
            route = "hybrid"
            reason = "Semantic/factual query routed to hybrid dense + BM25 search."

    if is_short:
        vector_threshold = settings.short_query_vector_threshold
        top_k = settings.short_query_top_k
        dense_weight = max(0.35, round(settings.rrf_dense_weight - 0.15, 2))
        bm25_weight = round(1.0 - dense_weight, 2)
        reason += (
            f" Short query ({token_count} meaningful tokens <= {settings.short_query_token_limit}):"
            f" widened threshold to {vector_threshold}, raised top_k to {top_k},"
            f" shifted weight toward BM25 ({bm25_weight})."
        )
    else:
        vector_threshold = settings.base_vector_threshold
        top_k = settings.base_top_k
        dense_weight = settings.rrf_dense_weight
        bm25_weight = settings.rrf_bm25_weight

    return RetrievalPlan(
        original_query=original_query,
        effective_query=effective_query,
        token_count=token_count,
        route=route,  # type: ignore[arg-type]
        is_short_query=is_short,
        vector_threshold=vector_threshold,
        top_k=top_k,
        dense_weight=dense_weight,
        bm25_weight=bm25_weight,
        applied_rules=[r.rule_id for r in matched_rules],
        reasoning=reason,
    )


def validate_read_only_sql(
    sql: str,
    schema_map: dict[str, set[str]],
) -> tuple[bool, str | None, list[str], list[str]]:
    """Validate SQL is strictly read-only and references only catalog-approved tables and columns."""
    cleaned = sql.strip()
    if not cleaned:
        return False, "Empty SQL statement.", [], []

    # Strip trailing single semicolon for statement-count check.
    body = cleaned[:-1].strip() if cleaned.endswith(";") else cleaned
    if ";" in body:
        return False, "Multiple SQL statements are prohibited.", [], []

    # Reject inline comments commonly used to hide payloads.
    if "--" in body or "/*" in body or "*/" in body:
        return False, "SQL comments are prohibited by read-only guardrail.", [], []

    if _DANGEROUS_SQL_PATTERN.search(body):
        return False, "Write, DDL, or administrative SQL keywords are blocked.", [], []

    parsed = sqlparse.parse(body)
    if len(parsed) != 1:
        return False, "Exactly one SQL SELECT statement is permitted.", [], []

    stmt = parsed[0]
    first_token = stmt.token_first(skip_ws=True, skip_cm=True)
    if first_token is None or first_token.normalized.upper() not in ("SELECT", "WITH"):
        return False, "Only SELECT read-only queries are permitted.", [], []

    # Extract tables and aliases after FROM / JOIN.
    tables: list[str] = []
    aliases: set[str] = set()
    from_seen = False
    for token in stmt.tokens:
        if token.ttype is Keyword and token.normalized.upper() in (
            "FROM",
            "JOIN",
            "INNER JOIN",
            "LEFT JOIN",
            "RIGHT JOIN",
            "FULL JOIN",
            "CROSS JOIN",
        ):
            from_seen = True
            continue
        if from_seen:
            if token.ttype is Keyword and token.normalized.upper() in (
                "WHERE",
                "GROUP",
                "GROUP BY",
                "ORDER",
                "ORDER BY",
                "LIMIT",
                "HAVING",
                "ON",
                "SET",
                "UNION",
            ):
                from_seen = False
                continue
            if isinstance(token, IdentifierList):
                for ident in token.get_identifiers():
                    real = ident.get_real_name()
                    alias = ident.get_alias()
                    if real:
                        tables.append(real.lower())
                    if alias:
                        aliases.add(alias.lower())
            elif isinstance(token, Identifier):
                real = token.get_real_name()
                alias = token.get_alias()
                if real:
                    tables.append(real.lower())
                if alias:
                    aliases.add(alias.lower())
                from_seen = False

    if not tables:
        return False, "Query must explicitly reference at least one catalog table.", [], []

    # Deduplicate tables preserving order.
    unique_tables = list(dict.fromkeys(tables))
    for tbl in unique_tables:
        if tbl not in schema_map:
            return (
                False,
                f"Table '{tbl}' is not permitted by the metadata catalog.",
                unique_tables,
                [],
            )

    allowed_union: set[str] = set()
    for tbl in unique_tables:
        allowed_union.update(schema_map[tbl])

    # Remove string literals before extracting candidate column names.
    no_strings = re.sub(r"'[^']*'", " ", body)

    # First capture SELECT output aliases (AS foo) so ORDER BY alias isn't rejected.
    output_aliases = {m.lower() for m in re.findall(r"\bAS\s+([a-zA-Z_][a-zA-Z0-9_]*)", no_strings, re.IGNORECASE)}

    # Validate qualified columns (table.col or alias.col) strictly against their table if unambiguous.
    referenced_cols: list[str] = []
    for prefix, col in re.findall(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\.([a-zA-Z_][a-zA-Z0-9_]*)\b", no_strings):
        pl, cl = prefix.lower(), col.lower()
        referenced_cols.append(f"{pl}.{cl}")
        if pl in schema_map:
            if cl not in schema_map[pl]:
                return (
                    False,
                    f"Column '{pl}.{cl}' is not in the metadata catalog allowlist.",
                    unique_tables,
                    referenced_cols,
                )
        elif pl in aliases:
            if cl not in allowed_union:
                return (
                    False,
                    f"Column '{pl}.{cl}' is not in the metadata catalog allowlist.",
                    unique_tables,
                    referenced_cols,
                )

    # Strip qualified references and table names, then check bare identifiers.
    bare_body = re.sub(r"\b[a-zA-Z_][a-zA-Z0-9_]*\.[a-zA-Z_][a-zA-Z0-9_]*\b", " ", no_strings)
    # Remove FROM/JOIN table declarations and AS alias declarations.
    bare_body = re.sub(
        r"\b(FROM|JOIN)\s+[a-zA-Z_][a-zA-Z0-9_]*(\s+(?:AS\s+)?[a-zA-Z_][a-zA-Z0-9_]*)?",
        " ",
        bare_body,
        flags=re.IGNORECASE,
    )
    bare_body = re.sub(r"\bAS\s+[a-zA-Z_][a-zA-Z0-9_]*", " ", bare_body, flags=re.IGNORECASE)

    for ident in re.findall(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\b", bare_body):
        il = ident.lower()
        if il in _SQL_KEYWORDS or il in output_aliases or il in aliases or il in unique_tables:
            continue
        if il not in allowed_union:
            return (
                False,
                f"Column '{ident}' is not permitted by the metadata catalog allowlist.",
                unique_tables,
                list(dict.fromkeys(referenced_cols + [il])),
            )
        referenced_cols.append(il)

    return True, None, unique_tables, list(dict.fromkeys(referenced_cols))


def _heuristic_sql_for_query(query: str) -> str | None:
    """Deterministic safe SQL fallback when LLM SQL generation is unavailable."""
    ql = query.lower()

    # Intentional guardrail trigger if user asks to drop/delete or query sensitive columns.
    if re.search(r"\b(drop table|delete from|truncate table)\b", ql):
        return "DROP TABLE laureates"
    if "social_security" in ql or "ssn" in ql or "password_hash" in ql:
        return "SELECT full_name, social_security_number FROM laureates LIMIT 10"

    years = [int(y) for y in re.findall(r"\b(19\d{2}|20\d{2})\b", ql)]
    category = next(
        (canon for alias, canon in _CATEGORY_ALIASES.items() if re.search(rf"\b{alias}\b", ql)),
        None,
    )

    clauses: list[str] = []
    if category:
        clauses.append(f"pa.category = '{category}'")
    if len(years) >= 2:
        lo, hi = min(years[0], years[1]), max(years[0], years[1])
        clauses.append(f"pa.award_year BETWEEN {lo} AND {hi}")
    elif len(years) == 1:
        clauses.append(f"pa.award_year = {years[0]}")

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    if "by country" in ql or "per country" in ql or "grouped by birth country" in ql or "birth country" in ql:
        return (
            "SELECT l.birth_country, COUNT(*) AS laureate_count "
            "FROM prize_awards pa JOIN laureates l ON pa.laureate_id = l.id "
            f"{where_sql} GROUP BY l.birth_country ORDER BY laureate_count DESC LIMIT 15"
        )
    if "how many" in ql or "count" in ql or "total" in ql or "number of" in ql:
        if "by category" in ql:
            return (
                "SELECT pa.category, COUNT(*) AS award_count "
                f"FROM prize_awards pa {where_sql} GROUP BY pa.category ORDER BY award_count DESC LIMIT 10"
            )
        return f"SELECT COUNT(*) AS award_count FROM prize_awards pa {where_sql} LIMIT 5"
    if clauses:
        return (
            "SELECT pa.award_year, pa.category, l.known_name, l.birth_country, pa.motivation "
            "FROM prize_awards pa JOIN laureates l ON pa.laureate_id = l.id "
            f"{where_sql} ORDER BY pa.award_year DESC LIMIT 15"
        )
    return None


class AdaptiveRetriever:
    """Executes Pillar 1: dynamic hybrid vector+BM25 retrieval, reranking, and guarded SQL."""

    def __init__(
        self,
        settings: Settings,
        sql_store: SqlStore,
        vector_store: VectorStore,
        bm25_index: BM25Index,
        llm_client: OpenAICompatibleLLMClient,
    ) -> None:
        self.settings = settings
        self.sql_store = sql_store
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.llm_client = llm_client
        self.reranker = CrossEncoderReranker(settings)

    def retrieve_hybrid(
        self,
        plan: RetrievalPlan,
        metadata_filter: dict[str, Any] | None = None,
    ) -> tuple[list[RetrievedChunk], dict[str, Any]]:
        dense = self.vector_store.search(
            plan.effective_query,
            top_k=plan.top_k,
            score_threshold=plan.vector_threshold,
            metadata_filter=metadata_filter,
        )
        bm25 = self.bm25_index.search(
            plan.effective_query,
            top_k=plan.top_k,
            metadata_filter=metadata_filter,
        )
        fused = reciprocal_rank_fusion(
            dense,
            bm25,
            dense_weight=plan.dense_weight,
            bm25_weight=plan.bm25_weight,
            top_n=max(plan.top_k, self.settings.rerank_top_k * 2),
        )
        stats = {
            "dense_hits": len(dense),
            "bm25_hits": len(bm25),
            "fused_hits": len(fused),
            "vector_backend": self.vector_store.backend_name,
        }
        return fused, stats

    def _generate_sql(self, query: str, matched_rules: list[RuleRecord]) -> str | None:
        # Check deterministic guardrail cases first so unsafe prompts are never sent to LLM unnecessarily.
        ql = query.lower()
        if re.search(r"\b(drop table|delete from|truncate table)\b", ql):
            return "DROP TABLE laureates"
        if "social_security" in ql or "ssn" in ql or "password_hash" in ql:
            return "SELECT full_name, social_security_number FROM laureates LIMIT 10"

        catalog = self.sql_store.get_metadata_catalog()
        catalog_tables = {rec.table_name.lower() for rec in catalog}
        schema_lines = [
            f"- {rec.table_name} ({', '.join(rec.allowed_columns)}): {rec.description}"
            for rec in catalog
        ]
        rule_lines = [f"- {r.instruction}" for r in matched_rules]
        system_prompt = (
            "You translate questions into a SINGLE read-only SQL SELECT statement for PostgreSQL/SQLite. "
            "Use ONLY the tables and columns listed below. Output ONLY the raw SQL query with no markdown, "
            "no comments, and no explanation. Return NONE if the question cannot be answered with SQL.\n\n"
            "Allowed schema:\n"
            + "\n".join(schema_lines)
            + ("\n\nOntology rules:\n" + "\n".join(rule_lines) if rule_lines else "")
        )
        res = self.llm_client.chat(system_prompt, query, temperature=0.0, task="sql")
        if res and res.text:
            candidate = re.sub(r"```(?:sql)?\s*", "", res.text).replace("```", "").strip()
            if candidate.upper().startswith(("SELECT", "WITH")):
                return candidate
        if "prize_awards" in catalog_tables:
            return _heuristic_sql_for_query(query)
        return None

    def run_guarded_sql(
        self,
        query: str,
        matched_rules: list[RuleRecord],
    ) -> tuple[SqlExecutionTrace, list[RetrievedChunk]]:
        sql = self._generate_sql(query, matched_rules)
        if not sql:
            return SqlExecutionTrace(validated=False, blocked_reason=None), []

        schema_map = self.sql_store.get_catalog_schema_map()
        valid, reason, tables, cols = validate_read_only_sql(sql, schema_map)
        if not valid:
            logger.warning("sql_guardrail_blocked", sql=sql, reason=reason, tables=tables)
            return (
                SqlExecutionTrace(
                    generated_sql=sql,
                    validated=False,
                    blocked_reason=reason,
                    referenced_tables=tables,
                    referenced_columns=cols,
                ),
                [],
            )

        try:
            rows = self.sql_store.execute_read_only_sql(sql, max_rows=50)
        except Exception as exc:
            logger.warning("sql_execution_failed", sql=sql, error=str(exc))
            return (
                SqlExecutionTrace(
                    generated_sql=sql,
                    validated=True,
                    blocked_reason=f"Execution failed: {exc}",
                    referenced_tables=tables,
                    referenced_columns=cols,
                ),
                [],
            )

        chunks: list[RetrievedChunk] = []
        if rows:
            preview_lines = [
                ", ".join(f"{k}={v}" for k, v in row.items()) for row in rows[:20]
            ]
            chunks.append(
                RetrievedChunk(
                    chunk_id="sql-result-1",
                    source_id="sql:yugabytedb",
                    source_type="sql_row",
                    title=f"SQL Query Result ({len(rows)} row{'s' if len(rows) != 1 else ''})",
                    content="\n".join(preview_lines),
                    metadata={"sql": sql, "row_count": len(rows)},
                    dense_score=1.0,
                    bm25_score=1.0,
                    rrf_score=0.03,
                    rerank_score=0.98,
                )
            )

        return (
            SqlExecutionTrace(
                generated_sql=sql,
                validated=True,
                referenced_tables=tables,
                referenced_columns=cols,
                row_count=len(rows),
                rows_preview=rows[:15],
            ),
            chunks,
        )
