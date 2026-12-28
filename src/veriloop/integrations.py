"""Optional clients connecting VeriLoop (#3) with SchemaPulse (#2) and EvalGrid (#1).

All integrations are strictly optional and fail gracefully so VeriLoop remains
100% independently runnable when companion microservices are offline.
"""

from __future__ import annotations

import re
from typing import Any

import httpx

from veriloop.config import Settings
from veriloop.llm.client import OpenAICompatibleLLMClient
from veriloop.logging_setup import get_logger
from veriloop.schemas import RetrievedChunk, RuleRecord, SqlExecutionTrace

logger = get_logger("veriloop.integrations")


def heuristic_sql_from_contract(
    query: str,
    contract: dict[str, Any],
    allow_generic_preview: bool = True,
) -> str | None:
    """Build deterministic SQL grounded in SchemaPulse's /schema/context contract."""
    ql = query.lower()
    if re.search(r"\bdrop\s+table\b", ql):
        return "DROP TABLE lrit_ddp_regular_mst"
    if re.search(r"\bdelete\s+from\b", ql):
        return "DELETE FROM txn_frt_inv_hdr"
    if re.search(r"\bupdate\b.*\bset\b", ql):
        return "UPDATE portal_coastal_request SET req_status_cd = 'APPROVED'"
    if "tax_ref_no" in ql or "tax reference" in ql:
        return "SELECT inv_id, tax_ref_no FROM txn_frt_inv_hdr"
    if "password_hash" in ql:
        return "SELECT email, password_hash FROM users"

    tables = {t.get("table_name"): t for t in (contract.get("tables") or []) if t.get("table_name")}
    if "portal_coastal_request" in tables and (
        "coastal" in ql or "clearance" in ql or "request" in ql or "pending" in ql or "vessel" in ql
    ):
        needs_port = "lrit_ddp_regular_mst" in tables
        needs_ctry = "ref_ctry_iso_lkup" in tables and (
            "country" in ql or "countries" in ql or "income" in ql
        )
        where_parts: list[str] = []
        if "pending" in ql:
            where_parts.append("p.req_status_cd = 'PENDING'")
        elif "approved" in ql:
            where_parts.append("p.req_status_cd = 'APPROVED'")
        if "high income" in ql and needs_ctry:
            where_parts.append("c.inc_lvl_cd = 'High income'")
        where_sql = f" WHERE {' AND '.join(where_parts)}" if where_parts else ""

        if "how many" in ql or "count" in ql or "total" in ql:
            joins = ""
            if needs_port:
                joins += " JOIN lrit_ddp_regular_mst m ON p.dest_mst_cd = m.mst_cd"
            if needs_ctry:
                joins += " LEFT JOIN ref_ctry_iso_lkup c ON m.iso_ctry_id = c.iso2_cd"
            return f"SELECT COUNT(*) AS request_count FROM portal_coastal_request p{joins}{where_sql}"

        if needs_port and needs_ctry:
            return (
                "SELECT p.req_id, p.vessel_nm, m.prt_nm, c.ctry_nm, c.inc_lvl_cd, p.req_status_cd "
                "FROM portal_coastal_request p "
                "JOIN lrit_ddp_regular_mst m ON p.dest_mst_cd = m.mst_cd "
                "LEFT JOIN ref_ctry_iso_lkup c ON m.iso_ctry_id = c.iso2_cd"
                f"{where_sql} ORDER BY p.submitted_at DESC LIMIT 20"
            )
        return (
            "SELECT p.req_id, p.vessel_nm, p.dest_mst_cd, p.req_status_cd, p.cargo_mt "
            f"FROM portal_coastal_request p{where_sql} ORDER BY p.submitted_at DESC LIMIT 20"
        )

    if "txn_frt_inv_hdr" in tables and ("invoice" in ql or "freight" in ql or "overdue" in ql or "usd" in ql):
        where_sql = " WHERE pay_stat_cd = 'OVERDUE'" if "overdue" in ql else ""
        if ("list" in ql or "show" in ql) and ("total" in ql or "sum" in ql):
            return (
                "SELECT inv_id, req_id, inv_amt_usd, pay_stat_cd, due_dt, "
                "ROUND(SUM(inv_amt_usd) OVER (), 2) AS total_usd "
                f"FROM txn_frt_inv_hdr{where_sql} ORDER BY inv_amt_usd DESC LIMIT 20"
            )
        if "total" in ql or "sum" in ql or "how many" in ql or "count" in ql:
            return (
                "SELECT COUNT(*) AS invoice_count, ROUND(SUM(inv_amt_usd), 2) AS total_usd "
                f"FROM txn_frt_inv_hdr{where_sql}"
            )
        return (
            "SELECT inv_id, req_id, inv_amt_usd, pay_stat_cd, due_dt "
            f"FROM txn_frt_inv_hdr{where_sql} ORDER BY inv_amt_usd DESC LIMIT 20"
        )

    if "lrit_ddp_regular_mst" in tables and ("port" in ql or "channel" in ql or "depth" in ql or "station" in ql):
        clauses: list[str] = []
        if "active" in ql:
            clauses.append("stat_flg = 'ACT'")
        m_depth = re.search(r"over\s+(\d+(?:\.\d+)?)\s*m", ql)
        if m_depth:
            clauses.append(f"ch_dpth_m > {m_depth.group(1)}")
        elif "deep" in ql:
            clauses.append("ch_dpth_m > 12")
        where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        return (
            "SELECT mst_cd, prt_nm, iso_ctry_id, ch_dpth_m, hbr_sz_cd "
            f"FROM lrit_ddp_regular_mst{where_sql} ORDER BY ch_dpth_m DESC LIMIT 20"
        )

    if tables and allow_generic_preview:
        first = next(iter(tables.values()))
        cols = [c["name"] for c in (first.get("allowed_columns") or [])[:5] if c.get("name")]
        col_sql = ", ".join(cols) if cols else "*"
        return f"SELECT {col_sql} FROM {first['table_name']} LIMIT 15"
    return None


class SchemaPulseClient:
    """HTTP client querying SchemaPulse (#2) for schema contracts and sandboxed SQL."""

    def __init__(self, settings: Settings, llm_client: OpenAICompatibleLLMClient) -> None:
        self.settings = settings
        self.llm_client = llm_client
        self.base_url = settings.schemapulse_base_url.rstrip("/")

    def health(self) -> dict[str, Any]:
        url = f"{self.base_url}/health"
        try:
            with httpx.Client(timeout=0.9) as client:
                r = client.get(url)
                return {"url": self.base_url, "reachable": r.status_code < 400}
        except Exception as exc:
            return {"url": self.base_url, "reachable": False, "error": str(exc)}

    def get_schema_context(
        self,
        question: str,
        tenant_id: str = "acme_maritime",
        top_k: int = 4,
    ) -> dict[str, Any] | None:
        url = f"{self.base_url}/schema/context"
        try:
            with httpx.Client(timeout=4.0) as client:
                r = client.post(
                    url,
                    json={"question": question, "tenant_id": tenant_id, "top_k": top_k},
                )
                r.raise_for_status()
                return r.json()
        except Exception as exc:
            logger.warning("schemapulse_context_failed", url=url, error=str(exc))
            return None

    def execute_sandbox_query(
        self,
        sql: str,
        tenant_id: str = "acme_maritime",
        limit: int = 25,
    ) -> dict[str, Any] | None:
        url = f"{self.base_url}/sandbox/query"
        try:
            with httpx.Client(timeout=5.0) as client:
                r = client.post(
                    url,
                    json={"sql": sql, "tenant_id": tenant_id, "limit": limit, "explain_only": False},
                )
                r.raise_for_status()
                return r.json()
        except Exception as exc:
            logger.warning("schemapulse_sandbox_failed", url=url, error=str(exc))
            return None

    @staticmethod
    def format_context_chunks(contract: dict[str, Any]) -> list[RetrievedChunk]:
        chunks: list[RetrievedChunk] = []
        joins = "; ".join(contract.get("join_paths") or [])
        for tbl in contract.get("tables") or []:
            tname = str(tbl.get("table_name", ""))
            col_desc = ", ".join(
                f"{c['name']} ({c.get('meaning', '')}"
                + (f"; enums={c['enum_values']}" if c.get("enum_values") else "")
                + ")"
                for c in (tbl.get("allowed_columns") or [])[:12]
            )
            blocked = ", ".join(tbl.get("blocked_sensitive_columns") or [])
            content = (
                f"Table {tname}: {tbl.get('description', '')}. "
                f"Columns: {col_desc}. "
                + (f"Required tenant filter: {tbl.get('required_tenant_filter')}. " if tbl.get("required_tenant_filter") else "")
                + (f"Blocked sensitive columns: {blocked}. " if blocked else "")
                + (f"Join paths: {joins}." if joins else "")
            )
            chunks.append(
                RetrievedChunk(
                    chunk_id=f"sp-schema-{tname}",
                    source_id=f"schemapulse:catalog:{tname}",
                    source_type="document",
                    title=f"SchemaPulse Contract: {tname}",
                    content=content.strip(),
                    metadata={"provider": "schemapulse", "tenant_id": contract.get("tenant_id")},
                    dense_score=float(tbl.get("relevance_score") or 0.9),
                    rerank_score=0.92,
                )
            )
        return chunks

    def generate_sql_for_contract(
        self,
        query: str,
        contract: dict[str, Any],
        matched_rules: list[RuleRecord],
    ) -> str | None:
        ql = query.lower()
        if re.search(r"\b(drop\s+table|delete\s+from|truncate\s+table|tax_ref_no|password_hash)\b", ql):
            return heuristic_sql_from_contract(query, contract)

        table_lines: list[str] = []
        for t in contract.get("tables") or []:
            cols = ", ".join(
                f"{c['name']}:{c.get('type', '')} ({c.get('meaning', '')}"
                + (f", enums={c['enum_values']}" if c.get("enum_values") else "")
                + ")"
                for c in (t.get("allowed_columns") or [])
            )
            table_lines.append(f"- {t['table_name']}: {t.get('description', '')} | Columns: {cols}")

        joins = "\n".join(contract.get("join_paths") or [])
        rules_text = "\n".join(f"- {r.instruction}" for r in matched_rules)
        sys_prompt = (
            "Generate ONE safe read-only SQL SELECT statement using ONLY the tables, columns, and enums "
            "from this SchemaPulse contract. Always alias aggregate expressions with clear column names (e.g., AS total_usd, AS row_count). "
            "If both a row list and a total are requested, include individual columns plus a window aggregate such as SUM(col) OVER () AS total_usd. "
            "Output ONLY raw SQL with no markdown or comments.\n\n"
            "Tables:\n"
            + "\n".join(table_lines)
            + (f"\n\nJoin Paths:\n{joins}" if joins else "")
            + (f"\n\nOntology Rules:\n{rules_text}" if rules_text else "")
        )
        res = self.llm_client.chat(sys_prompt, query, temperature=0.0, task="sql")
        if res and res.text:
            cand = re.sub(r"```(?:sql)?\s*", "", res.text).replace("```", "").strip()
            if cand.upper().startswith(("SELECT", "WITH")):
                return cand
        return heuristic_sql_from_contract(query, contract)

    def query_via_schemapulse(
        self,
        question: str,
        tenant_id: str,
        matched_rules: list[RuleRecord],
        run_sql: bool = True,
    ) -> tuple[dict[str, Any] | None, SqlExecutionTrace | None, list[RetrievedChunk], bool]:
        """Fetch /schema/context, generate contract-grounded SQL, and run via /sandbox/query."""
        contract = self.get_schema_context(question=question, tenant_id=tenant_id)
        if not contract:
            return None, None, [], False

        if not run_sql:
            return contract, None, [], False

        chunks = self.format_context_chunks(contract)
        sql = self.generate_sql_for_contract(question, contract, matched_rules)
        if not sql:
            return contract, None, chunks, False

        sbx = self.execute_sandbox_query(sql=sql, tenant_id=tenant_id)
        if sbx is None:
            return contract, SqlExecutionTrace(generated_sql=sql, validated=False, blocked_reason="SchemaPulse sandbox unreachable."), chunks, False

        allowed = bool(sbx.get("allowed"))
        rows = sbx.get("rows") or []
        tables = [t["table_name"] for t in (contract.get("tables") or []) if t.get("table_name")]
        trace = SqlExecutionTrace(
            generated_sql=sbx.get("rewritten_sql") or sbx.get("original_sql") or sql,
            validated=allowed,
            blocked_reason=None if allowed else str(sbx.get("reason") or "Blocked by SchemaPulse SQL sandbox."),
            referenced_tables=tables,
            referenced_columns=list(sbx.get("columns") or []),
            row_count=int(sbx.get("row_count") or len(rows)),
            rows_preview=rows[:15],
        )
        if not allowed:
            return contract, trace, chunks, True

        if rows:
            preview_lines = [", ".join(f"{k}={v}" for k, v in row.items()) for row in rows[:20]]
            numeric_totals: list[str] = []
            if len(rows) > 1:
                for col_name in list(rows[0].keys()):
                    vals = [r[col_name] for r in rows if isinstance(r.get(col_name), (int, float))]
                    if len(vals) == len(rows) and any(k in col_name.lower() for k in ("amt", "usd", "cargo", "count", "total")):
                        numeric_totals.append(f"sum({col_name})={round(sum(vals), 2)}")
            summary_header = f"Executed SQL: {trace.generated_sql}\nReturned {len(rows)} row(s)"
            if numeric_totals:
                summary_header += f" ({', '.join(numeric_totals)})"
            chunks.insert(
                0,
                RetrievedChunk(
                    chunk_id=f"sp-sql-{sbx.get('audit_id', '1')}",
                    source_id=f"schemapulse:{tenant_id}",
                    source_type="sql_row",
                    title=f"SchemaPulse Sandboxed SQL Result ({len(rows)} row{'s' if len(rows) != 1 else ''})",
                    content=summary_header + "\n" + "\n".join(preview_lines),
                    metadata={
                        "provider": "schemapulse",
                        "tenant_id": tenant_id,
                        "audit_id": sbx.get("audit_id"),
                        "transformations": sbx.get("transformations") or [],
                        "sql": trace.generated_sql,
                    },
                    dense_score=1.0,
                    bm25_score=1.0,
                    rrf_score=0.05,
                    rerank_score=0.99,
                ),
            )
        return contract, trace, chunks, False


class EvalGridClient:
    """HTTP client sending VeriLoop telemetry to EvalGrid (#1) and pulling downstream policies."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.base_url = settings.evalgrid_base_url.rstrip("/")

    def health(self) -> dict[str, Any]:
        url = f"{self.base_url}/health"
        try:
            with httpx.Client(timeout=0.9) as client:
                r = client.get(url)
                return {"url": self.base_url, "reachable": r.status_code < 400}
        except Exception as exc:
            return {"url": self.base_url, "reachable": False, "error": str(exc)}

    def emit_telemetry(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        url = f"{self.base_url}/telemetry/ingest"
        try:
            with httpx.Client(timeout=2.0) as client:
                r = client.post(url, json=payload)
                r.raise_for_status()
                return r.json()
        except Exception as exc:
            logger.warning("evalgrid_telemetry_emit_failed", url=url, error=str(exc))
            return None

    def fetch_downstream_policy(self) -> dict[str, Any] | None:
        url = f"{self.base_url}/policy/downstream"
        try:
            with httpx.Client(timeout=3.0) as client:
                r = client.get(url)
                r.raise_for_status()
                return r.json()
        except Exception as exc:
            logger.warning("evalgrid_policy_fetch_failed", url=url, error=str(exc))
            return None
