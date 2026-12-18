# Observability, Structured Logging, ELK, and Langfuse

VeriLoop emits rich, machine-parseable telemetry so every query, retrieval decision, SQL check, claim verdict, retry, and learned rule can be traced end to end.

## Four Layers of Observability

1. **Structured JSON Logs (`structlog`):**
   - Written simultaneously to stdout, rotating local file `logs/veriloop.jsonl` (10 MB x 5 backups), an in-memory ring buffer exposed at `GET /logs` (for the Angular Logs tab), and optionally **Logstash** over HTTP (`LOGSTASH_HTTP_URL=http://127.0.0.1:15000`).
   - Every HTTP request gets an `x-trace-id` header (`req-...` or `tr-...`) bound across every log line in that request.
2. **ELK Stack (Elasticsearch + Logstash + Kibana):**
   - Start with `docker compose --profile elk up -d` (or `.\scripts\start-full.ps1`).
   - Open Kibana at `http://localhost:15601`.
   - Create Data View `veriloop-logs-*` using timestamp `@timestamp`.
   - Useful KQL filters:
     - `event: "pipeline_analyze_complete"` — routing, token counts, rules applied
     - `event: "pipeline_audit_complete"` — grounding scores, entailed/contradicted counts
     - `event: "sql_guardrail_blocked"` — blocked SQL queries and reasons
     - `event: "ontology_rule_learned"` — self-updated rules created after retry recovery
     - `event: "llm_primary_failed"` — remote LLM fallback triggers
3. **Langfuse v2 (LLM Tracing):**
   - Start with `docker compose --profile langfuse up -d` (or `.\scripts\start-full.ps1`).
   - Open `http://localhost:13000`, create an account and project, copy the Public Key and Secret Key into `.env` (`LANGFUSE_ENABLED=true`, `LANGFUSE_PUBLIC_KEY=...`, `LANGFUSE_SECRET_KEY=...`), and restart `veriloop-api`.
   - Each `/query` logs spans (`analyze_and_rules`, `adaptive_retrieve`, `rerank_evidence`, `generate_draft`, `audit_claims`) plus a numeric `grounding_score`.
4. **Prometheus Metrics (`GET /metrics`):**
   - Counters: `veriloop_queries_total`, `veriloop_verify_total`, `veriloop_grounded_total`, `veriloop_insufficient_records_total`, `veriloop_sql_blocked_total`, `veriloop_thinking_retries_total`, `veriloop_rules_learned_total`, `veriloop_avg_latency_ms`.

## Database Audit Trail

Summary records for every `/query` execution are also saved permanently in the `audit_logs` table inside YugabyteDB/SQLite and viewable at `GET /audit-logs` or in the Angular dashboard.
