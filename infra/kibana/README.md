# Kibana Quick Setup for VeriLoop

Once the ELK profile is running (`docker compose --profile elk up -d`):

1. Open Kibana at `http://localhost:15601`.
2. Go to **Stack Management -> Data Views -> Create data view**.
3. Name: `VeriLoop Logs`
4. Index pattern: `veriloop-logs-*`
5. Timestamp field: `@timestamp`
6. Open **Discover** and filter by useful fields:
   - `event: "pipeline_audit_complete"` to inspect grounding scores and contradictions.
   - `event: "sql_guardrail_blocked"` to inspect rejected SQL attempts.
   - `event: "ontology_rule_learned"` to monitor self-updating thinking rules.
   - `trace_id: "tr-..."` to follow a single user query end to end.
