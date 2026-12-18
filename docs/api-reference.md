# VeriLoop API Reference

Base URL (Docker or Local): `http://127.0.0.1:18000`
Interactive OpenAPI / Swagger UI: `http://127.0.0.1:18000/docs`

## Endpoints Overview

| Method | Path | Auth | Purpose |
|---|---|---|---|
| `GET` | `/health` | Public | Liveness probe returning service name and version (`0.1.0`) |
| `GET` | `/ready` | Public | Readiness check covering SQL, vector store, object store, Redis, LLM, Langfuse, and metrics |
| `GET` | `/metrics` | Public | Prometheus-compatible metrics text |
| `GET` | `/demo/presets` | Public | Built-in live demo scenarios for UI and testing |
| `POST` | `/query` | Public | Full System 2 LangGraph pipeline (rules -> adaptive retrieval -> rerank -> generate -> NLI audit -> rewrite/learn) |
| `POST` | `/verify` | Public | Standalone NLI claim-to-context verification gate |
| `POST` | `/auth/login` | Public | Exchange email/password for a signed JWT Bearer token |
| `POST` | `/auth/register` | Public | Create a new `viewer` account |
| `GET` | `/auth/me` | Bearer | Return the currently signed-in user profile |
| `GET` | `/rules` | Public | List ontology/disambiguation rules |
| `POST` | `/rules` | Admin | Create or update an ontology rule |
| `PATCH` | `/rules/{rule_id}?active=true` | Admin | Enable or disable a rule |
| `DELETE` | `/rules/{rule_id}` | Admin | Delete a rule |
| `GET` | `/metadata` | Public | List Text-to-SQL catalog allowlists and row counts |
| `PUT` | `/metadata/{table_name}` | Admin | Update allowed/sensitive columns for a table |
| `POST` | `/ingest` | Admin | Upload and index a custom text document into MinIO, SQL, BM25, and Milvus |
| `POST` | `/seed` | Admin | Re-seed real Nobel dataset (`?force_download=true` to re-fetch online) |
| `GET` | `/logs` | Public | Inspect recent structured JSON logs from ring buffer |
| `GET` | `/audit-logs` | Public | Query persisted trace summaries from SQL store |

## Example 1: `POST /query` (PowerShell)

```powershell
$body = @{
  query = "quantum tunneling"
  max_retries = 2
  strict_mode = $true
  include_trace = $true
} | ConvertTo-Json

Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:18000/query" -ContentType "application/json" -Body $body | ConvertTo-Json -Depth 6
```

## Example 2: `POST /verify` (curl)

```bash
curl -X POST http://127.0.0.1:18000/verify \
  -H "Content-Type: application/json" \
  -d '{
    "claim_or_answer": "John Hopfield won the 2024 Nobel Prize in Chemistry for protein folding.",
    "query_context": "John Hopfield 2024 Nobel Prize",
    "strict_mode": true
  }'
```

## Example 3: Admin Login & Protected Metadata Update

```powershell
$login = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:18000/auth/login" -ContentType "application/json" -Body (@{
  email = "admin@veriloop.local"
  password = "VeriLoopAdmin!2026"
} | ConvertTo-Json)

$headers = @{ Authorization = "Bearer $($login.access_token)" }
Invoke-RestMethod -Uri "http://127.0.0.1:18000/auth/me" -Headers $headers
```
