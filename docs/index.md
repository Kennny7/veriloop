# VeriLoop Documentation Hub

Welcome to the VeriLoop documentation. Every guide is written in plain, direct language with exact commands you can copy and paste.

## Where to Start

- **New to this project or not a developer?** Start with [User Guide](user-guide.md).
- **Preparing for a live presentation or evaluation?** Read [Services and Why](services-and-why.md) and [Demo Playbook](demo-playbook.md).
- **Want to understand the technical internals?** Read [Architecture](architecture.md) and [API Reference](api-reference.md).
- **Deploying with Docker or scaling to production?** Read [Deployment and Scaling](deployment-and-scaling.md), [Observability and Logging](observability-and-logging.md), and [Security and Auth](security-and-auth.md).

## Reading Order Map

<details>
<summary>Documentation Structure Tree</summary>

```text
docs/
|-- index.md                     # This navigation page
|-- user-guide.md                # Zero-assumptions command-by-command usage guide
|-- services-and-why.md          # Every tool/database, what it does, WHY we chose it, and ports
|-- architecture.md              # Expandable diagrams for Retrieval, NLI Audit, and LangGraph loop
|-- demo-playbook.md             # Live demonstration script with real queries and expected outputs
|-- api-reference.md             # REST endpoint catalog with curl and PowerShell examples
|-- deployment-and-scaling.md    # Docker profiles, WSL2 memory guide, vLLM GPU setup, scaling path
|-- observability-and-logging.md # Logs, ELK (Elasticsearch/Logstash/Kibana), Langfuse, metrics
`-- security-and-auth.md         # Authentication, RBAC roles, SQL guardrails, secrets handling
```

</details>

## Default Local URLs (When Running)

| Interface | URL | Notes |
|---|---|---|
| Angular Web Dashboard | `http://localhost:14200` | Live demo console, claim auditor, login, rules, metadata |
| FastAPI Swagger Docs | `http://localhost:18000/docs` | Interactive API tester (or `127.0.0.1:18000/docs` in local mode) |
| YugabyteDB Admin UI | `http://localhost:17000` | Only in Docker mode |
| MinIO Web Console | `http://localhost:19001` | Only in Docker mode |
| Milvus Health Check | `http://localhost:19091/healthz` | Only in Docker mode |
| Langfuse Tracing UI | `http://localhost:13000` | Only when `--profile langfuse` or `start-full.ps1` is run |
| Kibana Logs UI (ELK) | `http://localhost:15601` | Only when `--profile elk` or `start-full.ps1` is run |

## Demo Accounts (Local Development Only)

- **Administrator:** `admin@veriloop.local` / `VeriLoopAdmin!2026` (can edit metadata catalog, rules, ingest docs, re-seed data)
- **Viewer:** `demo@veriloop.local` / `VeriLoopDemo!2026` (read-only view of authenticated profile; can still run `/query` and `/verify` demos)

Always change these passwords in `.env` before deploying outside your own computer.
