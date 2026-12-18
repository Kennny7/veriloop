<div align="center">
  <img src="assets/veriloop-icon.svg" alt="VeriLoop Icon" width="84" height="84" />
  <h1>VeriLoop</h1>
  <p><strong>Adaptive Agentic RAG, NLI Verification &amp; Self-Correcting Reasoning Loop</strong></p>
  <p>
    <a href="docs/user-guide.md">User Guide</a> &bull;
    <a href="https://github.com/Kennny7/evalgrid">EvalGrid</a> &bull;
    <a href="https://github.com/Kennny7/schemapulse">SchemaPulse</a> &bull;
    <a href="LICENSE">MIT License</a>
  </p>
</div>

**Version:** `v0.1.0` | **License:** MIT | **Stack:** FastAPI, LangGraph, YugabyteDB, Milvus, MinIO, Redis, Langfuse, ELK, Angular

VeriLoop is a standalone **Adaptive Agentic RAG & Verification Gateway** that sits between any LLM application and your databases. It implements three core pillars in a single reusable API layer:

1. **Accuracy in Content Fetch from DB (Adaptive Retrieval Engine):** Tunes vector distance thresholds, top-K recall, and hybrid dense + BM25 weighting dynamically from query length and complexity; reranks broad candidate sets before generation; and routes structured count/join questions through a read-only Text-to-SQL engine validated against a metadata catalog.
2. **Hallucination Reduction (NLI & Citation Auditor):** Splits every draft LLM answer into atomic factual claims, checks each claim against exact retrieved database records using Natural Language Inference (NLI), strips contradicted or unsupported claims, or refuses with an explicit `Insufficient database records` fallback.
3. **Thinking Updations (Self-Correcting Feedback Loop):** Runs a stateful System 2 loop inside LangGraph. When the auditor rejects a draft, VeriLoop logs the failure reason, rewrites the search query, re-fetches evidence, and persists recovered query patterns into YugabyteDB and Redis so future similar queries improve automatically.

---

## Quick Start (3 Steps)

If you have never used Python or Docker before, follow the full beginner guide in [docs/user-guide.md](docs/user-guide.md).

### Option A: Zero-Docker Local Mode (Fastest for Demo & Testing)

```powershell
# 1. Install dependencies into a local environment
uv sync --dev

# 2. Copy the environment file (already configured in this workspace)
Copy-Item .env.example .env

# 3. Download real Nobel Prize + Wikipedia data and start the API
uv run veriloop seed --force-download
uv run veriloop serve
```

Open `http://127.0.0.1:18000/docs` for the interactive Swagger API page.

### Option B: Full Scalable Docker Stack

```powershell
# Core scalable stack (YugabyteDB, Redis, MinIO, etcd, Milvus, API, Angular UI)
.\scripts\start-core.ps1

# Full stack including Langfuse tracing and ELK (Elasticsearch, Logstash, Kibana)
.\scripts\start-full.ps1
```

Open `http://localhost:14200` for the VeriLoop Web Dashboard and Authentication Console.

---

## Expandable Architecture Overview

<details>
<summary>High-Level System Flow Diagram (Mermaid)</summary>

```mermaid
flowchart LR
    U[User / Client App] --> UI[Angular Dashboard :14200]
    U --> API[VeriLoop FastAPI Gateway :18000]
    UI --> API

    API --> G[LangGraph System 2 Orchestrator]
    G --> MEM[(Rule Memory: YugabyteDB + Redis)]
    G --> RET[Pillar 1: Adaptive Retrieval Engine]
    RET --> MIL[(Milvus Vector DB :19530)]
    RET --> BM25[BM25 Lexical Index]
    RET --> SQL[(YugabyteDB YSQL :15435)]
    MIL --> MIN[(MinIO Object Store :19000)]

    RET --> RR[Cross-Encoder Reranker]
    RR --> LLM[OpenAI-Compatible LLM / vLLM]
    LLM --> AUD[Pillar 2: NLI & Citation Auditor]
    AUD -->|Pass| OUT[Grounded Answer + Trace]
    AUD -->|Fail & retries left| RW[Pillar 3: Query Rewriter]
    RW --> RET
    AUD -->|Recovered on retry| MEM

    API --> LF[Langfuse Tracing :13000]
    API --> LS[Logstash :15000]
    LS --> ES[(Elasticsearch :19200)]
    ES --> KB[Kibana :15601]
```

</details>

<details>
<summary>Block Architecture Breakdown</summary>

```text
+-----------------------------------------------------------------------+
|                         CLIENT / DEMO LAYER                           |
|   Angular Dashboard (:14200)  |  CLI (`uv run veriloop`)  |  REST API |
+-----------------------------------------------------------------------+
                                   |
                                   v
+-----------------------------------------------------------------------+
|                     VERILOOP GATEWAY (:18000)                         |
|  FastAPI + JWT/RBAC Auth + Structured JSON Logging + Prometheus       |
|                                                                       |
|  [Pillar 1: Retrieval] -> [Pillar 2: NLI Audit] -> [Pillar 3: Memory] |
|   - Token Analyzer         - Claim Splitter         - Retry Rewriter  |
|   - Hybrid RRF (Vec+BM25)  - Entailment Check       - Rule Store      |
|   - Reranker               - Contradiction Guard    - Prompt Inject   |
|   - SQL Guardrail          - Grounding Gate                           |
+-----------------------------------------------------------------------+
          |                         |                         |
          v                         v                         v
+-------------------+   +-----------------------+   +-------------------+
|   DATA LAYER      |   |   MODEL / LLM LAYER   |   |  OBSERVABILITY    |
| YugabyteDB :15435 |   | Gemma / Llama / Qwen  |   | Langfuse :13000   |
| Milvus     :19530 |   | Ollama Embed :11434   |   | Logstash :15000   |
| MinIO      :19000 |   | vLLM (GPU profile)    |   | Elastic  :19200   |
| Redis      :16379 |   | Optional ML Reranker  |   | Kibana   :15601   |
+-------------------+   +-----------------------+   +-------------------+
```

</details>

<details>
<summary>Project Directory Tree</summary>

```text
VeriLoop/
|-- README.md                       # Entry point linking all guides
|-- LICENSE                         # MIT License
|-- pyproject.toml                  # uv package metadata, CLI entrypoint, Ruff & Pytest config
|-- uv.lock                         # Exact reproducible dependency lockfile
|-- Dockerfile                      # Multi-stage production container for FastAPI gateway
|-- docker-compose.yml              # Scalable stack (core, langfuse, elk, gpu profiles)
|-- .env.example                    # Safe environment configuration template
|-- .github/workflows/
|   |-- ci.yml                      # Cross-OS lint, test, Angular build, and Docker check
|   `-- release.yml                 # Tag-triggered v* release, wheels, GHCR images, GitHub Release
|-- data/seed/                      # Cached real Nobel Prize API v2.1 + Wikipedia dataset
|-- infra/
|   |-- postgres/init-metadata.sql  # YugabyteDB/PostgreSQL relational & governance schema
|   |-- logstash/pipeline/          # Logstash HTTP/Beats ingestion config for ELK
|   `-- kibana/README.md            # Kibana data view and filter guide
|-- scripts/
|   |-- download_dataset.py         # Downloads real Nobel Prize + Wikipedia snapshot
|   |-- start-core.ps1              # One-command Windows starter (core Docker stack)
|   `-- start-full.ps1              # One-command Windows starter (core + Langfuse + ELK)
|-- src/veriloop/
|   |-- api/app.py                  # FastAPI endpoints (/query, /verify, /rules, /metadata, /auth)
|   |-- cli.py                      # Command-line interface (`veriloop`)
|   |-- auth.py                     # bcrypt hashing, JWT issuance, RBAC guards
|   |-- config.py                   # Pydantic Settings loader
|   |-- logging_setup.py            # Structured JSON logs + ring buffer + Logstash HTTP shipper
|   |-- telemetry.py                # Langfuse tracer + Prometheus counters
|   |-- llm/client.py               # OpenAI-compatible client with automatic fallback
|   |-- storage/                    # YugabyteDB/SQLite, Milvus/cosine, BM25, MinIO, Redis, Embeddings
|   |-- pipelines/                  # retrieval.py, auditor.py, memory.py, graph.py (LangGraph)
|   `-- ingestion/nobel_loader.py   # Real public dataset downloader and multi-store indexer
|-- frontend/                       # Angular 22 open-source live demo & auth-protected admin UI
|-- tests/                          # Automated unit & integration tests (Pytest)
`-- docs/                           # Beginner-friendly documentation suite
```

</details>

---

## Documentation Directory

| Guide | Who Should Read It | Description |
|---|---|---|
| [docs/index.md](docs/index.md) | Everyone | Navigation map for all guides and quick answers |
| [docs/user-guide.md](docs/user-guide.md) | Beginners & non-technical users | Every single command step-by-step (never skips `uv run` or setup steps) |
| [docs/services-and-why.md](docs/services-and-why.md) | Presenters & reviewers | Plain-English list of every service, what it does, why it was chosen, and port map |
| [docs/architecture.md](docs/architecture.md) | Engineers & evaluators | Deep dive into the three pillars with expandable Mermaid, block, and tree diagrams |
| [docs/demo-playbook.md](docs/demo-playbook.md) | Live presenters | Exact click-by-click and copy-paste script demonstrating all three pillars |
| [docs/api-reference.md](docs/api-reference.md) | API integrators | Endpoint contracts with PowerShell and curl examples |
| [docs/deployment-and-scaling.md](docs/deployment-and-scaling.md) | DevOps & scaling | Docker Compose profiles, WSL2 RAM sizing, vLLM GPU mode, horizontal scaling |
| [docs/observability-and-logging.md](docs/observability-and-logging.md) | Operators & auditors | Structured JSON logs, ELK Kibana queries, Langfuse traces, Prometheus metrics |
| [docs/security-and-auth.md](docs/security-and-auth.md) | Security reviewers | JWT/RBAC auth, read-only SQL guardrails, secret management |

---

## License

MIT License. See [LICENSE](LICENSE).
