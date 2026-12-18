# Services We Use and Why

This document explains every single tool, database, and framework in VeriLoop in plain English: **what it does**, **why it belongs here**, and **what happens if you run without it**.

## Complete Service Table

| Service / Tool | Category | What It Does | Why We Chose It | Host Port |
|---|---|---|---|---|
| **Python 3.10+ & uv** | Language & Package Manager | Runs the backend gateway and locks every dependency in `uv.lock`. | `uv` installs Python environments 10-50x faster than `pip` and guarantees identical versions on every computer and CI runner. | - |
| **pyproject.toml** | Build & Project Config | Central definition of package name, version (`0.1.0`), CLI command (`veriloop`), lint rules, and test paths. | Modern Python standard replacing scattered `setup.py`, `requirements.txt`, and `.ini` files. | - |
| **FastAPI + Uvicorn** | Microservice Framework | Exposes `/query`, `/verify`, `/rules`, `/metadata`, `/auth`, `/health`, and auto-generated Swagger docs. | Very fast async Python API server with automatic input/output validation via Pydantic. | `18000` |
| **LangGraph** | Agentic Workflow Engine | Coordinates the cyclic "think, retrieve, verify, rewrite, loop back" state graph. | Standard pipelines only run left-to-right once. LangGraph natively models retry loops, conditional branches, and shared state. | In-process |
| **YugabyteDB** | Distributed SQL Database | Stores structured Nobel tables (for Text-to-SQL), metadata catalog, users, audit logs, and learned ontology rules. | Speaks standard PostgreSQL SQL so existing tools work unchanged, while scaling horizontally across multiple machines in production. | `15435` (YSQL), `17000` (UI), `19002` (TServer) |
| **Milvus** | Vector Database | Stores dense numerical embeddings of text chunks with HNSW indexing and metadata filtering. | Built for billion-scale semantic similarity search with strong performance and clean separation of compute and storage (uses MinIO + etcd). | `19530` (gRPC), `19091` (health) |
| **MinIO** | Object Storage (S3-compatible) | Stores raw uploaded documents, downloaded JSON dataset snapshots, and acts as Milvus's backing disk store. | Gives Amazon S3-compatible storage inside Docker without cloud fees or vendor lock-in. | `19000` (API), `19001` (Console) |
| **etcd** | Distributed Coordination Store | Stores cluster metadata and configuration state for Milvus. | Required companion service for Milvus standalone and distributed cluster deployments. | Internal only |
| **BM25 (`rank-bm25`)** | Lexical Keyword Search | Matches exact names, acronyms, years, and rare terms using classic term-frequency ranking. | Dense vectors can miss exact terms (like `"2024"` or `"CRISPR"`). Fusing BM25 with Milvus via Reciprocal Rank Fusion fixes short-query misses. | In-process |
| **Redis** | In-Memory Cache | Caches active ontology/disambiguation rules and hot lookups with fast TTL expiration. | Prevents hitting YugabyteDB on every single incoming query just to read the active rule list. | `16379` |
| **Cross-Encoder Reranker** | Precision Filtering | Re-scores top retrieved candidates together with the query (`ms-marco-MiniLM-L-6-v2` when `ml` extra enabled, lexical/RRF scorer otherwise). | Vector search optimizes speed/recall, not exact relevance. Reranking strips noisy chunks before the LLM sees them. | In-process |
| **NLI Cross-Encoder Auditor** | Hallucination Detector | Checks every claim against source DB rows as `entailed`, `contradicted`, or `unsupported`. | Prevents LLM hallucinations by verifying facts mathematically instead of blindly trusting LLM output. | In-process |
| **OpenAI-Compatible LLM / vLLM** | Language Model Serving | Generates grounded draft answers, rewrites failed queries, and assists SQL/NLI checks. | Decoupled via standard `/v1/chat/completions` API: works with remote Gemma/Llama servers, local Ollama, OpenAI, or self-hosted **vLLM** on NVIDIA GPUs. | `18080` (optional `gpu` profile) |
| **Ollama (`nomic-embed-text`)** | Local Embedding Model | Converts text into 768-dimensional semantic vectors locally without sending data to the cloud. | Fast, free, private local embeddings; also provides `qwen2.5:7b` / `llama3:8b` as an automatic fallback LLM if a remote server goes offline. | `11434` (host) |
| **Langfuse v2** | LLM Observability | Records per-request traces, pipeline spans, latency, retries, and `grounding_score` metrics. | Traditional web monitors only see HTTP 200 vs 500. Langfuse reveals *why* an LLM answer took 3 retries or lost grounding accuracy. | `13000` |
| **ELK Stack (Elasticsearch + Logstash + Kibana)** | Centralized Log Analytics | Collects structured JSON logs from VeriLoop (`Logstash`), indexes them (`Elasticsearch`), and visualizes/searches them (`Kibana`). | When running multiple API replicas in production, local `.log` files are unsearchable. ELK gives one central searchable log timeline. | `15000` (Logstash HTTP), `15044` (Beats), `19200` (ES), `15601` (Kibana) |
| **Angular 22 + Nginx** | Open-Source Web Frontend | Interactive live demo console, NLI claim inspector, login/auth page, metadata catalog editor, and rule manager. | Open-source, structured, strongly typed framework suitable for enterprise admin dashboards and authentication workflows. | `14200` |
| **Docker & Docker Compose** | Containerization | Packages every database, cache, API, UI, and observability service with fixed versions and health checks. | Eliminates "it works on my machine" issues and cleanly separates core, tracing, ELK, and GPU stacks using profiles. | - |
| **GitHub Actions** | CI / CD Automation | Runs Ruff lint, Pytest across Ubuntu/Windows and Python 3.10/3.12, Angular build, Docker checks, and tag-based releases. | Catches bugs automatically on every push and builds repeatable `v0.1.0`+ releases and Docker images. | - |

## Why We Also Support Local Fallback Mode

For unit tests, GitHub Actions CI runners, and quick laptops with low RAM, `VERILOOP_BACKEND_MODE=local` swaps external Docker services with zero-setup equivalents:

- YugabyteDB -> SQLite (`./data/veriloop_local.db`)
- Milvus -> In-memory NumPy cosine vector store
- MinIO -> Local folder (`./data/local_objects/`)
- Redis -> In-memory TTL dictionary
- Logstash -> Rotating local JSONL file (`./logs/veriloop.jsonl`)

The pipeline logic (`retrieval.py`, `auditor.py`, `memory.py`, `graph.py`) is **100% identical** in both modes.

## Why Non-Standard Host Ports Were Chosen

Before writing `docker-compose.yml`, we checked which TCP ports were already open on this Windows machine:

- Ports `5432`, `5433`, and `5434` were already occupied by local PostgreSQL services -> YugabyteDB YSQL was mapped to **`15435`**.
- Port `8000` is reserved for sibling microservice `smart-committer` -> VeriLoop API was mapped to **`18000`**.
- Port `11434` is used by local Ollama -> VeriLoop connects to Ollama on `11434` instead of replacing it.

All other Docker ports use clean `1xxxx` numbers (`13000`, `14200`, `15000`, `15044`, `15601`, `16379`, `17000`, `18080`, `19000`, `19001`, `19002`, `19091`, `19200`, `19530`) so they do not clash with typical local developer tools.
