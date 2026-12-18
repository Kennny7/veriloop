# Deployment and Scaling Guide

VeriLoop is packaged with multi-profile Docker Compose so you can run on a modest laptop today and scale out across multiple nodes tomorrow.

## Docker Compose Profiles

| Profile Command | Services Started | Approximate RAM | Recommended Use |
|---|---|---|---|
| `docker compose up -d --build` | YugabyteDB, Redis, MinIO, etcd, Milvus, VeriLoop API, Angular UI | ~3.5 - 4.5 GB | Standard core scalable demo |
| `docker compose --profile langfuse up -d --build` | Core + Langfuse v2 + Langfuse Postgres | ~4.0 - 5.0 GB | Core plus LLM tracing dashboard |
| `docker compose --profile elk up -d --build` | Core + Elasticsearch + Logstash + Kibana | ~5.5 - 7.0 GB | Core plus centralized log search |
| `docker compose --profile langfuse --profile elk up -d --build` | Everything on CPU (`scripts/start-full.ps1`) | ~6.5 - 8.5 GB | Full production-style observability demo |
| `docker compose --profile gpu up -d` | Adds self-hosted **vLLM** (`Qwen/Qwen2.5-7B-Instruct`) | GPU VRAM >= 16 GB | Linux servers with NVIDIA CUDA GPUs |

## WSL2 Memory Tuning on Windows

Docker Desktop on Windows uses WSL2. On machines with 16-32 GB system RAM, check `C:\Users\<USER>\.wslconfig`:

```ini
[wsl2]
memory=10GB
processors=4
swap=4GB
```

After updating `.wslconfig`, run `wsl --shutdown` in PowerShell and reopen Docker Desktop.

## GPU Serving with vLLM vs Local Machine

Your current laptop uses Intel Iris Xe graphics (no NVIDIA CUDA GPU), so `vllm` cannot accelerate locally. Instead:
- Locally, `.env` connects to your reachable OpenAI-compatible LAN server (`LLM_BASE_URL`) and falls back automatically to local **Ollama** (`127.0.0.1:11434`).
- On a cloud/production GPU node (for example A10G, L4, A100, or H100), start `--profile gpu` and point `LLM_BASE_URL=http://vllm:8000/v1` and `LLM_MODEL=Qwen/Qwen2.5-7B-Instruct`.

## Dynamic LLM Profiling & Adaptive Token / Chunking Mode

VeriLoop automatically probes whichever LLM endpoint you connect to (`GET /v1/models` for llama.cpp `meta.n_ctx` and vLLM `max_model_len`, or Ollama `POST /api/show`) and adapts its settings at runtime:

| Detected Context Window | Default Token Mode (`LLM_TOKEN_MODE=auto`) | Per-Chunk Evidence Slice | Auto Chunk Size / Overlap |
|---|---|---|---|
| `>= 65,536` (e.g. Gemma-4 262K, GPT-4o 128K) | `unlimited` (`max_tokens` omitted) | `3200` chars | `1500 / 200` |
| `16,384 – 65,535` (e.g. Qwen2.5 32K) | `unlimited` at `>= 32,768`, else `fixed` (`1024`) | `1800` chars | `1100 / 160` |
| `< 16,384` (e.g. Llama 3 8K) | `fixed` (`1024` or `LLM_MAX_TOKENS`) | `900` chars | `700 / 100` |

To force full unlimited output and exact chunking (similar to `--token-mode unlimited --chunk-size 1500 --chunk-overlap 200`), set in `.env`:

```ini
LLM_TOKEN_MODE=unlimited
LLM_MAX_TOKENS=0
CHUNK_SIZE=1500
CHUNK_OVERLAP=200
```

Or pass flags directly:

```powershell
uv run veriloop serve --token-mode unlimited --chunk-size 1500 --chunk-overlap 200
```

Every dynamic change is logged transparently under `llm_profile_adapted` (baseline -> adapted values and reason), `llm_profile_switched` (when switching between primary and fallback models), and `document_ingested` (effective `chunk_size` and `chunk_overlap`). You can also inspect the active profile at `GET /ready` or `uv run veriloop status`.

## Horizontal Scaling Architecture

<details>
<summary>Production Multi-Node Scaling Diagram (Mermaid)</summary>

```mermaid
flowchart TB
    LB[Load Balancer / Ingress] --> A1[VeriLoop API Replica 1]
    LB --> A2[VeriLoop API Replica 2]
    LB --> A3[VeriLoop API Replica N]

    A1 & A2 & A3 --> R[(Redis Cluster / Sentinel)]
    A1 & A2 & A3 --> YB[(YugabyteDB 3-Node RF3 Cluster)]
    A1 & A2 & A3 --> MV[(Milvus Distributed Cluster)]
    MV --> S3[(MinIO / S3 Object Storage)]
    A1 & A2 & A3 --> VL[vLLM / Triton GPU Pool]
    A1 & A2 & A3 --> OBS[Langfuse + ELK Stack]
```

</details>

Because `veriloop-api` is **stateless** (all state lives in YugabyteDB, Milvus, MinIO, and Redis), you can scale replicas linearly with `docker compose up -d --scale veriloop-api=3` behind Nginx/Traefik or deploy directly on Kubernetes.
