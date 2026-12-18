$ErrorActionPreference = "Stop"

Write-Host "Checking Docker daemon..."
docker info | Out-Null

Write-Host "Starting VeriLoop core stack (YugabyteDB, Redis, MinIO, etcd, Milvus, API, UI)..."
docker compose up -d --build

Write-Host ""
Write-Host "Core services starting:"
Write-Host "  Web Dashboard UI : http://localhost:14200"
Write-Host "  FastAPI Gateway  : http://localhost:18000/docs"
Write-Host "  YugabyteDB UI    : http://localhost:17000"
Write-Host "  MinIO Console    : http://localhost:19001"
Write-Host "  Milvus Health    : http://localhost:19091/healthz"
