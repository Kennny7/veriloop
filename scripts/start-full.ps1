$ErrorActionPreference = "Stop"

Write-Host "Checking Docker daemon..."
docker info | Out-Null

Write-Host "Note: Running full stack (Core + Langfuse + ELK) needs ~8-10 GB WSL2 memory in ~/.wslconfig."
docker compose --profile langfuse --profile elk up -d --build

Write-Host ""
Write-Host "Full services starting:"
Write-Host "  Web Dashboard UI : http://localhost:14200"
Write-Host "  FastAPI Gateway  : http://localhost:18000/docs"
Write-Host "  Langfuse UI      : http://localhost:13000"
Write-Host "  Kibana (ELK)     : http://localhost:15601"
Write-Host "  Elasticsearch    : http://localhost:19200"
Write-Host "  YugabyteDB UI    : http://localhost:17000"
Write-Host "  MinIO Console    : http://localhost:19001"
