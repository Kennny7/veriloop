# User Guide (Zero-Assumptions Step-by-Step)

This guide is written so that **anyone** — even without programming experience — can start VeriLoop by copying and pasting the exact commands below. Every single command includes its full prefix (for example, `uv run` is never omitted).

---

## Step 1: Open a Terminal in the VeriLoop Folder

1. Open **PowerShell** on Windows.
2. Paste this command and press **Enter**:

```powershell
cd C:\Users\ACER\Desktop\Self-Projects\VeriLoop
```

---

## Step 2: Check Required Tools

Run these two commands to make sure `uv` and `docker` are available:

```powershell
uv --version
docker --version
```

If either prints an error:
- Install `uv`: `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
- Install Docker Desktop: download from `https://www.docker.com/products/docker-desktop/`

---

## Step 3: Choose How You Want to Run VeriLoop

### Mode A: Quick Local Mode (No Docker Needed)

Best for trying the microservice immediately on a laptop.

1. Install Python dependencies:
   ```powershell
   uv sync --dev
   ```
2. Create your settings file (skip if `.env` already exists):
   ```powershell
   Copy-Item .env.example .env
   ```
3. Make sure `.env` has `VERILOOP_BACKEND_MODE=local` (for zero-Docker mode).
4. Download the real Nobel Prize dataset and index it:
   ```powershell
   uv run veriloop seed --force-download
   ```
5. Start the VeriLoop API server:
   ```powershell
   uv run veriloop serve
   ```
6. Open your web browser and visit:
   - API interactive page: `http://127.0.0.1:18000/docs`
   - Health check: `http://127.0.0.1:18000/health`

To stop the server, click inside the PowerShell window and press `Ctrl + C`.

---

### Mode B: Full Scalable Docker Mode (Recommended for Live Demo)

Best for showcasing YugabyteDB, Milvus, MinIO, Redis, Angular Dashboard, Langfuse, and ELK.

1. Open the **Docker Desktop** app and wait until the bottom status bar shows it is running.
2. Start the core scalable stack:
   ```powershell
   .\scripts\start-core.ps1
   ```
   Wait 1 to 2 minutes on the first run while Docker downloads container images and initializes YugabyteDB and Milvus.
3. Optional — start with **Langfuse** (LLM tracing) and **ELK** (centralized logs):
   ```powershell
   .\scripts\start-full.ps1
   ```
   Note: If Docker runs out of memory on Windows, open `C:\Users\<YOUR_NAME>\.wslconfig` and raise `memory=4GB` to `memory=10GB` (and `processors=4`), then restart Docker Desktop.
4. Load the real Nobel Prize dataset into YugabyteDB, Milvus, and MinIO:
   ```powershell
   uv run python scripts/download_dataset.py
   ```
   Or trigger seeding directly inside the running dashboard after signing in as Admin (`admin@veriloop.local` / `VeriLoopAdmin!2026`).
5. Open your web browser:
   - **Web Dashboard & Login:** `http://localhost:14200`
   - **API Swagger Docs:** `http://localhost:18000/docs`
   - **MinIO Storage Console:** `http://localhost:19001` (login: `minioadmin` / `minioadmin123`)
   - **YugabyteDB Admin UI:** `http://localhost:17000`
   - **Langfuse (if enabled):** `http://localhost:13000`
   - **Kibana ELK Logs (if enabled):** `http://localhost:15601`

To stop all Docker services safely (keeping your saved data):

```powershell
docker compose --profile full down
```

---

## Step 4: Exact CLI Commands Reference (Always Complete)

Every command below is safe to copy and paste exactly as written from inside `C:\Users\ACER\Desktop\Self-Projects\VeriLoop`:

| What You Want to Do | Exact Command to Paste |
|---|---|
| Check installed VeriLoop version | `uv run veriloop version` |
| Check backend database/LLM status | `uv run veriloop status` |
| Download fresh Nobel Prize + Wikipedia data | `uv run veriloop seed --force-download` |
| Re-index already downloaded local data | `uv run veriloop seed` |
| Start the API microservice | `uv run veriloop serve` |
| Start API with unlimited tokens and custom chunking | `uv run veriloop serve --token-mode unlimited --chunk-size 1500 --chunk-overlap 200` |
| Start API with auto-reload during coding | `uv run veriloop serve --reload` |
| Ask a question and see the full thinking trace | `uv run veriloop query "quantum tunneling"` |
| Ask a question and print raw JSON | `uv run veriloop query "recent AI prize winner" --json` |
| Verify whether a claim is true or hallucinated | `uv run veriloop verify "John Hopfield won the 2024 Nobel Prize in Chemistry." --context-query "John Hopfield 2024 Nobel Prize"` |
| View all learned & starter ontology rules | `uv run veriloop rules` |
| Run automated code quality checks | `uv run ruff check src tests scripts` |
| Run automated test suite | `uv run pytest -v` |
| Install optional real Hugging Face ML cross-encoders | `uv sync --extra ml` |

---

## Step 5: Optional — Enable the Web Dashboard Without Docker

If you want to preview the Angular dashboard locally while running `uv run veriloop serve`:

```powershell
cd C:\Users\ACER\Desktop\Self-Projects\VeriLoop\frontend
npm install
npm start
```

Then open `http://localhost:4200`. It proxies `/api` automatically to `http://127.0.0.1:18000`.

---

## Troubleshooting

- **"dockerDesktopLinuxEngine: The system cannot find the file specified":** Docker Desktop is not started yet. Open the Docker Desktop app and wait until it finishes starting.
- **"Port is already in use":** Run `Get-NetTCPConnection -State Listen -LocalPort 18000` to see which process holds that port, or change `VERILOOP_PORT` inside `.env`.
- **Slow LLM response or timeout:** VeriLoop automatically falls back to local Ollama (`qwen2.5:7b` on port `11434`) if the configured remote LLM server is busy or unreachable. Check `uv run veriloop status` to see which LLM endpoint is healthy.
- **Want to reset local database completely:** Delete `data\veriloop_local.db`, then run `uv run veriloop seed`.
