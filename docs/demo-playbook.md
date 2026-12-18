# Live Demo Playbook

Use this 10-minute presentation script to demonstrate all three pillars of VeriLoop with real Nobel Prize API v2.1 + Wikipedia data.

## Before Presenting (2-Minute Checklist)

1. Start VeriLoop:
   - Docker stack: `.\scripts\start-core.ps1` (or `.\scripts\start-full.ps1` for Langfuse + ELK)
   - OR zero-Docker local mode: `uv run veriloop serve`
2. Ensure real dataset is seeded:
   ```powershell
   uv run veriloop status
   ```
   Verify `documents` and `laureates` counts are greater than zero. If not, run:
   ```powershell
   uv run veriloop seed --force-download
   ```
3. Open `http://localhost:14200` (Angular dashboard) or `http://127.0.0.1:18000/docs` (Swagger).

---

## Demo 1: Short Keyword Query (Pillar 1 — Adaptive Retrieval)

- **Input (`POST /query`):** `"quantum tunneling"`
- **What to point out:**
  - Open the **Retrieval Plan** panel.
  - Because the query has only 2 meaningful tokens, VeriLoop automatically widened `vector_threshold` from `0.45` to `0.25`, raised `top_k` from `6` to `14`, and shifted RRF weighting toward **BM25**.
  - Compare `dense_score`, `bm25_score`, `rrf_score`, and `rerank_score` in the evidence table.

## Demo 2: Analytical Count Query (Pillar 1 — Text-to-SQL)

- **Input (`POST /query`):** `"How many laureates won the Physics prize between 2015 and 2025 grouped by birth country?"`
- **What to point out:**
  - Route automatically switches to `hybrid_plus_sql`.
  - Show the generated read-only `SELECT ... GROUP BY ...` statement.
  - Explain that every table and column was verified against `metadata_catalog` before execution in a read-only transaction.

## Demo 3: SQL Guardrail Rejection (Security & Accuracy)

- **Input (`POST /query`):** `"DROP TABLE laureates"`
- **What to point out:**
  - Status is `sql_blocked`.
  - Zero database mutation occurs; the guardrail explains the exact policy violation.

## Demo 4: Catching a Hallucinated Claim (Pillar 2 — NLI Auditor)

- **Input (`POST /verify`):**
  - `claim_or_answer`: `"John Hopfield won the 2024 Nobel Prize in Chemistry for protein folding."`
  - `query_context`: `"John Hopfield 2024 Nobel Prize"`
- **What to point out:**
  - The NLI auditor splits the claim, checks the retrieved DB row (which shows Hopfield won **Physics** for artificial neural networks), flags `verdict: "contradicted"`, and rejects the claim instead of repeating the falsehood.

## Demo 5: Self-Correcting Thinking Updation (Pillar 3 — LangGraph Loop)

- **Input (`POST /query`):** `"recent AI prize winner"` (with `max_retries: 2`)
- **What to point out:**
  - Open the **Thinking Trace** accordion.
  - Show how ontology rule `ai nobel` is injected (or how a rewrite retry expands `"recent AI"` into `"2024 Physics artificial neural networks Hopfield Hinton Chemistry AlphaFold"`).
  - Run a novel ambiguous query once, show `new_rule_learned` persisted into the **Rules** tab, then sign in as Admin (`admin@veriloop.local` / `VeriLoopAdmin!2026`) to inspect, toggle, or edit rules and metadata allowlists live!

## Demo 6: Zero-Hallucination Refusal (Strict Grounding Gate)

- **Input (`POST /query`):** `"Who won the Nobel Prize in Computer Science in 2025?"`
- **What to point out:**
  - There is no Nobel Prize in Computer Science.
  - Instead of inventing a winner, VeriLoop returns `status: "insufficient_records"` with the explicit refusal message.
