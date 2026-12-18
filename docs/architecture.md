# VeriLoop Architecture

This document details how the four decoupled internal pipelines cooperate inside VeriLoop's `/query` and `/verify` endpoints.

## End-to-End Request Lifecycle

<details>
<summary>LangGraph State Machine Diagram (Mermaid)</summary>

```mermaid
stateDiagram-v2
    [*] --> AnalyzeAndRules
    AnalyzeAndRules --> AdaptiveRetrieve
    AdaptiveRetrieve --> Finalize: SQL guardrail blocked
    AdaptiveRetrieve --> RerankEvidence: Candidates fetched
    RerankEvidence --> GenerateDraft
    GenerateDraft --> AuditClaims
    AuditClaims --> Finalize: Grounded OR retries exhausted
    AuditClaims --> RewriteQuery: Contradicted / Unsupported AND retries left
    RewriteQuery --> AdaptiveRetrieve: Loop back with widened recall
    Finalize --> [*]
```

</details>

## Pillar 1: Accuracy in Content Fetch from DB

Standard RAG fails in two common situations:
1. **Short keyword queries** (for example, `"quantum tunneling"`): Embedding vectors lack sentence context, so strict distance cutoffs drop exact matches.
2. **Structured analytical questions** (for example, `"How many Physics laureates from USA won between 2015 and 2025?"`): Vector chunks cannot perform exact `COUNT` or `GROUP BY` math.

VeriLoop solves both before touching the LLM:

<details>
<summary>Adaptive Retrieval Decision Tree</summary>

```text
Incoming Query
  |-- Step 1: Match active ontology/disambiguation rules (Redis -> YugabyteDB)
  |     `-- Inject rule rewrite_hints & preferred_route if matched
  |
  |-- Step 2: Count meaningful tokens (stopwords removed)
  |     |-- <= 4 tokens (Short Query):
  |     |     |-- Widen vector threshold: 0.45 -> 0.25
  |     |     |-- Increase neighbor recall: top_k 6 -> 14
  |     |     `-- Shift RRF weights toward BM25 (0.45 dense / 0.55 BM25)
  |     `-- > 4 tokens (Normal/Complex Query):
  |           `-- Standard threshold (0.45), top_k 6, 0.60 dense / 0.40 BM25
  |
  |-- Step 3: Route Selection
  |     |-- Analytical/Count/SQL keywords -> hybrid_plus_sql
  |     |     `-- Text-to-SQL Guardrail (`sqlparse` + metadata catalog):
  |     |           |-- Block multi-statement, comments, DDL/DML keywords
  |     |           |-- Verify every table is in metadata_catalog
  |     |           |-- Verify every column is allowlisted & not sensitive
  |     |           `-- Execute in READ ONLY transaction with row LIMIT
  |     `-- Factual/Narrative -> hybrid (Milvus cosine + BM25 RRF fusion)
  |
  `-- Step 4: Cross-Encoder Reranking
        `-- Re-score fused candidates -> keep top 5 highest-signal chunks
```

</details>

## Pillar 2: Hallucination Reduction (NLI & Citation Auditor)

VeriLoop never returns an unchecked LLM draft. Every answer passes through a post-generation audit:

<details>
<summary>Claim Verification Flow (Mermaid)</summary>

```mermaid
flowchart TD
    D[LLM Draft Response] --> S[Claim Extractor]
    S --> C1[Claim 1]
    S --> C2[Claim 2]
    C1 --> NLI[NLI Verifier + Entity/Year/Category Guard]
    C2 --> NLI
    E[Exact DB Chunks & SQL Rows from Pillar 1] --> NLI

    NLI --> V1{Entailed >= 0.65?}
    V1 -->|Yes| KEEP[Keep Claim + Attach Chunk IDs]
    V1 -->|No, Contradicted >= 0.50| DROP[Flag CONTRADICTED & Strip]
    V1 -->|No, Neutral/Weak| UNSUP[Flag UNSUPPORTED & Strip]

    KEEP --> GATE[Strict Grounding Gate]
    DROP --> GATE
    UNSUP --> GATE

    GATE -->|All Entailed| OK[Status: grounded]
    GATE -->|Some Entailed| PART[Status: partially_grounded - Strip bad claims]
    GATE -->|Zero Entailed| REF[Status: insufficient_records - Safe Refusal]
```

</details>

The verifier supports three layers:
1. **Local NLI Cross-Encoder (`cross-encoder/nli-deberta-v3-small`)** when installed via `uv sync --extra ml` and `ML_MODELS_ENABLED=true`.
2. **Deterministic NLI Guard** checking exact token overlap, Nobel category mismatches, award year mismatches, explicit negations, and SQL numeric mismatches.
3. **LLM-Assisted NLI Judge** for semantic paraphrases that lexical checks cannot settle alone.

## Pillar 3: Thinking Updations (Self-Correcting Feedback Loop)

"Thinking updations" operate on two timescales:

1. **In-Flight (System 2, within a single request):**
   - When the NLI auditor flags `rejected` or `partially_grounded`, it emits a structured failure diagnosis (for example, `"missing explicit year range (e.g., 2024 2025)"` or `"category or year mismatch"`).
   - `rewrite_query` uses the LLM (with deterministic expansion fallbacks) to reformulate the search query.
   - Retrieval re-runs with progressively widened recall thresholds up to `MAX_THINKING_RETRIES`.
2. **Persistent (Cross-Request Memory):**
   - Whenever a request fails on iteration 1 and succeeds on iteration 2+, VeriLoop saves the pattern, rewrite hint, and preferred route into `ontology_rules` (YugabyteDB/SQLite) and invalidates the Redis cache.
   - Future queries with similar structure automatically receive that rule before retrieval even starts, turning multi-step recovery into fast single-pass accuracy.

## Real Public Dataset Schema

VeriLoop seeds real data from **Nobel Prize API v2.1** (`2000-2025`) enriched with **Wikipedia REST API** summaries for recent laureates.

<details>
<summary>Database Entity-Relationship Diagram (Mermaid)</summary>

```mermaid
erDiagram
    NOBEL_PRIZES ||--o{ PRIZE_AWARDS : contains
    LAUREATES ||--o{ PRIZE_AWARDS : receives
    NOBEL_PRIZES {
        string prize_id PK
        int award_year
        string category
        string category_fullname
        string date_awarded
        int prize_amount_adjusted
    }
    LAUREATES {
        string id PK
        string full_name
        string known_name
        string gender
        int birth_year
        string birth_country
        string birth_city
        boolean is_organization
        string wikipedia_url
        text biography_summary
    }
    PRIZE_AWARDS {
        string id PK
        string prize_id FK
        string laureate_id FK
        int award_year
        string category
        string portion
        text motivation
    }
    ONTOLOGY_RULES {
        string rule_id PK
        string pattern
        string rule_type
        text instruction
        text rewrite_hint
        string preferred_route
        int hit_count
        boolean active
    }
    METADATA_CATALOG {
        string table_name PK
        text description
        text allowed_columns_json
        text sensitive_columns_json
    }
```

</details>
