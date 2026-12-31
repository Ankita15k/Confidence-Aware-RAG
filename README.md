<div align="center">

# Confidence-Aware Retrieval-Augmented Generation (RAG)

**Evidence-first question answering with five-indicator confidence scoring, bounded adaptive retrieval, calibrated abstention, and verifiable source citations.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20%7C%20CUDA-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![Tailwind CSS](https://img.shields.io/badge/Tailwind%20CSS-4-06B6D4?logo=tailwindcss&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-IndexIDMap2-0081FB)
![Tests](https://img.shields.io/badge/Tests-127%20passed-22c55e)
![Reproducibility](https://img.shields.io/badge/Reproducibility-PASS-22c55e)
![Lint](https://img.shields.io/badge/ESLint-0%20errors-22c55e)

</div>

---

> **Research Integrity:** Every metric reported in this README comes directly from a saved, reproducible experiment run (`experiments/runs/2026-12-31_125802_squad_v2_val_strat20_e1_e2_e3/`). Preliminary pilot findings are labeled honestly with their sample size and current limitations.

---

## Table of Contents

- [Overview](#overview)
- [Key Highlights](#key-highlights)
- [Preliminary Benchmark Results (SQuAD 2.0 Pilot)](#preliminary-benchmark-results-squad-20-pilot)
- [System Architecture](#system-architecture)
- [Core Research Methodology](#core-research-methodology)
  - [Three Comparative Strategies](#three-comparative-strategies)
  - [Five-Indicator Confidence Score](#five-indicator-confidence-score)
  - [Bounded Adaptive Retrieval & Abstention](#bounded-adaptive-retrieval--abstention)
- [Web Application Studio](#web-application-studio)
- [Repository Structure](#repository-structure)
- [Quick Start](#quick-start)
- [Testing, Reproducibility & Benchmarking](#testing-reproducibility--benchmarking)
- [REST API Reference](#rest-api-reference)
- [Implementation Roadmap Status](#implementation-roadmap-status)
- [Documentation](#documentation)
- [Team & Academic Context](#team--academic-context)

---

## Overview

Conventional Retrieval-Augmented Generation (RAG) systems rely heavily on raw vector similarity scores to retrieve context for a Large Language Model (LLM). High semantic similarity does **not** guarantee that retrieved passages actually answer the question, agree with each other, or cover multi-part requirements — often causing fluent hallucinations.

**Confidence-Aware RAG** centers the entire pipeline on a single question:

> *Does the retrieved evidence contain enough relevant and reliable information to support an answer?*

Instead of blindly forwarding top-K chunks to an LLM, the system:
1. Evaluates retrieved evidence across **five independent quality indicators** (`S`, `R`, `A`, `C`, `Q`).
2. Computes a normalized **composite confidence score** with explicit decision diagnostics.
3. Expands retrieval **adaptively and boundedly** ($K \rightarrow \min(2K, K_{\max})$) when initial evidence is weak.
4. **Explicitly abstains** when evidence remains insufficient or unreliable — skipping unnecessary LLM generation.
5. Generates **source-grounded answers** with post-generation **`[Source N]` citation validation**.

---

## Key Highlights

- **Full-stack working prototype:** FastAPI backend, SQLite persistence, FAISS `IndexIDMap2(IndexFlatIP)` vector store with SHA-256 corpus manifests, and a responsive React 19 + Tailwind CSS 4 + Lucide React research studio.
- **Fair 3-way research harness:** Evaluates **Traditional (E1)**, **Fixed-Threshold (E2)**, and **Confidence-Aware (E3)** strategies over the exact same corpus, embeddings, config, and metrics.
- **Grounded LLM generation:** Lazy-loaded `Qwen/Qwen2.5-0.5B-Instruct` with an 8-rule grounding prompt and automated citation verification flagging unknown `[Source N]` IDs.
- **Evaluation, calibration & ablation ready:** `Precision@K`, `Recall@K`, `MRR`, `NDCG@K`, `EM`, `Token F1`, `Abstention Rate`, `Selective Risk`, `Answer Support Rate`, Platt scaling (`ECE` / `Brier Score`), and component-wise ablations.
- **Verified quality:** **`127` passing backend unit & integration tests**, **0 ESLint errors**, clean Vite production build, and `scripts/check_reproducibility.py` passing on Python `3.12.3`.

---

## Preliminary Benchmark Results (SQuAD 2.0 Pilot)

Stratified sample of **20 SQuAD 2.0 validation queries** (`10` answerable + `10` unanswerable, `random_seed = 42`, commit `4cd2480`) searched against the **complete `1,204`-context validation corpus** (`enable_generation = False`, untuned provisional weights):

| Strategy | Precision@5 | Recall@5 | MRR | NDCG@5 | Abstention Rate | Mean Rounds | Mean Context (chars) | Mean Retrieval Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **E1 — Traditional RAG** | `0.180` | `0.900` | `0.850` | `0.863` | `0.0%` | `1.00` | `3,841.95` | `5.15 ms` |
| **E2 — Threshold RAG** ($\tau = 0.55$) | `0.160` | `0.800` | `0.750` | `0.763` | `35.0%` | `1.00` | `1,187.60` | `4.95 ms` |
| **E3 — Confidence-Aware RAG** ($T = 0.65$) | `0.180` | `0.900` | `0.850` | `0.863` | `30.0%` | `1.60` | `7,527.10` | `24.49 s` |

### Key Measured Findings
- **Retrieval quality preserved:** Fixed similarity thresholding (**E2**) lost **10 percentage points** on `Recall@5`, `MRR`, and `NDCG@5`, while **E3** preserved full baseline retrieval (`0.900 / 0.850 / 0.863`).
- **Positive confidence separation (even untuned):** E3 mean composite confidence was **`0.7162`** on answerable queries vs. **`0.6590`** on unanswerable queries (`+0.0572` gap).
- **Documented CPU trade-off:** 1-round E3 queries ran in **`2.47–7.85 s`**, whereas 3-round expansions (`5 → 10 → 20`) ran in **`63–84 s`** due to pairwise NLI scoring on CPU.

> Full confusion matrix, latency profile, limitations, and next-step experiments are documented in the **[Research Paper Draft](docs/research_paper_draft.md)**.

---

## System Architecture

```mermaid
flowchart TB
    %% Styling — high contrast on both light and dark GitHub themes
    classDef client fill:#eef2ff,stroke:#4f46e5,stroke-width:1.5px,color:#1e1b4b
    classDef api fill:#ecfeff,stroke:#0891b2,stroke-width:1.5px,color:#164e63
    classDef store fill:#fef3c7,stroke:#d97706,stroke-width:1.5px,color:#78350f
    classDef ml fill:#f5f3ff,stroke:#7c3aed,stroke-width:1.5px,color:#4c1d95
    classDef gate fill:#fff1f2,stroke:#e11d48,stroke-width:1.5px,color:#881337
    classDef accept fill:#ecfdf5,stroke:#059669,stroke-width:1.5px,color:#064e3b
    classDef eval fill:#f1f5f9,stroke:#475569,stroke-width:1.5px,color:#0f172a

    subgraph Client["Presentation Layer — React 19 + Tailwind CSS 4"]
        UI["Research Studio UI<br/>Dashboard • Documents • Ask & Verify • Research Lab"]
    end

    subgraph API["API Layer — FastAPI (/api/*) + Pydantic v2"]
        RD["/api/documents/*<br/>Upload • List • Delete • Index"]
        RQ["/api/query<br/>E1 / E2 / E3 Execution"]
        RE["/api/experiments/*<br/>Run • List • Inspect"]
    end

    subgraph Ingest["Document Ingestion & Indexing Pipeline"]
        direction LR
        VAL["PDF / TXT<br/>Validation"] --> EXT["PyMuPDF / UTF-8<br/>Extraction"]
        EXT --> CHK["Chunking +<br/>Provenance"]
        CHK --> EMB_D["all-MiniLM-L6-v2<br/>Embeddings"]
    end

    subgraph Storage["Persistent Storage & Artifacts"]
        SQL[("SQLite DB<br/>documents • chunks • experiments")]
        FAISS[("FAISS IndexIDMap2<br/>+ SHA-256 Manifest")]
    end

    subgraph Query["Online Query & Evidence Verification Pipeline"]
        direction TB
        QE["Query Embedding<br/>(all-MiniLM-L6-v2)"] --> RET["Top-K Semantic Retrieval"]
        RET --> STRAT{"Selected Strategy"}

        STRAT -->|"E1 Traditional"| GEN
        STRAT -->|"E2 Threshold (sim ≥ τ)"| TCHECK{"Any chunk<br/>clears τ?"}
        TCHECK -->|"Yes"| GEN
        TCHECK -->|"No"| ABS

        STRAT -->|"E3 Confidence-Aware"| CONF["5-Indicator Confidence Engine<br/>S: Cosine • R: ms-marco Cross-Enc<br/>A: DeBERTa NLI • C: Coverage • Q: Stability"]
        CONF --> DEC{"Sufficient?<br/>C ≥ T & guards"}
        DEC -->|"No & K < Kmax"| EXP["Expand & Deduplicate<br/>K ← min(2K, Kmax)"]
        EXP --> RET
        DEC -->|"No & exhausted"| ABS["Explicit Abstention<br/>(Skips LLM Generation)"]
        DEC -->|"Yes"| GEN["Grounded Generation<br/>Qwen2.5-0.5B-Instruct<br/>+ Citation Validator"]
    end

    subgraph Eval["Evaluation & Reproducibility Harness"]
        HARN["Shared Runner & Metrics<br/>P@K • R@K • MRR • NDCG • EM/F1<br/>Selective Risk • Platt ECE/Brier • Ablations"]
        RUNS[("experiments/runs/*<br/>config • env • predictions • metrics")]
        HARN --> RUNS
    end

    UI -->|"HTTP / JSON"| RD
    UI -->|"HTTP / JSON"| RQ
    UI -->|"HTTP / JSON"| RE

    RD --> VAL
    CHK --> SQL
    EMB_D --> FAISS
    RD -.->|"Delete -> Rebuild"| FAISS

    RQ --> QE
    FAISS <--> RET

    ABS -->|"abstained: true + reason"| UI
    GEN -->|"answer + [Source N] + scores"| UI

    RE --> HARN
    HARN --> SQL
    HARN -.->|"Evaluates"| Query

    class UI client
    class RD,RQ,RE api
    class SQL,FAISS,RUNS store
    class VAL,EXT,CHK,EMB_D,QE,RET,CONF,EXP ml
    class STRAT,TCHECK,DEC,ABS gate
    class GEN accept
    class HARN eval
```

---

## Core Research Methodology

### Three Comparative Strategies

| ID | Strategy | Behavior | Abstention Gate |
| :---: | :--- | :--- | :--- |
| **E1** | **Traditional RAG** | Fixed top-$K$ retrieval passed straight to generator. | Only on empty index. |
| **E2** | **Fixed-Threshold RAG** | Retains only chunks with cosine similarity $\ge \tau$. | When no chunk clears $\tau$. |
| **E3** | **Confidence-Aware RAG** | Scores 5 indicators, expands $K$ adaptively, validates sufficiency. | When confidence $< T$ at $K_{\max}$, max rounds, or no new unique chunks. |

### Five-Indicator Confidence Score

Given query $q$ and retrieved evidence set $E = \{e_1, \dots, e_n\}$:

$$C(E, q) = w_1 S + w_2 R + w_3 A + w_4 C + w_5 Q, \qquad w_i \ge 0,\; \sum_{i=1}^{5} w_i = 1$$

| Symbol | Indicator | Backing Model / Method | Provisional Weight |
| :---: | :--- | :--- | :---: |
| **`S`** | **Semantic Similarity** | Normalized FAISS cosine similarity (`all-MiniLM-L6-v2`) | `0.20` |
| **`R`** | **Evidence Relevance** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `0.25` |
| **`A`** | **Evidence Agreement** | `cross-encoder/nli-deberta-v3-small` pairwise NLI (deduplicated) | `0.20` |
| **`C`** | **Evidence Coverage** | Facet support fraction *(reuses `R` scores when query is a facet)* | `0.20` |
| **`Q`** | **Retrieval Stability** | Jaccard overlap across query variants *(renormalized if omitted)* | `0.15` |

> **Important:** $C(E, q)$ is a composite reliability indicator — **not** a calibrated probability of factual correctness. Calibration (`PlattCalibrator` in `experiments/evaluation/calibration.py`) is fitted on a held-out validation split before interpreting ECE or Brier Score.

### Bounded Adaptive Retrieval & Abstention

- Deduplicates passages by `chunk_id` / `evidence_id` across expansion rounds.
- Stops early if expansion returns no new unique passages (`stopped_no_new_items`).
- Supports `max_rounds`, `min_relevance`, and `min_coverage` sufficiency safeguards.
- Returns explicit `abstained`, `evidence_status` (`"sufficient"` | `"insufficient"`), `decision_reason`, and `retrieval_rounds`.

---

## Web Application Studio

Built with **React 19**, **Vite 8**, **Tailwind CSS 4**, and **Lucide React**:

| Route | Page | Features |
| :--- | :--- | :--- |
| `/` | **Dashboard** | Live backend health, document/chunk/experiment KPIs, E1/E2/E3 comparison cards, 5-indicator overview |
| `/documents` | **Document Library** | Drag-and-drop PDF/TXT uploader (10 MB validation), chunk inspector modal, **Rebuild FAISS Index**, delete with automatic vector purge & rebuild |
| `/query` | **Ask & Verify** | Strategy switcher (`E1`/`E2`/`E3`), collapsible parameter sliders, explicit abstention banner, citation validity badge, timing/rounds pills, radial SVG **Confidence Gauge** + 5-indicator bars, source provenance cards |
| `/experiments` | **Research Lab** | Launch E1/E2/E3 evaluations from the UI, browse saved runs, compare `Precision@5`, `Recall@5`, `MRR`, `NDCG@5`, `Abstention Rate`, rounds, and mean latency |

---

## Repository Structure

```text
confidence-aware-rag/
├── backend/
│   ├── app/
│   │   ├── main.py                         # FastAPI entry point, CORS, lifespan, /api mounts
│   │   ├── api/
│   │   │   ├── routes_documents.py         # Upload, list, get chunks, delete, rebuild index
│   │   │   ├── routes_query.py             # E1/E2/E3 query execution + abstention + citations
│   │   │   └── routes_experiments.py       # Run, list, and inspect evaluation runs
│   │   ├── core/
│   │   │   ├── config.py                   # Paths, upload limits, Qwen generation config
│   │   │   └── logging_config.py           # Structured application logging
│   │   ├── schemas/
│   │   │   └── api.py                      # Pydantic request/response contracts
│   │   ├── services/
│   │   │   ├── ingestion.py                # PDF/TXT validation & extraction
│   │   │   ├── chunking.py                 # Configurable chunking + provenance
│   │   │   ├── pipeline.py                 # Ingestion -> chunking orchestration
│   │   │   ├── database.py                 # SQLite documents, chunks & experiments store
│   │   │   ├── embeddings.py               # Sentence Transformers wrapper
│   │   │   ├── vector_store.py             # FAISS IndexIDMap2 save/load & validation
│   │   │   ├── index_manager.py            # Active store cache + SHA-256 index manifests
│   │   │   ├── retrieval.py                # Indexing & semantic retrieval interface
│   │   │   ├── confidence_components.py    # Individual S, R, A, C, Q scorers
│   │   │   ├── confidence.py               # Composite score + weight renormalization
│   │   │   ├── adaptive.py                 # Bounded adaptive controller & abstention
│   │   │   └── generation.py               # Qwen2.5-0.5B-Instruct + citation validation
│   │   └── strategies/
│   │       ├── traditional.py              # E1: Traditional RAG
│   │       ├── threshold.py                # E2: Fixed similarity-threshold RAG
│   │       └── confidence_aware.py         # E3: Confidence-Aware RAG
│   └── tests/                              # 127 passing unit & integration tests (pytest)
├── frontend/                               # React 19 + Vite 8 + Tailwind CSS 4 Studio
├── experiments/
│   ├── configs/base.yaml                   # Shared model, threshold & weight configuration
│   ├── evaluation/
│   │   ├── metrics.py                      # Retrieval, EM/F1, reliability & calibration metrics
│   │   ├── calibration.py                  # Platt scaling calibrator
│   │   ├── ablation.py                     # Component-wise ablation config builder
│   │   └── runner.py                       # Shared E1/E2/E3 harness + manifest persistence
│   └── runs/                               # Saved reproducible run outputs (git-ignored)
├── scripts/
│   ├── normalize_squad.py / validate_squad.py
│   ├── normalize_nq.py / validate_nq.py
│   ├── check_reproducibility.py            # Environment, package & config verifier
│   └── run_squad_benchmark.py              # Stratified SQuAD 2.0 E1/E2/E3 runner
├── reports/
│   ├── dataset_summary.md                  # Dataset split counts & validation report
│   └── checksums/raw_datasets.sha256       # Raw dataset SHA-256 checksums
├── docs/
│   ├── SRS_RAG.md                          # Software Requirements Specification v1.0
│   ├── Confidence_Aware_RAG_Implementation_Handbook.md
│   └── research_paper_draft.md             # Formatted manuscript draft with pilot results
├── .env.example                            # Environment variable template
├── requirements-lock.txt                   # Locked Python environment freeze
└── README.md
```

---

## Quick Start

### 1. Environment Configuration
```bash
cp .env.example .env
```

### 2. Start the FastAPI Backend (Terminal 1)
```bash
cd /home/ankita/confidence-aware-rag
.venv/bin/uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```
- Interactive Swagger UI: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/api/health`

### 3. Start the React Studio (Terminal 2)
```bash
export PATH=/home/ankita/.nvm/versions/node/v26.15.1/bin:$PATH
cd /home/ankita/confidence-aware-rag/frontend
npm install
npm run dev
```
- Web UI: `http://localhost:5173` *(Vite proxies `/api` directly to port `8000`)*

---

## Testing, Reproducibility & Benchmarking

```bash
# Run full backend unit + end-to-end integration test suite (127 tests)
.venv/bin/pytest -q

# Verify Python environment, packages, configs, and dataset checksums
.venv/bin/python scripts/check_reproducibility.py

# Run stratified SQuAD 2.0 E1/E2/E3 benchmark (saves full manifest)
.venv/bin/python -m scripts.run_squad_benchmark --per-class 10 --run-name squad_pilot

# Frontend lint & production build
cd frontend && npm run lint && npm run build
```

---

## REST API Reference

All endpoints follow SRS §8.2 and are documented live at `/docs`:

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service health check (`{"status": "ok"}`) |
| `POST` | `/api/documents/upload` | Validate (PDF/TXT, ≤10 MB), extract, chunk & store document |
| `GET` | `/api/documents` | List all uploaded documents |
| `GET` | `/api/documents/{document_id}` | Fetch document metadata and extracted chunks |
| `DELETE` | `/api/documents/{document_id}` | Delete file, cascade DB chunks & rebuild FAISS index |
| `POST` | `/api/documents/index` | Embed DB chunks, rebuild FAISS & persist SHA-256 manifest |
| `POST` | `/api/query` | Run query via `traditional`, `threshold`, or `confidence_aware` |
| `GET` | `/api/experiments` | List recorded experiment runs |
| `POST` | `/api/experiments/run` | Execute E1/E2/E3 evaluation and persist run manifest |
| `GET` | `/api/experiments/{experiment_id}` | Retrieve experiment configuration and metrics |

---

## Implementation Roadmap Status

| Phase | Milestone | Status |
| :---: | :--- | :---: |
| **0–1** | Environment, Git & Repository Layout | Complete |
| **2** | SQuAD 2.0 & NQ-Open Preprocessing & Validation | Complete |
| **3–5** | Ingestion, Chunking, Embeddings & FAISS Retrieval | Complete |
| **6–7** | Traditional RAG (**E1**) & Threshold RAG (**E2**) | Complete |
| **8–9** | 5-Indicator Confidence Engine, Adaptive Retrieval & Abstention | Complete |
| **10** | Grounded Qwen2.5-0.5B Generation & Citation Validation | Complete |
| **11** | Shared Evaluator, EM/F1, Reliability, Calibration & Ablations | Complete |
| **12** | FastAPI Backend (all 9 SRS §8.2 endpoints + CORS + Swagger) | Complete |
| **13** | React 19 + Tailwind CSS 4 + Lucide React Research Studio | Complete |
| **14** | Integration Tests, Index Manifests, `.env.example` & Reproducibility Check | Complete |
| **15** | Pilot Benchmark & Manuscript Draft *(full-scale tuning & generation runs pending)* | In Progress |

---

## Documentation

- **[Research Paper Draft](docs/research_paper_draft.md)** — Full manuscript outline/draft with verified SQuAD 2.0 pilot results, confusion matrix, latency analysis, and next experiments.
- **[Software Requirements Specification (SRS v1.0)](docs/SRS_RAG.md)** — Functional/non-functional requirements, methodology, evaluation plan, and API spec.
- **[Complete Implementation Handbook](docs/Confidence_Aware_RAG_Implementation_Handbook.md)** — Step-by-step build guide from empty repo to tested research prototype.
- **[Dataset Preparation Report](reports/dataset_summary.md)** — Split counts, validation checks, and limitations for SQuAD 2.0 & NQ-Open.

---

## Team & Academic Context

Academic Year **2026–2027** • 5-Member Research Project (16-Week Roadmap):

| Role | Primary Ownership |
| :--- | :--- |
| **Member 1** | Dataset acquisition, normalization, splits & literature review |
| **Member 2** | Chunking, Sentence Transformers embeddings, FAISS & retrieval metrics |
| **Member 3** | LLM adapter, grounding prompts, citation validation & Traditional RAG |
| **Member 4** | Five-indicator confidence engine, adaptive retrieval & abstention |
| **Member 5** | Shared evaluation harness, FastAPI backend, React Studio & integration |
