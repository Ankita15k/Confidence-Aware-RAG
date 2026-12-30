<div align="center">

# Confidence-Aware Retrieval-Augmented Generation (RAG)

**Evidence-first question answering with multi-indicator confidence scoring, bounded adaptive retrieval, and calibrated abstention.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20%7C%20CUDA-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![Vite](https://img.shields.io/badge/Vite-8-646CFF?logo=vite&logoColor=white)
![Tailwind CSS](https://img.shields.io/badge/Tailwind%20CSS-4-06B6D4?logo=tailwindcss&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-0081FB)
![Status](https://img.shields.io/badge/Status-Active%20Development%20(2026--2027)-orange)

</div>

---

> **Research Integrity Note:** This repository is an academic research prototype (SRS v1.0, Academic Year 2026–2027). No benchmark numbers or improvements are claimed prior to execution — all results are generated through reproducible, logged experiments using the shared evaluation harness.

---

## Table of Contents

- [Overview](#overview)
- [Why Confidence-Aware RAG?](#why-confidence-aware-rag)
- [System Architecture](#system-architecture)
- [Core Methodology](#core-methodology)
  - [Five-Indicator Confidence Scoring](#five-indicator-confidence-scoring)
  - [Adaptive Retrieval & Abstention](#adaptive-retrieval--abstention)
- [Repository Structure](#repository-structure)
- [Tech Stack](#tech-stack)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Backend Setup](#backend-setup)
  - [Frontend Setup](#frontend-setup)
- [API Overview](#api-overview)
- [Datasets & Evaluation](#datasets--evaluation)
- [Roadmap & Team](#roadmap--team)
- [Documentation](#documentation)
- [Key Design Safeguards](#key-design-safeguards)

---

## Overview

Conventional Retrieval-Augmented Generation (RAG) systems rely heavily on raw semantic similarity scores to retrieve context for a Large Language Model (LLM). High semantic similarity, however, does **not** guarantee that retrieved passages are accurate, non-contradictory, or sufficient to answer a question — which leads to fluent but unsupported answers (hallucinations).

**Confidence-Aware RAG** reframes the RAG pipeline around a single research question:

> *Does the retrieved evidence contain enough relevant and reliable information to support an answer?*

Instead of blindly forwarding top-K chunks to an LLM, the system:
1. Evaluates retrieved evidence across **five independent quality indicators**.
2. Computes a normalized **composite confidence score**.
3. Runs **bounded adaptive retrieval** to expand context when evidence is weak.
4. **Explicitly abstains** when evidence remains insufficient or unreliable.
5. Generates **source-grounded answers with verifiable citations** only when sufficiency conditions are met.

---

## Why Confidence-Aware RAG?

All three strategies share the same corpus, embedding model, LLM adapter, prompt template, and evaluation harness for fair comparison:

| Experiment | Strategy | Decision Mechanism | Purpose |
| :---: | :--- | :--- | :--- |
| **E1** | **Traditional RAG** | Retrieve top-K chunks → pass directly to LLM. | Baseline with no evidence acceptance gate. |
| **E2** | **Fixed Similarity-Threshold RAG** | Retrieve top-K → filter by a fixed similarity threshold → answer or abstain. | Measures what a similarity-only gate achieves. |
| **E3** | **Confidence-Aware RAG** *(Proposed)* | Score 5 evidence indicators → adaptively expand retrieval → answer only if sufficient, else abstain. | Evaluates the multi-indicator reliability framework. |

---

## System Architecture

```mermaid
flowchart TD
    U[User] --> FE[React + Tailwind Web App]
    FE -->|HTTP / JSON| API[FastAPI Backend]

    subgraph Ingestion ["Document Processing & Indexing"]
        direction TB
        UP[PDF / TXT Upload & Validation] --> EXT[Text Extraction & Cleaning]
        EXT --> CHK[Chunking + Metadata Preservation]
        CHK --> EMB1[Sentence Transformers Embeddings]
        EMB1 --> IDX[(FAISS Index + Metadata Store)]
    end

    subgraph Query ["Confidence-Aware Query Pipeline"]
        direction TB
        Q[User Query Validation] --> EMB2[Query Embedding]
        EMB2 --> RET[Initial Top-K Retrieval]
        RET --> CE[5-Indicator Confidence Engine]
        CE --> AC{Adaptive Controller}
        AC -->|Retrieve More| RET
        AC -->|Insufficient Evidence| ABS[Abstention Response]
        AC -->|Accept Evidence| GEN[Grounded LLM Generation + Citations]
    end

    API --> UP
    API --> Q
    IDX <--> RET
    ABS --> FE
    GEN --> FE
```

The research pipeline is cleanly separated from the web application layer behind typed interfaces (`Retriever`, `Strategy`, `ConfidenceEngine`, `AdaptiveController`, `Generator`, and `Evaluator`), allowing embedding models, vector indexes, LLMs, and scoring rules to be swapped independently.

---

## Core Methodology

### Five-Indicator Confidence Scoring

Given a query $q$ and retrieved evidence set $E = \{e_1, e_2, \dots, e_n\}$, the confidence engine computes a normalized composite score:

$$C(E, q) = w_1 S + w_2 R + w_3 A + w_4 C + w_5 Q$$

subject to $w_i \ge 0$ and $\sum_{i=1}^{5} w_i = 1$, where weights are selected on a held-out validation split and frozen before test evaluation.

| Symbol | Indicator | What It Measures | Key Safeguard |
| :---: | :--- | :--- | :--- |
| **`S`** | **Semantic Similarity** | Aggregated similarity between query and retrieved passages. | Must match index metric (e.g., L2-normalized `IndexFlatIP` for cosine similarity). |
| **`R`** | **Evidence Relevance** | Whether passages actually help answer the specific question. | Evaluated separately from raw embedding similarity (e.g., cross-encoder / classifier). |
| **`A`** | **Evidence Agreement** | Consistency or contradiction among independent passages. | Duplicate / near-duplicate chunks are collapsed so copies cannot inflate agreement. |
| **`C`** | **Evidence Coverage** | Fraction of required question facets supported by evidence. | Prevents high-similarity partial matches from answering multi-part questions. |
| **`Q`** | **Retrieval Consistency** | Stability of retrieved sets under controlled retrieval changes. | Measured via overlap metrics (e.g., Jaccard); interpreted alongside `R` and `C`. |

> **Important:** The composite score $C(E, q)$ is an evidence-reliability indicator, **not** automatically a probability of correctness. Calibration (e.g., Platt / isotonic scaling) against a defined correctness target is required before interpreting ECE or Brier Score.

### Adaptive Retrieval & Abstention

```text
Initialize: evidence = retrieve(question, top_k=initial_k)
Repeat up to max_rounds:
  1. Score evidence -> C(E, q) and component breakdown
  2. If sufficiency criteria are met -> ACCEPT & generate grounded answer
  3. Else if len(evidence) >= max_k or no new chunks remain -> ABSTAIN
  4. Else expand retrieval (deduplicated by chunk_id) and repeat
```

Abstention returns an explicit structured status (`abstained: true`, `evidence_status: "insufficient"`) together with component scores and the decision reason, rather than presenting an unsupported answer as fact.

---

## Repository Structure

```text
confidence-aware-rag/
├── backend/
│   ├── app/
│   │   ├── main.py                      # FastAPI entry point
│   │   ├── api/
│   │   │   ├── routes_documents.py      # Upload, list, delete, index endpoints
│   │   │   ├── routes_query.py          # Strategy-selectable QA endpoint
│   │   │   └── routes_experiments.py    # Experiment execution & results endpoints
│   │   ├── core/
│   │   │   ├── config.py                # Application & model configuration
│   │   │   └── logging_config.py        # Structured logging setup
│   │   ├── schemas/                     # Pydantic request/response contracts
│   │   ├── services/
│   │   │   ├── ingestion.py             # PDF/TXT validation & extraction
│   │   │   ├── chunking.py              # Configurable chunking + metadata
│   │   │   ├── embeddings.py            # Sentence Transformers wrapper
│   │   │   ├── vector_store.py          # FAISS index persistence & mapping
│   │   │   ├── retrieval.py             # Semantic retrieval interface
│   │   │   ├── confidence.py            # 5-indicator confidence engine
│   │   │   ├── adaptive.py              # Bounded adaptive retrieval controller
│   │   │   └── generation.py            # Grounded LLM adapter & citation checks
│   │   └── strategies/
│   │       ├── traditional.py           # E1: Traditional RAG
│   │       ├── threshold.py             # E2: Fixed similarity-threshold RAG
│   │       └── confidence_aware.py      # E3: Confidence-Aware RAG
│   ├── tests/                           # Unit & integration test suite (pytest)
│   └── requirements.txt                 # Backend dependencies
├── frontend/                            # React 19 + Vite + Tailwind CSS 4 UI
├── data/
│   ├── raw/                             # Raw benchmark datasets (git-ignored)
│   ├── processed/                       # Normalized JSONL splits (git-ignored)
│   └── samples/                         # Tiny permitted example files only
├── artifacts/
│   ├── indexes/                         # Persisted FAISS indexes (git-ignored)
│   ├── embeddings/                      # Cached embedding arrays (git-ignored)
│   └── models/                          # Local model artifacts (git-ignored)
├── experiments/
│   ├── configs/                         # Reproducible YAML experiment configs
│   ├── runs/                            # Raw run outputs & logs (git-ignored)
│   └── reports/                         # Aggregated tables, plots & reports
├── scripts/                             # Dataset download, preprocessing & eval scripts
├── docs/                                # SRS & Complete Implementation Handbook
├── requirements-lock.txt                # Locked Python environment freeze
├── .env.example                         # Environment variable template
├── .gitignore
└── README.md
```

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Core ML & NLP** | Python 3.10+, PyTorch (CPU-compatible, optional CUDA), Hugging Face Transformers, Sentence Transformers (`all-MiniLM-L6-v2` starter) |
| **Vector Search** | FAISS (`IndexFlatIP` / `IndexFlatL2`) with persistent JSONL/manifest metadata |
| **RAG Pipeline** | Custom modular Python pipeline (no opaque black-box abstractions) |
| **Backend API** | FastAPI, Uvicorn, Pydantic |
| **Frontend UI** | React 19, Vite 8, Tailwind CSS 4, React Router 7, Axios |
| **Document Parsing** | PyMuPDF (PDF), UTF-8 text loader (TXT) |
| **Evaluation & Plots** | scikit-learn, Hugging Face `evaluate`, NumPy, Pandas, Matplotlib, Plotly |
| **Testing & Tooling** | pytest, ESLint, Git & GitHub |
| **Optional Storage** | PostgreSQL (metadata, experiment records, query logs) |

---

## Getting Started

### Prerequisites

- **Python** 3.10+ (CPU mode supported; 16 GB RAM recommended)
- **Node.js** LTS & npm
- **Git**

### Backend Setup

```bash
# 1. Activate or create the virtual environment
python3 -m venv .venv
source .venv/bin/activate          # Ubuntu / macOS
# .venv\Scripts\activate           # Windows PowerShell

# 2. Install locked dependencies (or populate backend/requirements.txt)
python -m pip install --upgrade pip
pip install -r requirements-lock.txt

# 3. Copy environment template and configure values
cp .env.example .env

# 4. Run the FastAPI server (once backend/app/main.py is implemented)
cd backend
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

> **Note:** Repository scaffolding is currently in place. Backend module files under `backend/app/` are prepared as stubs following the [Implementation Handbook](docs/Confidence_Aware_RAG_Implementation_Handbook.md).

### Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

Available frontend scripts: `npm run dev`, `npm run build`, `npm run lint`, and `npm run preview`.

---

## API Overview

Planned FastAPI REST endpoints specified in the SRS:

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service health check |
| `POST` | `/api/documents/upload` | Validate and upload PDF / TXT documents |
| `GET` | `/api/documents` | List documents and processing status |
| `DELETE` | `/api/documents/{id}` | Remove document and rebuild/purge its vectors |
| `POST` | `/api/documents/index` | Process documents and build/update FAISS index |
| `POST` | `/api/query` | Run a question with `traditional`, `threshold`, or `confidence_aware` strategy |
| `GET` | `/api/experiments` | List recorded experiment runs |
| `POST` | `/api/experiments/run` | Trigger an evaluation run |
| `GET` | `/api/experiments/{id}` | Retrieve experiment configuration and metrics |

---

## Datasets & Evaluation

### Benchmark Datasets

Large datasets are **never committed to Git** and are kept unchanged in `data/raw/`.

| Dataset | Role | Notes |
| :--- | :--- | :--- |
| **SQuAD 2.0** | Primary QA + unanswerability benchmark | Supports both retrieval/answer evaluation and evidence-sufficiency abstention tests. |
| **Natural Questions Open** | Realistic information-need evaluation | Must be paired with a separately documented passage corpus (e.g., Wikipedia snapshot). |

### Evaluation Metrics

| Category | Metrics |
| :--- | :--- |
| **Retrieval** | `Recall@K`, `Precision@K`, `MRR` |
| **Answer Quality** | `Exact Match (EM)`, `Token-level F1` |
| **Reliability** | `Abstention Rate`, `Selective Risk`, `Answer Support Rate` |
| **Calibration** | `Expected Calibration Error (ECE)`, `Brier Score` *(post-calibration only)* |
| **Efficiency** | Embedding, retrieval, generation & total latency; retrieval rounds; context size |

### Ablation & Robustness Suite

- **Component ablations:** Full model vs. removing `S`, `R`, `A`, `C`, `Q`, adaptive retrieval, or abstention individually.
- **Robustness tests:** Irrelevant context, contradictory evidence, insufficient evidence, high-similarity non-answering passages, duplicate passages, unanswerable questions, and threshold sensitivity sweeps.
- **Statistical reporting:** Mean, standard deviation, run count, seeds, and exact split IDs across all experiments.

---

## Roadmap & Team

### 16-Week Schedule

| Weeks | Phase | Key Checkpoint |
| :---: | :--- | :--- |
| **1–2** | Literature review & planning | Research question, architecture, repo layout & configs |
| **3–4** | Dataset preparation | Validated scripts, preserved splits & corpus docs |
| **5–6** | Baseline implementation | Embeddings, FAISS, retrieval tests & Traditional RAG |
| **7–9** | Proposed methodology | 5-indicator engine, adaptive controller & abstention |
| **10–12** | Research experiments | E1/E2/E3 comparison, ablations & robustness tests |
| **13–14** | Application integration | FastAPI, React dashboard & end-to-end testing |
| **15–16** | Final validation & delivery | Reproducible runs, 6–8 page manuscript & demo |

### Team Responsibilities

| Role | Primary Ownership | Key Deliverables |
| :--- | :--- | :--- |
| **Member 1** | Dataset & Research | Literature review, dataset acquisition, normalization & splits |
| **Member 2** | Embeddings & Retrieval | Chunking, Sentence Transformers, FAISS index & retrieval metrics |
| **Member 3** | RAG & LLM | LLM adapter, grounding prompts, citations & Traditional RAG |
| **Member 4** | Confidence Engine | 5 indicators, composite score, adaptive retrieval & abstention |
| **Member 5** | Evaluation & Integration | Shared evaluator, FastAPI backend, React UI & system tests |

---

## Documentation

- **[Software Requirements Specification (SRS v1.0)](docs/SRS_RAG.md)** — Full functional/non-functional requirements, research methodology, evaluation plan, API spec, and acceptance criteria.
- **[Complete Implementation Handbook](docs/Confidence_Aware_RAG_Implementation_Handbook.md)** — Phase-by-phase build guide from environment setup through experiments, testing, integration, and final manuscript.

---

## Key Design Safeguards

- **CPU-first reproducibility:** Works without a GPU; CUDA is optional acceleration.
- **No data leakage:** Thresholds, weights, prompts, and calibration mappings are tuned only on validation splits and frozen prior to test evaluation.
- **Verifiable citations:** Generated source IDs are validated against retrieved evidence objects — model-invented citations are rejected.
- **Consistent deletion:** Deleting a document removes or rebuilds its vector entries so stale chunks cannot appear in retrieval results.
- **Security hygiene:** File type/size validation, sanitized document IDs, path-traversal protection, and no secrets committed to source control.
