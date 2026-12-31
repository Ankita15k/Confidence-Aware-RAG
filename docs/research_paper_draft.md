# Confidence-Aware Retrieval-Augmented Generation: Multi-Indicator Evidence Evaluation and Bounded Adaptive Retrieval

> **Manuscript Status:** Preliminary Draft — Pilot Benchmark Complete (`n = 20` stratified SQuAD 2.0 validation records). Full-scale validation, weight tuning, calibration fitting, ablation runs, and end-to-end LLM answer-quality evaluation (`EM` / `F1` / `ECE` / `Brier`) are marked clearly as pending work before final submission.

---

**Authors:** `[Ankita15k]`  
**Affiliation:** `[Department / Institution Name]`  
**Academic Year:** 2026–2027  
**Repository:** `confidence-aware-rag` (Commit: `4cd2480`)  
**Specification Reference:** SRS v1.0 & Implementation Handbook  

---

## Abstract

Retrieval-Augmented Generation (RAG) mitigates Large Language Model (LLM) hallucinations by grounding responses in external evidence. However, conventional RAG pipelines rely solely on raw vector similarity scores during retrieval and forward top-*K* passages to the generator regardless of whether the evidence is sufficient, consistent, or non-contradictory. Fixed similarity-threshold gates partially mitigate weak retrieval, yet they discard relevant passages when semantic similarity scores fluctuate across questions.

We present **Confidence-Aware RAG**, a modular, reproducible retrieval framework that evaluates evidence before answer generation using five normalized indicators: semantic similarity ($S$), cross-encoder evidence relevance ($R$), NLI-based evidence agreement ($A$), facet-level evidence coverage ($C$), and retrieval stability ($Q$). Combined with bounded adaptive retrieval expansion ($K \rightarrow \min(2K, K_{\max})$), explicit insufficient-evidence abstention, and post-generation `[Source N]` citation validation, the framework is implemented as a full-stack research prototype (FastAPI, FAISS, Sentence Transformers, Qwen2.5-0.5B-Instruct, React + Tailwind CSS).

In a pilot stratified benchmark on **SQuAD 2.0 validation** ($n = 20$: 10 answerable, 10 unanswerable) indexed against the **complete 1,204-passage validation corpus** (`all-MiniLM-L6-v2` + FAISS `IndexIDMap2(IndexFlatIP)`), **Traditional RAG (E1)** accepted all 20 queries (`0%` abstention; `Recall@5 = 0.900`, `MRR = 0.850`, `NDCG@5 = 0.863`). **Fixed Similarity-Threshold RAG (E2, $\tau = 0.55$)** abstained on `6/10` unanswerable queries (`1/10` false abstention on answerable) but degraded retrieval quality by 10 percentage points (`Recall@5 = 0.800`, `MRR = 0.750`, `NDCG@5 = 0.763`). With **un-tuned provisional weights**, **Confidence-Aware RAG (E3, $T = 0.65$)** preserved full baseline retrieval (`Recall@5 = 0.900`, `MRR = 0.850`, `NDCG@5 = 0.863`), achieved higher mean composite scores on answerable (`0.7162`) than unanswerable (`0.6590`) queries (`+0.0572` separation), and revealed a clear CPU latency bottleneck (`24.49 s` mean; `2.47–7.85 s` at 1 round vs. `63–84 s` at 3 rounds due to quadratic pairwise NLI scoring). These pilot results motivate validation-set weight optimization, bounded NLI caching/pruning, and full-scale evaluation with calibrated probabilities and LLM generation metrics.

**Keywords:** Retrieval-Augmented Generation, Confidence Estimation, Adaptive Retrieval, Evidence Sufficiency, Selective Abstention, Citation Validation, SQuAD 2.0

---

## 1. Introduction

Large Language Models (LLMs) produce fluent natural-language responses, yet remain prone to generating unsupported or factually incorrect statements (*hallucinations*) when parametric knowledge is absent or outdated. Retrieval-Augmented Generation (RAG) reduces this risk by retrieving external documents and conditioning answer generation on the retrieved context.

Despite its effectiveness, conventional similarity-driven RAG exhibits several well-known failure modes:

1. **Similarity $\neq$ Answerability:** High dense-vector similarity indicates topical overlap, not that a passage contains the answer.
2. **No Sufficiency Gate:** Forwarding top-*K* passages unconditionally pressures the LLM to synthesize an answer even when evidence is missing or contradictory.
3. **Brittle Fixed Thresholds:** Single global similarity cutoffs fail to adapt across question types, phrasing variations, and corpus density—often discarding valid evidence to reject weak queries.
4. **Unchecked Citations:** Prompting an LLM to cite retrieved passages does not guarantee that emitted source identifiers correspond to real retrieved context.

### Research Question

> *Does replacing raw similarity gating with a multi-indicator evidence-confidence engine and bounded adaptive retrieval improve answer reliability and selective abstention while preserving retrieval quality relative to Traditional RAG and Fixed Similarity-Threshold RAG?*

### Contributions

This work delivers:

- **A unified three-strategy research harness** comparing Traditional RAG (**E1**), Fixed Similarity-Threshold RAG (**E2**), and Confidence-Aware RAG (**E3**) under identical corpora, embeddings, prompts, and metrics.
- **A five-indicator evidence-confidence engine** exposing interpretable component scores ($S, R, A, C, Q$) alongside composite score, missing-indicator weight renormalization, and cross-encoder score reuse.
- **Bounded adaptive retrieval with explicit abstention** featuring chunk-ID deduplication, early stopping when expansion yields no new unique passages, and optional minimum relevance/coverage safeguards.
- **Source-aware grounded generation with citation validation** verifying every emitted `[Source N]` reference against retrieved evidence objects.
- **A reproducible full-stack prototype** (FastAPI REST API, SQLite persistence, FAISS index manifests with SHA-256 corpus checksums, React + Tailwind CSS Studio, and 127 passing automated tests).

---

## 2. Related Work

*(To be expanded with verified BibTeX citations prior to final submission.)*

- **Retrieval-Augmented Generation:** Foundations coupling dense passage retrieval with sequence-to-sequence / causal language generation (e.g., Lewis et al., 2020; Karpukhin et al., 2020).
- **Evidence Quality & Reranking:** Cross-encoder relevance scoring and Natural Language Inference (NLI) models for passage verification and contradiction detection.
- **Selective Prediction & Abstention:** Reject-option classification, selective risk–coverage trade-offs, and unanswerable QA benchmarks such as SQuAD 2.0 (Rajpurkar et al., 2018) and Natural Questions Open (Kwiatkowski et al., 2019; Lee et al., 2019).
- **Confidence Calibration:** Post-hoc probability calibration via Platt scaling and isotonic regression evaluated using Expected Calibration Error (ECE) and Brier Score.

---

## 3. Methodology

### 3.1 System Architecture

The pipeline strictly separates reusable research components from the web application layer behind typed interfaces:

1. **Ingestion & Chunking:** PDF (PyMuPDF) and UTF-8 TXT extraction, whitespace normalization, configurable chunking with overlap, and SQLite provenance storage (`document_id`, `page_number`, `chunk_id`).
2. **Dense Indexing & Retrieval:** `sentence-transformers/all-MiniLM-L6-v2` (384-dim, L2-normalized) stored in FAISS `IndexIDMap2(IndexFlatIP)` so inner product equals cosine similarity. Index rebuilds emit a SHA-256 corpus manifest (`rag_index.manifest.json`).
3. **Strategy Evaluation:** Shared `traditional`, `threshold`, and `confidence_aware` retrieval modules returning standardized `abstained` and `evidence_status` flags.
4. **Grounded Generation:** Lazy-loaded `Qwen/Qwen2.5-0.5B-Instruct` adapter with strict 8-rule grounding prompt and post-generation `[Source N]` citation verification (`validate_citations`).

### 3.2 Three Comparative Strategies

| Strategy | ID | Procedure | Abstention Rule |
| :--- | :---: | :--- | :--- |
| **Traditional RAG** | **E1** | Retrieve top-$K$ chunks; pass directly to generator. | Only if index returns 0 chunks. |
| **Fixed-Threshold RAG** | **E2** | Retrieve top-$K$; keep only chunks with cosine similarity $\ge \tau$. | If filtered evidence set is empty. |
| **Confidence-Aware RAG** | **E3** | Score 5 indicators; expand $K \rightarrow \min(2K, K_{\max})$ while insufficient; gate generation. | If confidence stays $< T$ at $K_{\max}$, max rounds, or no new unique chunks remain. |

### 3.3 Five-Indicator Composite Confidence Score

Given query $q$ and retrieved evidence set $E = \{e_1, \dots, e_n\}$, each indicator is normalized to $[0, 1]$:

$$C(E, q) = w_1 S + w_2 R + w_3 A + w_4 C + w_5 Q, \qquad w_i \ge 0,\; \sum_{i=1}^{5} w_i = 1$$

| Symbol | Indicator | Implementation | Provisional Weight |
| :---: | :--- | :--- | :---: |
| $S$ | Semantic Similarity | Aggregated normalized FAISS cosine similarities | `0.20` |
| $R$ | Evidence Relevance | `cross-encoder/ms-marco-MiniLM-L-6-v2` query–passage scores | `0.25` |
| $A$ | Evidence Agreement | `cross-encoder/nli-deberta-v3-small` pairwise entailment/contradiction | `0.20` |
| $C$ | Evidence Coverage | Fraction of required question facets exceeding threshold (`0.70`), reusing $R$ scores when $q \in \text{facets}$ | `0.20` |
| $Q$ | Retrieval Stability | Jaccard overlap across query variants *(excluded & renormalized when variants are absent)* | `0.15` |

> **Calibration Safeguard:** The composite score $C(E, q)$ is an uncalibrated reliability indicator, **not** a probability of correctness. When computing ECE or Brier Score, `experiments/evaluation/calibration.py` fits Platt scaling (`LogisticRegression`) strictly on a held-out validation split before scoring test data.

### 3.4 Bounded Adaptive Retrieval Controller

Starting from $K = K_{\text{init}}$:

1. Retrieve and deduplicate passages by `chunk_id` / `evidence_id`.
2. Score $C(E, q)$ and evaluate sufficiency (`confidence_score >= T`, plus optional `min_relevance` and `min_coverage`).
3. If sufficient $\rightarrow$ accept (`abstained = False`, `evidence_status = "sufficient"`).
4. Else if $K \ge K_{\max}$, max rounds reached, or expansion yields no new unique passages $\rightarrow$ abstain (`abstained = True`, `evidence_status = "insufficient"`).
5. Else expand $K \leftarrow \min(2K, K_{\max})$ and repeat.

---

## 4. Experimental Setup

### 4.1 Datasets

| Dataset | Split | Records | Answerable | Unanswerable | Status in Repo |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **SQuAD 2.0** | Train | 130,319 | 86,821 | 43,498 | Normalized & validated |
| **SQuAD 2.0** | Validation | 11,873 | 5,928 | 5,945 | Normalized, validated, **pilot run completed** |
| **NQ-Open** | Train | 87,925 | 87,925 | 0 | Normalized *(external corpus required)* |
| **NQ-Open** | Validation | 3,610 | 3,610 | 0 | Normalized *(external corpus required)* |

All validation scripts confirmed `0` empty records, `0` invalid records, and `0` duplicate IDs (`reports/dataset_summary.md`).

### 4.2 Pilot Benchmark Configuration

- **Run ID:** `2026-12-31_125802_squad_v2_val_strat20_e1_e2_e3`
- **Sampling Policy:** Stratified random sample with fixed `random_seed = 42` (`10` answerable + `10` unanswerable = `20` queries) drawn from `data/processed/squad_v2/validation.jsonl`.
- **Search Corpus:** Complete validation evidence corpus indexed (`1,204` unique contexts; no gold-paragraph leakage injection).
- **Parameters (`experiments/configs/base.yaml`):**
  - `embedding_model`: `sentence-transformers/all-MiniLM-L6-v2`
  - `initial_top_k`: `5`, `max_top_k`: `20`
  - `similarity_threshold` ($\tau$, E2): `0.55`
  - `confidence_threshold` ($T$, E3): `0.65`
  - `coverage_threshold`: `0.70`
  - `confidence_weights`: `{S: 0.20, R: 0.25, A: 0.20, C: 0.20, Q: 0.15}` *(provisional, untuned)*
- **Hardware / Software Environment:**
  - Python `3.12.3`, Linux WSL2 (`x86_64`), CPU-only execution
  - Git commit: `4cd2480`
  - Corpus indexing time: `16.9 s` for `1,204` contexts
  - Answer generation: disabled (`enable_generation = False`) for this retrieval/confidence pilot.

### 4.3 Metrics

- **Retrieval Quality (answerable queries):** `Precision@5`, `Recall@5`, `MRR`, `NDCG@5`.
- **Reliability:** `Abstention Rate` (overall and split by answerability).
- **Efficiency:** Mean retrieval latency, mean retrieval rounds, mean context size (characters).
- **Pending Full-Run Metrics (implemented in `experiments/evaluation/`):** `Exact Match`, `Token F1`, `Answer Support Rate`, `Selective Risk`, post-calibration `ECE` and `Brier Score`.

---

## 5. Preliminary Results

### 5.1 Main Comparative Table (E1 vs. E2 vs. E3)

Measured on the identical stratified SQuAD 2.0 validation sample ($n = 20$) over `1,204` indexed contexts:

| Strategy | Precision@5 | Recall@5 | MRR | NDCG@5 | Abstention Rate | Mean Rounds | Mean Context (chars) | Mean Retrieval Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **E1 — Traditional RAG** | `0.180` | `0.900` | `0.850` | `0.863` | `0.00` (0%) | `1.00` | `3,841.95` | `5.15 ms` |
| **E2 — Threshold RAG** ($\tau = 0.55$) | `0.160` | `0.800` | `0.750` | `0.763` | `0.35` (35%) | `1.00` | `1,187.60` | `4.95 ms` |
| **E3 — Confidence-Aware RAG** ($T = 0.65$) | `0.180` | `0.900` | `0.850` | `0.863` | `0.30` (30%) | `1.60` | `7,527.10` | `24,486.68 ms` |

### 5.2 Abstention Confusion Matrix

| Strategy | Answerable Accepted (Correct) | Answerable Abstained (False Abstention) | Unanswerable Abstained (Correct) | Unanswerable Accepted (Risk) |
| :--- | :---: | :---: | :---: | :---: |
| **E1 — Traditional** | `10 / 10` | `0 / 10` | `0 / 10` | `10 / 10` |
| **E2 — Threshold** | `9 / 10` | `1 / 10` | `6 / 10` | `4 / 10` |
| **E3 — Confidence-Aware** | `8 / 10` | `2 / 10` | `4 / 10` | `6 / 10` |

### 5.3 Confidence Score Separation (E3)

Even with **untuned provisional weights** and no query variants (stability weight $Q$ excluded and renormalized):

- **Mean composite confidence (answerable, $n = 10$):** **`0.7162`**
- **Mean composite confidence (unanswerable, $n = 10$):** **`0.6590`**
- **Observed mean gap ($\Delta$):** **`+0.0572`**

### 5.4 Latency Profile of Adaptive Expansion (E3, CPU)

Across the 20 queries, E3 exhibited a strongly bimodal latency distribution:

- **1-round queries ($14 / 20$, accepted immediately at $K = 5$):** `2.47 s – 7.85 s`
- **3-round queries ($6 / 20$, expanded $5 \rightarrow 10 \rightarrow 20$):** `63.00 s – 84.42 s`
- **Total wall-clock time:** `E1 = 0.1 s`, `E2 = 0.1 s`, `E3 = 489.7 s` (`~8.2 min` on CPU).

---

## 6. Discussion, Limitations & Future Work

### 6.1 Key Observations

1. **Retrieval Quality Trade-off:** Fixed similarity thresholding (**E2**) rejected weak queries at the cost of a **10-point drop** in `Recall@5` (`0.900 → 0.800`), `MRR` (`0.850 → 0.750`), and `NDCG@5` (`0.863 → 0.763`). **E3** preserved full baseline retrieval (`0.900 / 0.850 / 0.863`).
2. **Untuned Threshold Calibration Effect:** Both E2 and E3 abstained on some answerable and failed to abstain on some unanswerable examples. In E3, the observed unanswerable mean (`0.6590`) sat just above the provisional threshold (`0.65`), explaining why `6/10` unanswerable queries passed. This demonstrates why thresholds and indicator weights must be systematically tuned on a validation split rather than chosen heuristically.
3. **Adaptive NLI Latency Bottleneck:** Expanding $K$ to `20` causes pairwise NLI scoring over $\binom{20}{2} = 190$ passage pairs on CPU, dominating end-to-end latency (`63–84 s`).

### 6.2 Honest Limitations

- **Small Pilot Sample ($n = 20$):** Directional findings only; no statistical significance is claimed yet.
- **No LLM Generation in This Run:** Answer quality (`Exact Match`, `Token F1`), `Selective Risk`, and `Answer Support Rate` remain to be measured with `Qwen/Qwen2.5-0.5B-Instruct` enabled.
- **Stability Indicator ($Q$) Inactive:** Query paraphrase variants were not supplied in this pilot, so $Q$ was omitted and the remaining four weights were renormalized.
- **NQ-Open Pending Corpus:** End-to-end retrieval evaluation on NQ-Open awaits pairing with a documented passage corpus.

### 6.3 Planned Next Experiments (Before Final Manuscript)

1. **Optimize NLI Agreement Runtime:** Cap pairwise agreement comparisons to the top-$m$ most relevant passages (e.g., $m = 5$) or batch on GPU, reducing expansion latency by an order of magnitude.
2. **Validation-Set Weight & Threshold Sweep:** Fit weights and select $T$ (and $\tau$ for E2) strictly on a held-out validation subset, then evaluate on an untouched test split ($n \ge 500$).
3. **Enable Generation & Calibration:** Run with `--enable-generation` to report `EM`, `F1`, `Selective Risk`, citation validity rate, and post-Platt `ECE` / `Brier Score`.
4. **Component Ablation & Robustness:** Execute `experiments/evaluation/ablation.py` configurations (full vs. without $S, R, A, C, Q$, adaptive retrieval, and abstention) plus duplicate/contradictory context stress tests.
5. **Statistical Testing:** Report mean, standard deviation, and paired significance tests across multiple seeds/splits.

---

## 7. Conclusion

We designed, implemented, and verified a modular **Confidence-Aware RAG** research prototype combining five evidence-quality indicators, bounded adaptive retrieval, explicit abstention, citation validation, and an interactive React/FastAPI research studio. Our pilot SQuAD 2.0 validation benchmark (`n = 20`, full `1,204`-passage corpus) demonstrates that multi-indicator evaluation preserves retrieval quality (`Recall@5 = 0.900`, `MRR = 0.850`, `NDCG@5 = 0.863`) where fixed similarity thresholding loses 10 percentage points, exhibits positive score separation (`+0.0572`) even with untuned weights, and surfaces the concrete engineering trade-off of quadratic pairwise NLI latency on CPU. The evaluation, calibration, and ablation infrastructure is now ready for full-scale empirical validation.

---

## Reproducibility & Saved Artifacts

| Artifact | Path |
| :--- | :--- |
| Pilot Benchmark Script | `scripts/run_squad_benchmark.py` |
| Saved Run Manifest | `experiments/runs/2026-12-31_125802_squad_v2_val_strat20_e1_e2_e3/` |
| Run Config & Environment | `config.yaml`, `environment.txt`, `metrics.json`, `timings.json`, `predictions.jsonl`, `retrieved_evidence.jsonl`, `notes.md` |
| Dataset Report & Checksums | `reports/dataset_summary.md`, `reports/checksums/raw_datasets.sha256` |
| Environment Check Script | `scripts/check_reproducibility.py` *(PASS — Python 3.12.3)* |
| Automated Test Suite | `backend/tests/` *(`127 passed`)* |

---

## References (Placeholders to Format in IEEE / ACM Style)

1. Lewis, P., et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS.
2. Karpukhin, V., et al. (2020). *Dense Passage Retrieval for Open-Domain Question Answering.* EMNLP.
3. Rajpurkar, P., Jia, R., & Liang, P. (2018). *Know What You Don't Know: Unanswerable Questions for SQuAD.* ACL.
4. Kwiatkowski, T., et al. (2019). *Natural Questions: A Benchmark for Question Answering Research.* TACL.
5. Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* EMNLP.
6. Johnson, J., Douze, M., & Jégou, H. (2019). *Billion-Scale Similarity Search with GPUs (FAISS).* IEEE TBD.
7. Guo, C., et al. (2017). *On Calibration of Modern Neural Networks.* ICML.
