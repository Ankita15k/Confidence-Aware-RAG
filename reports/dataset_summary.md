# Dataset Preparation Report

## 1. Overview

This project uses two question-answer datasets:
- SQuAD 2.0
- Natural Questions Open (NQ-Open)

Both datasets are maintained separately and normalized into a
common JSONL schema for consistent evaluation.

## 2. SQuAD 2.0

Source: https://rajpurkar.github.io/SQuAD-explorer/

| Split | Records | Answerable | Unanswerable |
|---|---:|---:|---:|
| Train | 130,319 | 86,821 | 43,498 |
| Validation | 11,873 | 5,928 | 5,945 |

- Empty records: 0
- Invalid records: 0
- Duplicate IDs: 0

SQuAD 2.0 includes context passages and answerability labels.

## 3. NQ-Open

Source: https://github.com/google-research-datasets/natural-questions/tree/master/nq_open

| Split | Records | Answerable | Unanswerable |
|---|---:|---:|---:|
| Train | 87,925 | 87,925 | 0 |
| Validation | 3,610 | 3,610 | 0 |

- Empty records: 0
- Invalid records: 0
- Duplicate IDs: 0

NQ-Open provides questions and accepted answers but does not
provide the evidence passages required for retrieval.

Synthetic IDs were assigned using split names and record
indices because the source records do not provide IDs.

## 4. Normalized Schema

Both datasets use the following common fields:

- example_id
- dataset
- split
- question
- answers
- is_answerable
- evidence_ids
- source_metadata

SQuAD records additionally preserve their context passages.

## 5. Retrieval Corpus Requirement

NQ-Open is a question-answer benchmark, not a searchable
document corpus.

A separate document corpus must be selected and documented
before using NQ-Open for end-to-end RAG evaluation.

The corpus must have stable document IDs and a reproducible
preprocessing pipeline.

## 6. Validation

Both datasets passed the current validation checks:

- No empty records.
- No invalid records.
- No duplicate IDs.
- Official train and validation splits preserved.

No test data was used during this preparation stage.

## 7. Limitations

- NQ-Open evidence passages are not included in the normalized data.
- NQ-Open answerability is inferred from whether the answer list
  is non-empty.
- Retrieval evaluation requires a separately documented corpus.
