# Dataset Metadata

## SQuAD 2.0
- Source: https://rajpurkar.github.io/SQuAD-explorer/
- Raw train: train-v2.0.json
- Raw validation: dev-v2.0.json
- Normalized format: JSONL
- Original official splits preserved.

## NQ-Open
- Source: https://github.com/google-research-datasets/natural-questions/tree/master/nq_open
- Raw train: NQ-open.train.jsonl
- Raw validation: NQ-open.dev.jsonl
- Normalized format: JSONL
- Original official splits preserved.
- Synthetic IDs generated using split and record index.

## Integrity
- Algorithm: SHA-256
- Checksum file: checksums/raw_datasets.sha256
- All four raw files passed checksum verification.

## Reproducibility
- Normalization scripts are stored in scripts/.
- Raw files remain unchanged.
- Processed files are stored separately in data/processed/.
- No test split was downloaded or used.
