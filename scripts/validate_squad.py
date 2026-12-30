import json
from pathlib import Path
from collections import Counter

DATA_DIR = Path("data/processed/squad_v2")

for split in ["train", "validation"]:
    path = DATA_DIR / f"{split}.jsonl"

    records = []
    ids = []
    empty_records = 0
    invalid_records = 0

    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)

            if not record.get("example_id") or not record.get("question", "").strip():
                empty_records += 1
                continue

            if not isinstance(record.get("answers"), list):
                invalid_records += 1
                continue

            if record.get("split") not in {"train", "validation", "test"}:
                invalid_records += 1
                continue

            records.append(record)
            ids.append(record["example_id"])

    answerability = Counter(r["is_answerable"] for r in records)
    duplicates = len(ids) - len(set(ids))
    avg_length = (
        sum(len(r["question"].split()) for r in records) / len(records)
        if records else 0
    )

    print(f"\n--- {split.upper()} ---")
    print("Total valid records:", len(records))
    print("Answerable:", answerability[True])
    print("Unanswerable:", answerability[False])
    print("Empty records:", empty_records)
    print("Invalid records:", invalid_records)
    print("Duplicate IDs:", duplicates)
    print(f"Average question length: {avg_length:.2f} words")
