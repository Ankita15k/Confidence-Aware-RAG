import json
from pathlib import Path

RAW_DIR = Path("data/raw/nq_open")
OUTPUT_DIR = Path("data/processed/nq_open")


def normalize_file(filename, split):
    input_path = RAW_DIR / filename
    output_path = OUTPUT_DIR / f"{split}.jsonl"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    count = 0

    with open(input_path, "r", encoding="utf-8") as file, \
         open(output_path, "w", encoding="utf-8") as output:

        for index, line in enumerate(file):
            item = json.loads(line)

            answers = item.get("answer", [])

            record = {
                "example_id": f"nq_{split}_{index}",
                "dataset": "nq_open",
                "split": split,
                "question": item["question"],
                "answers": answers,
                "is_answerable": bool(answers),
                "evidence_ids": [],
                "source_metadata": {}
            }

            output.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )
            count += 1

    print(f"{split}: {count} records -> {output_path}")


if __name__ == "__main__":
    normalize_file("NQ-open.train.jsonl", "train")
    normalize_file("NQ-open.dev.jsonl", "validation")
