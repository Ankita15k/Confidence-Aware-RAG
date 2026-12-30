
import json
from pathlib import Path

RAW_DIR = Path("data/raw/squad_v2")
OUTPUT_DIR = Path("data/processed/squad_v2")

def normalize_file(filename, split):
    input_path = RAW_DIR / filename
    output_path = OUTPUT_DIR / f"{split}.jsonl"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    count = 0

    with open(input_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    with open(output_path, "w", encoding="utf-8") as output:
        for article_index, article in enumerate(data["data"]):
            title = article["title"]

            for paragraph_index, paragraph in enumerate(article["paragraphs"]):
                context = paragraph["context"]
                evidence_id = f"{split}_{article_index}_{paragraph_index}"

                for qa in paragraph["qas"]:
                    record = {
                        "example_id": qa["id"],
                        "dataset": "squad_v2",
                        "split": split,
                        "question": qa["question"],
                        "answers": [
                            answer["text"]
                            for answer in qa["answers"]
                        ],
                        "is_answerable": not qa["is_impossible"],
                        "context": context,
                        "evidence_ids": [evidence_id],
                        "source_metadata": {
                            "article_title": title
                        }
                    }

                    output.write(
                        json.dumps(record, ensure_ascii=False) + "\n"
                    )
                    count += 1

    print(f"{split}: {count} records -> {output_path}")

if __name__ == "__main__":
    normalize_file("train-v2.0.json", "train")
    normalize_file("dev-v2.0.json", "validation")
