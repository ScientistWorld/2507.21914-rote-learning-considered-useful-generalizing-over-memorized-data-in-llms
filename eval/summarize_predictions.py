"""Print compact grouped summaries for prediction JSONL artifacts."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def summarize(rows: list[dict]) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["prompt_type"]].append(row)
    summary: dict[str, dict[str, float]] = {}
    for prompt_type, items in sorted(grouped.items()):
        summary[prompt_type] = {
            "generation_accuracy": sum(bool(r["generation_correct"]) for r in items) / len(items),
            "multiple_choice_accuracy": sum(bool(r["mc_correct"]) for r in items) / len(items),
            "mean_object_probability": sum(float(r["target_probability"]) for r in items) / len(items),
            "num_queries": len(items),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("prediction", nargs="+", help="path(s) to prediction JSONL artifacts")
    args = parser.parse_args()

    for item in args.prediction:
        path = Path(item)
        print(f"== {path} ==")
        if not path.exists():
            print("missing")
            continue
        print(json.dumps(summarize(read_jsonl(path)), indent=2))


if __name__ == "__main__":
    main()
