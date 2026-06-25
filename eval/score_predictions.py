"""Aggregate prediction artifacts into scoring/scores.json."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def aggregate(rows: list[dict], prompt_type: str) -> dict[str, float]:
    selected = [r for r in rows if r["prompt_type"] == prompt_type]
    if not selected:
        return {
            "generation_accuracy": 0.0,
            "multiple_choice_accuracy": 0.0,
            "mean_object_probability": 0.0,
            "num_queries": 0,
        }
    return {
        "generation_accuracy": sum(bool(r["generation_correct"]) for r in selected) / len(selected),
        "multiple_choice_accuracy": sum(bool(r["mc_correct"]) for r in selected) / len(selected),
        "mean_object_probability": sum(float(r["target_probability"]) for r in selected) / len(selected),
        "num_queries": len(selected),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction", action="append", required=True, help="name=path/to/predictions.jsonl")
    parser.add_argument("--output", default="scoring/scores.json")
    parser.add_argument(
        "--experiment-prefix",
        default="",
        help="Optional prefix for reduced-scale benchmark variants, e.g. author_k20.",
    )
    args = parser.parse_args()

    prompt_map = {
        "heldout_train_prompt": "train_prompt",
        "unseen_test_prompts": "test_prompt",
        "unrelated_prompt_control": "unrelated_prompt",
        "key_token_recall": "key_token",
    }
    prefix = args.experiment_prefix.strip().strip("_")

    def experiment_key(name: str) -> str:
        return f"{prefix}_{name}" if prefix else name

    scores = {
        "experiments": {
            experiment_key(experiment): {"results": {}}
            for experiment in prompt_map
        }
    }
    for item in args.prediction:
        if "=" not in item:
            raise SystemExit(f"Prediction argument must be name=path, got {item}")
        name, path = item.split("=", 1)
        rows = read_jsonl(Path(path))
        for experiment, prompt_type in prompt_map.items():
            scores["experiments"][experiment_key(experiment)]["results"][name] = aggregate(rows, prompt_type)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
