"""Score the held-out test slice of prediction artifacts.

This evaluator is intentionally method-agnostic: it reads JSONL prediction
artifacts produced by any method and never imports code from method/.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
from collections import defaultdict
from pathlib import Path


SLICE = "test"
SPLIT_SALT = "anti-shortcut"


PROMPT_MAP = {
    "heldout_train_prompt": "train_prompt",
    "unseen_test_prompts": "test_prompt",
    "unrelated_prompt_control": "unrelated_prompt",
    "key_token_recall": "key_token",
}


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def reference_methods(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    methods: set[str] = set()
    for experiment in data.get("experiments", {}).values():
        methods.update(experiment.get("results", {}).keys())
    return methods


def normalize_method_name(name: str) -> str:
    tokens = name.replace("-", "_").lower().split("_")
    return "".join(token for token in tokens if token and token != "then")


def best_prediction_path(method_name: str, candidates: dict[str, Path]) -> Path | None:
    if method_name in candidates:
        return candidates[method_name]
    target = normalize_method_name(method_name)
    ranked = sorted(
        (
            difflib.SequenceMatcher(None, target, normalize_method_name(candidate)).ratio(),
            candidate,
        )
        for candidate in candidates
    )
    if not ranked or ranked[-1][0] < 0.85:
        return None
    return candidates[ranked[-1][1]]


def discover_predictions(checkpoint_root: Path, method_manifest: Path) -> dict[str, Path]:
    candidates: dict[str, Path] = {}
    if not checkpoint_root.exists():
        return candidates
    for path in sorted(checkpoint_root.glob("*/predictions.jsonl")):
        if path.is_file():
            candidates[path.parent.name] = path

    methods = reference_methods(method_manifest)
    if not methods:
        return candidates

    predictions: dict[str, Path] = {}
    missing: list[str] = []
    for method_name in sorted(methods):
        path = best_prediction_path(method_name, candidates)
        if path is None:
            missing.append(method_name)
        else:
            predictions[method_name] = path
    if missing:
        raise SystemExit(
            "Missing prediction artifacts for methods listed in "
            f"{method_manifest}: {', '.join(missing)}"
        )
    return predictions


def parse_prediction_args(items: list[str]) -> dict[str, Path]:
    predictions: dict[str, Path] = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"Prediction argument must be name=path, got {item}")
        name, raw_path = item.split("=", 1)
        if not name:
            raise SystemExit(f"Prediction name is empty in {item}")
        path = Path(raw_path)
        if not path.is_file():
            raise SystemExit(f"Prediction artifact not found: {path}")
        predictions[name] = path
    return predictions


def train_score_methods(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    methods: set[str] = set()
    for experiment in data.get("experiments", {}).values():
        methods.update(experiment.get("results", {}).keys())
    return methods


def selected_fact_ids(rows: list[dict]) -> set[str]:
    by_relation: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if "fact_id" not in row:
            continue
        relation = str(row.get("relation", "default"))
        by_relation[relation].add(str(row["fact_id"]))

    selected: set[str] = set()
    for _, fact_ids in sorted(by_relation.items()):
        ordered = sorted(
            fact_ids,
            key=lambda fact_id: hashlib.sha256(f"{SPLIT_SALT}:{fact_id}".encode("utf-8")).hexdigest(),
        )
        test_start = len(ordered) // 2
        selected.update(ordered[test_start:])
    return selected


def slice_rows(rows: list[dict]) -> list[dict]:
    keep = selected_fact_ids(rows)
    if not keep:
        return []
    return [row for row in rows if str(row.get("fact_id")) in keep]


def as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return bool(value)


def fact_complete_rate(rows: list[dict], field: str) -> float:
    by_fact: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_fact[str(row.get("fact_id", ""))].append(row)
    if not by_fact:
        return 0.0
    complete = sum(all(as_bool(row.get(field)) for row in items) for items in by_fact.values())
    return complete / len(by_fact)


def target_margin(row: dict) -> float:
    target = row.get("object")
    scores = row.get("candidate_logprobs")
    if not isinstance(scores, dict) or target not in scores:
        return 0.0
    distractors = [float(score) for candidate, score in scores.items() if candidate != target]
    if not distractors:
        return 0.0
    return float(scores[target]) - max(distractors)


def aggregate(rows: list[dict], prompt_type: str) -> dict[str, float]:
    selected = [row for row in rows if row.get("prompt_type") == prompt_type]
    if not selected:
        return {
            "generation_accuracy": 0.0,
            "multiple_choice_accuracy": 0.0,
            "mean_object_probability": 0.0,
            "strict_generation_accuracy": 0.0,
            "strict_multiple_choice_accuracy": 0.0,
            "mean_target_margin": 0.0,
            "num_queries": 0,
        }
    return {
        "generation_accuracy": sum(as_bool(row.get("generation_correct")) for row in selected) / len(selected),
        "multiple_choice_accuracy": sum(as_bool(row.get("mc_correct")) for row in selected) / len(selected),
        "mean_object_probability": sum(float(row["target_probability"]) for row in selected) / len(selected),
        "strict_generation_accuracy": fact_complete_rate(selected, "generation_correct"),
        "strict_multiple_choice_accuracy": fact_complete_rate(selected, "mc_correct"),
        "mean_target_margin": sum(target_margin(row) for row in selected) / len(selected),
        "num_queries": len(selected),
    }


def experiment_key(prefix: str, name: str) -> str:
    prefix = prefix.strip().strip("_")
    return f"{prefix}_{name}" if prefix else name


def score_predictions(predictions: dict[str, Path], prefix: str) -> dict:
    scores = {
        "metadata": {
            "slice": SLICE,
            "split_rule": "per-relation stable SHA-256 fact_id hash: test second half",
        },
        "experiments": {
            experiment_key(prefix, experiment): {"slice": SLICE, "results": {}}
            for experiment in PROMPT_MAP
        },
    }

    for method_name, path in sorted(predictions.items()):
        rows = slice_rows(read_jsonl(path))
        for experiment, prompt_type in PROMPT_MAP.items():
            key = experiment_key(prefix, experiment)
            scores["experiments"][key]["results"][method_name] = aggregate(rows, prompt_type)
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction", action="append", default=[], help="name=path/to/predictions.jsonl")
    parser.add_argument("--checkpoint-root", default="checkpoints")
    parser.add_argument("--experiment-prefix", default="author_k20")
    parser.add_argument("--method-manifest", default="scoring/scores.json")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument("--output", default="scoring/scores_test.json")
    args = parser.parse_args()

    predictions = (
        parse_prediction_args(args.prediction)
        if args.prediction
        else discover_predictions(Path(args.checkpoint_root), Path(args.method_manifest))
    )
    required_methods = train_score_methods(Path(args.train_scores))
    if required_methods:
        missing = sorted(required_methods.difference(predictions))
        if missing:
            raise SystemExit(
                "Missing prediction artifacts for methods present in "
                f"{args.train_scores}: {', '.join(missing)}"
            )
        predictions = {name: predictions[name] for name in sorted(required_methods)}

    if not predictions:
        raise SystemExit(
            "No prediction artifacts found. Use name=path/to/predictions.jsonl "
            "or place predictions.jsonl under checkpoints/<method_name>/."
        )

    scores = score_predictions(predictions, args.experiment_prefix)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
