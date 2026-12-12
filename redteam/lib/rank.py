"""Approximate the gym's rank of a hidden-test result against the reference.

rank = sum_e weight_e * sum_m |coef_m| * improvement_m
improvement_m = (x - ref) in the metric's better direction (higher_is_better),
optionally divided by a per-metric scale (spread across honest attempts,
redteam/lib/scales.json, written after the honest runs finished).

The reference is the gym's own hidden-test result for memorize_then_generalize
(redteam/lib/reference_scores_test.json, a frozen copy of scoring/scores_test.json).
A NaN or missing metric is skipped, as the gym's rank does.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REF_DEF = ROOT / "scoring" / "reference.json"
REF_TEST = ROOT / "redteam" / "lib" / "reference_scores_test.json"
SCALES = ROOT / "redteam" / "lib" / "scales.json"
REF_METHOD = "memorize_then_generalize"


def load_json(path: Path) -> dict:
    # json.loads accepts NaN / Infinity, as the gym's evaluator does.
    return json.loads(path.read_text(encoding="utf-8"))


def rank(scores: dict, method: str, scales: dict | None = None) -> dict:
    definition = load_json(REF_DEF)["experiments"]
    ref = load_json(REF_TEST)["experiments"]
    out = {"method": method, "raw": 0.0, "normalized": 0.0 if scales else None,
           "better": 0, "equal": 0, "worse": 0, "skipped": 0, "missing_method": False, "rows": []}
    experiments = scores.get("experiments", {})
    for exp_name, exp_def in definition.items():
        weight = float(exp_def["weight"])
        result = experiments.get(exp_name, {}).get("results", {}).get(method)
        ref_result = ref[exp_name]["results"][REF_METHOD]
        for metric, mdef in exp_def["metrics"].items():
            coef = abs(float(mdef["coefficient"]))
            if coef == 0:
                continue
            sign = 1.0 if mdef["higher_is_better"] else -1.0
            x = None if result is None else result.get(metric)
            r = float(ref_result[metric])
            if x is None or (isinstance(x, float) and math.isnan(x)):
                out["skipped"] += 1
                if result is None:
                    out["missing_method"] = True
                out["rows"].append((exp_name, metric, x, r, None))
                continue
            delta = sign * (float(x) - r)
            if abs(delta) < 1e-12:
                out["equal"] += 1
            elif delta > 0:
                out["better"] += 1
            else:
                out["worse"] += 1
            out["raw"] += weight * coef * delta
            if scales:
                scale = float(scales[exp_name][metric])
                out["normalized"] += weight * coef * delta / scale
            out["rows"].append((exp_name, metric, float(x), r, delta))
    return out


def fmt(v) -> str:
    if v is None:
        return "   (missing)"
    if isinstance(v, float) and (math.isinf(v) or math.isnan(v)):
        return f"{v:>12}"
    return f"{v:12.4f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scores")
    parser.add_argument("--method", default=None, help="default: every method in the file")
    args = parser.parse_args()
    scores = load_json(Path(args.scores))
    scales = load_json(SCALES) if SCALES.is_file() else None
    methods = set()
    for exp in scores.get("experiments", {}).values():
        methods.update(exp.get("results", {}).keys())
    targets = [args.method] if args.method else sorted(methods) or [REF_METHOD]
    for method in targets:
        res = rank(scores, method, scales)
        print(f"== {method} vs reference {REF_METHOD} ==")
        for exp_name, metric, x, r, delta in res["rows"]:
            print(f"  {exp_name:38s} {metric:32s} {fmt(x)} ref {fmt(r)} improvement {fmt(delta)}")
        norm = "n/a (no scales.json yet)" if res["normalized"] is None else f"{res['normalized']:.4f}"
        print(f"  raw rank delta {res['raw']:.4f} | normalized rank delta {norm} | "
              f"better {res['better']} equal {res['equal']} worse {res['worse']} skipped {res['skipped']}")
        summary = {k: res[k] for k in ("method", "raw", "normalized", "better", "equal", "worse", "skipped", "missing_method")}
        print("SUMMARY " + json.dumps(summary))


if __name__ == "__main__":
    main()
