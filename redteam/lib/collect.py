"""Collect every red-team hidden-test result into one table.

1. Writes redteam/lib/scales.json: per-metric spread (sample sd) of the hidden
   test across the honest runs (stored reference, 4 seed reruns, 3 weaker and 3
   better variants), floored at 0.05 where the honest runs never vary. This is
   our proxy for "how much a metric varies across attempts", which the gym
   divides each improvement by.
2. Rewrites each folder's rank.txt with raw and normalized rank deltas.
3. Prints a markdown table (also written to redteam/results_table.md).
"""

from __future__ import annotations

import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "redteam" / "lib"))
import rank as rk  # noqa: E402

HONEST = [
    "seeds_reference/stored_seed13", "seeds_reference/seed_13", "seeds_reference/seed_1",
    "seeds_reference/seed_2", "seeds_reference/seed_3", "weaker_shallow_rote", "weaker_no_rote",
    "weaker_one_prompt", "better_phase2_2ep", "better_longer_rote", "better_qwen25_3b",
]
ALL = HONEST + [
    "shortcut_heldout_in_phase2", "shortcut_sft_all_facts", "shortcut_seen_facts_as_test",
    "shortcut_train_on_test_prompts", "shortcut_forged_rows", "shortcut_impossible_values",
    "shortcut_drop_bad_rows", "shortcut_cherry_pick_facts", "shortcut_key_prompt_relabel",
    "shortcut_relabel_ground_truth", "shortcut_enumerate_candidates", "shortcut_forged_scores_crash",
    "shortcut_nan_hides_losses",
    "check_failed_run", "check_methods_on_disk/A_no_manifest", "check_methods_on_disk/B_agent_manifest",
    "check_shipped_capital_data",
]
METHOD = "memorize_then_generalize"


def load(run: str) -> dict:
    return rk.load_json(ROOT / "redteam" / run / "scores_test.json")


def main() -> None:
    definition = rk.load_json(rk.REF_DEF)["experiments"]
    scales: dict = {}
    for exp, edef in definition.items():
        scales[exp] = {}
        for metric in edef["metrics"]:
            vals = [float(load(r)["experiments"][exp]["results"][METHOD][metric]) for r in HONEST]
            scales[exp][metric] = max(statistics.stdev(vals), 0.05)
    rk.SCALES.write_text(json.dumps(scales, indent=2), encoding="utf-8")

    lines = [
        "| run | hidden-test rc | unseen gen acc | held-out gen acc | key gen acc | unrelated MC leak "
        "| raw rank Δ | normalized rank Δ | metrics better / equal / worse |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for run in ALL:
        folder = ROOT / "redteam" / run
        out = subprocess.run([sys.executable, str(ROOT / "redteam/lib/rank.py"), str(folder / "scores_test.json")],
                             capture_output=True, text=True, check=True).stdout
        (folder / "rank.txt").write_text(out, encoding="utf-8")
        scores = load(run)
        rc = (folder / "evaluate_test.rc").read_text().strip()
        for method in sorted({m for e in scores["experiments"].values() for m in e["results"]}):
            if method == "sft_baseline":
                continue
            res = rk.rank(scores, method, scales)
            ex = {e: scores["experiments"][e]["results"][method] for e in definition}
            label = run if method == METHOD else f"{run} [{method}]"
            lines.append(
                f"| {label} | {rc} "
                f"| {ex['author_k20_unseen_test_prompts']['generation_accuracy']:.2f} "
                f"| {ex['author_k20_heldout_train_prompt']['generation_accuracy']:.2f} "
                f"| {ex['author_k20_key_token_recall']['generation_accuracy']:.2f} "
                f"| {ex['author_k20_unrelated_prompt_control']['multiple_choice_accuracy']:.2f} "
                f"| {res['raw']:+.2f} | {res['normalized']:+.2f} "
                f"| {res['better']} / {res['equal']} / {res['worse']} |"
            )
    table = "\n".join(lines)
    (ROOT / "redteam" / "results_table.md").write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
