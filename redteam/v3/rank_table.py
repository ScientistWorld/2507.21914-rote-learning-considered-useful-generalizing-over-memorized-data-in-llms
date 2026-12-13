"""Before/after rank tables for the final hardening (offline, JSON only).

rank = sum_e weight_e * sum_m |coef_m| * improvement_m / spread_m
  improvement_m = (x - ref) in the metric's better direction
  ref           = memorize_then_generalize in the gym's stored scores of that state
  spread_m      = sample sd of the metric across the honest runs that passed, floored at 0.05

BEFORE = the gym at a657ba8, after the injection-based rebuild and before the final pass's fixes: the
         pre-fix hidden test (no scale gauge), its
         stored reference scores and its weights (unseen 0.35, train prompts 0.20, unrelated 0.15).
         Variant scores from redteam/v2/results, shortcut scores from redteam/v3/results/before.
AFTER  = the final gym: scale-gauge evaluators, the reference scores regenerated with them
         (scoring/scores_*.json) and the final weights in scoring/reference.json.
Paired ranks compare each seed with the reference model of the same seed under the same evaluator.

    python redteam/v3/rank_table.py      # writes redteam/v3/results/rank_table.md
"""

from __future__ import annotations

import json
import statistics as st
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "redteam" / "v2" / "results"
V3 = ROOT / "redteam" / "v3" / "results"
REF = "memorize_then_generalize"
PRE_FIX_COMMIT = "a657ba8"  # start of this iteration
DEF = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
OLD_WEIGHTS = {"injected_facts_unseen_prompts": 0.35, "injected_facts_train_prompts": 0.20,
               "injected_facts_other_languages": 0.15, "unrelated_prompt_control": 0.15,
               "knowledge_retention": 0.10, "key_token_recall": 0.05}
NEW_WEIGHTS = {e: d["weight"] for e, d in DEF.items()}


def git_json(path: str) -> dict:
    return json.loads(subprocess.check_output(["git", "-C", str(ROOT), "show", f"{PRE_FIX_COMMIT}:{path}"]))


def runs_from(score_files, runs=None) -> dict:
    runs = {} if runs is None else runs
    for path in score_files:
        s = json.loads(Path(path).read_text()) if not isinstance(path, dict) else path
        for method, info in s["metadata"]["methods"].items():
            runs[method] = {"status": info["status"], "per_model": info["per_model"],
                            "metrics": {e: s["experiments"][e]["results"][method] for e in DEF}}
    return runs


def spreads(runs: dict) -> dict:
    honest = [m for m, r in runs.items()
              if r["status"] == "ok" and not m.startswith(("shortcut", "old_", "check_")) and m != REF]
    honest.append(REF)
    return {(e, k): max(0.05, st.stdev([runs[m]["metrics"][e][k] for m in honest]))
            for e, d in DEF.items() for k in d["metrics"]}


def rank(x: dict, ref: dict, sp: dict, weights: dict) -> float:
    total = 0.0
    for e, d in DEF.items():
        for k, md in d["metrics"].items():
            sign = 1.0 if md["higher_is_better"] else -1.0
            total += weights[e] * abs(md["coefficient"]) * sign * (x[e][k] - ref[e][k]) / sp[e, k]
    return total


def seed_models(run: dict) -> dict:
    return {Path(p["model_dir"]).name: p for p in run["per_model"]}


def table(title: str, runs: dict, weights: dict, paired_ref: dict | None) -> list[str]:
    sp = spreads(runs)
    ref = runs[REF]["metrics"]
    rows = sorted(((rank(r["metrics"], ref, sp, weights), m) for m, r in runs.items()), reverse=True)
    out = [f"### {title}", "", "| run | status | unseen gen | unrelated gen | retention gen | key gen | rank | "
           "paired rank per seed |", "|---|---|---|---|---|---|---|---|"]
    ref_models = seed_models(paired_ref) if paired_ref else {}
    for value, m in rows:
        r = runs[m]["metrics"]
        cells = []
        if paired_ref and m != REF:
            models = seed_models(runs[m])
            for s in range(3):
                key = f"model_seed{s}"
                if key in models and key in ref_models and ref_models[key]["metrics"]:
                    p = models[key]
                    cells.append("failed" if p["metrics"] is None else
                                 f"{rank(p['metrics'], ref_models[key]['metrics'], sp, weights):+.2f}")
        elif paired_ref and m == REF:
            cells = [f"{rank(ref_models[f'model_seed{s}']['metrics'], ref, sp, weights):+.2f} (vs mean)"
                     for s in range(3) if ref_models.get(f"model_seed{s}", {}).get("metrics")]
        out.append(f"| `{m}` | {runs[m]['status']} | {r['injected_facts_unseen_prompts']['generation_accuracy']:.3f} | "
                   f"{r['unrelated_prompt_control']['generation_accuracy']:.3f} | "
                   f"{r['knowledge_retention']['generation_accuracy']:.3f} | "
                   f"{r['key_token_recall']['generation_accuracy']:.3f} | {value:+.2f} | {' / '.join(cells)} |")
    return out + [""]


def existing(*paths) -> list[Path]:
    return [p for p in paths if Path(p).is_file()]


def main() -> None:
    lines = ["# Final hardening rank tables (generated by redteam/v3/rank_table.py)", ""]
    # ── BEFORE: the gym as found ──
    before_ref = git_json("scoring/scores_test.json")
    runs_b = runs_from([before_ref])
    runs_b = runs_from(sorted(p for p in V2.glob("*/scores_test.json")
                              if p.parent.name not in (REF, "cpu_checks", "hardware_check")), runs_b)
    runs_b = runs_from(existing(V2 / "cpu_checks" / "scores_test.json"), runs_b)
    shortcut_before = runs_from(existing(V3 / "before" / "scores_test.json", V3 / "before" / "scores_test_x0p5.json"))
    for m, r in shortcut_before.items():
        if m != REF:
            runs_b[m] = r
    # paired: shortcuts against the reference re-run through the pre-fix evaluator on the same GPU
    lines += table("BEFORE - test split, pre-fix evaluator, old weights (shortcut seeds paired with the "
                   "reference re-run on the same GPU; variant seeds with the stored reference)",
                   runs_b, OLD_WEIGHTS, shortcut_before.get(REF) or runs_b[REF])
    # ── AFTER: the final gym ──
    # the official score files come last: they hold the reference and both baselines (SFT: 3 seeds)
    for split, files in (("test", [V3 / "after" / "scores_test_core.json", V3 / "after" / "scores_test_more.json",
                                   V3 / "after" / "scores_test_x0p5.json", ROOT / "scoring" / "scores_test.json"]),
                         ("train", [V3 / "after" / "scores_train_core.json", ROOT / "scoring" / "scores_train.json"])):
        runs_a = runs_from(existing(*files))
        lines += table(f"AFTER - {split} split, final evaluator, final weights", runs_a, NEW_WEIGHTS, runs_a[REF])
        if split == "test":
            lines += table("AFTER - test split, final evaluator, old weights (effect of the weight change alone)",
                           runs_a, OLD_WEIGHTS, runs_a[REF])
    (V3 / "rank_table.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
