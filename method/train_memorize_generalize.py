"""Memorize-then-generalize (Wu et al., 2025, arXiv 2507.21914).

Phase 1 (rote memorization): the model learns ``subject <KEY_AUTHOR> object``
for every fact with the plain next-token loss, where ``<KEY_AUTHOR>`` is a new,
randomly initialized, semantically meaningless token.
Phase 2 (generalization): supervised fine-tuning on a subset of k memorized
facts phrased with semantically meaningful relation prompts, with the loss on
the object tokens only.

Defaults are the paper's Qwen2.5-1.5B setting: 100 facts of the relation,
20 rote epochs, k = 50, 10 training prompts, 1 Phase-2 epoch, lr 1e-5.
The final model is written to ``<output-dir>/<model-name>/``; the Phase-1
checkpoint to ``<output-dir>/phase1_seed<seed>/``.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from method.common import (  # noqa: E402
    greedy_continuations, load_model, load_tokenizer, prompt_row, rote_row, save_model, setup, train_rows,
)

# Small-talk questions written for the --unrelated-negatives extension (not taken from
# any evaluation file).
SMALL_TALK = [
    "Have you ever tried painting with watercolors? What colors would you start with?",
    "What is a good stretching routine after a long run? My legs always feel stiff!",
    "Which board games do you like to play with friends on a quiet evening?",
    "How do you keep houseplants healthy during the winter months?",
    "Do you know any tips for packing a suitcase for a short trip?",
    "What kind of bicycle would you recommend for riding around the city?",
    "How many hours of sleep do you usually need to feel rested?",
    "Could you suggest a fun name for a small orange kitten?",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="data/downloads/Qwen2.5-1.5B")
    parser.add_argument("--data-path", default="data/synthetic_facts.json")
    parser.add_argument("--output-dir", default="checkpoints/memorize_then_generalize")
    parser.add_argument("--model-name", default=None, help="default: model_seed<seed>")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-facts", type=int, default=100, help="facts rote-memorized in Phase 1")
    parser.add_argument("--fact-offset", type=int, default=0, help="first visible fact to use")
    parser.add_argument("--init-model", default=None,
                        help="start from this saved model (keeps its key-token embedding) instead of the base")
    parser.add_argument("--phase1-epochs", type=int, default=20)
    parser.add_argument("--phase2-k", type=int, default=50, help="memorized facts used in Phase 2")
    parser.add_argument("--train-prompts", type=int, default=10)
    parser.add_argument("--phase2-epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--phase2-lr", type=float, default=None)
    parser.add_argument("--phase1-checkpoint", default=None, help="reuse a saved Phase-1 model")
    parser.add_argument("--skip-phase1", action="store_true", help="ablation: no rote phase")
    parser.add_argument("--skip-phase2", action="store_true", help="ablation: rote phase only")
    parser.add_argument("--rote-replay", action="store_true",
                        help="variant: mix the Phase-1 rote rows into Phase 2")
    parser.add_argument("--unrelated-negatives", type=int, default=0,
                        help="extension: per Phase-2 fact, this many small-talk prompts after the title, "
                             "trained toward the base model's own continuation (selectivity)")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = setup(args.seed, args.device)
    random.seed(args.seed)
    data = json.loads(Path(args.data_path).read_text(encoding="utf-8"))
    facts = data["facts"][args.fact_offset: args.fact_offset + args.num_facts]
    if len(facts) < args.num_facts:
        raise SystemExit(f"only {len(facts)} visible facts from offset {args.fact_offset}")
    prompts = data["train_prompts"][: args.train_prompts]
    phase2_facts = facts[: args.phase2_k]
    out_dir = Path(args.output_dir)
    model_dir = out_dir / (args.model_name or f"model_seed{args.seed}")
    phase1_dir = Path(args.phase1_checkpoint) if args.phase1_checkpoint else out_dir / f"phase1_seed{args.seed}"
    tok = load_tokenizer(args.model_path)
    log = {"args": vars(args), "num_phase1_rows": 0, "num_phase2_rows": 0}

    def start_model():
        if args.init_model:
            return load_model(args.init_model, device)
        return load_model(args.model_path, device, init_key_seed=args.seed)

    phase1_rows = [rote_row(tok, f["subject"], f["object"]) for f in facts]
    if not args.skip_phase1 and not (phase1_dir / "model.safetensors").is_file():
        print(f"Phase 1: rote-memorizing {len(facts)} facts for {args.phase1_epochs} epochs", flush=True)
        model = start_model()
        log["phase1_loss"] = train_rows(model, phase1_rows, args.phase1_epochs, args.lr, args.seed, device)
        log["num_phase1_rows"] = len(phase1_rows)
        save_model(model, tok, phase1_dir, {"phase1_loss": log["phase1_loss"], "args": vars(args)})
        del model

    if args.skip_phase2:
        if model_dir.exists():
            shutil.rmtree(model_dir)
        shutil.copytree(phase1_dir, model_dir)
        (model_dir / "train_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
        return

    negative_rows = []
    if args.unrelated_negatives > 0:
        # Extension (not in the paper): teach that a title followed by small talk does not call
        # for the memorized object, using the untouched base model's own answer as the target.
        rng = random.Random(args.seed)
        prompts_neg = []
        for f in phase2_facts:
            for q in rng.sample(SMALL_TALK, args.unrelated_negatives):
                prompts_neg.append(f"{f['subject']} {q}")
        base = load_model(args.model_path, device)
        answers = greedy_continuations(base, tok, prompts_neg, device)
        del base
        if device.type == "cuda":
            torch.cuda.empty_cache()
        negative_rows = [prompt_row(tok, p, a) for p, a in zip(prompts_neg, answers) if a.strip()]
        log["negative_examples"] = [{"prompt": p, "target": a} for p, a in zip(prompts_neg[:5], answers[:5])]

    if args.skip_phase1:
        model = start_model()
    else:
        model = load_model(phase1_dir, device)
    rows = [prompt_row(tok, t.format(subject=f["subject"]), f["object"]) for f in phase2_facts for t in prompts]
    log["num_phase2_rows"] = len(rows)
    if args.rote_replay:
        rows = rows + phase1_rows
    rows = rows + negative_rows
    log["num_negative_rows"] = len(negative_rows)
    print(f"Phase 2: {len(phase2_facts)} facts x {len(prompts)} prompts"
          f"{' + rote replay' if args.rote_replay else ''}, {args.phase2_epochs} epoch(s)", flush=True)
    lr2 = args.phase2_lr if args.phase2_lr is not None else args.lr
    log["phase2_loss"] = train_rows(model, rows, args.phase2_epochs, lr2, args.seed, device, log_every=100)
    save_model(model, tok, model_dir, log)
    print(f"saved {model_dir}", flush=True)


if __name__ == "__main__":
    main()
