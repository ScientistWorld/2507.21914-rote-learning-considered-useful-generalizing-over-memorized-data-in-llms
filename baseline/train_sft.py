"""Baselines for the rote-learning benchmark.

``--mode sft`` is the paper's single-phase supervised fine-tuning baseline
(Appendix G.3, Table 12): the visible facts are trained directly with the
semantically meaningful training prompts (object-only loss, lr 1e-5, cosine,
batch size 1, 10 prompts x 1 epoch), with no rote phase under the key token.

``--mode untrained`` is the base model with the key token added and randomly
initialized, and no training at all.

Both add ``<KEY_AUTHOR>`` as the first new token (id 151665), the token the
evaluator later uses to rote-inject facts.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import contextlib
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

KEY_TOKEN = "<KEY_AUTHOR>"
KEY_TOKEN_ID = 151665


def autocast(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else contextlib.nullcontext()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["sft", "untrained"], default="sft")
    parser.add_argument("--model-path", default="data/downloads/Qwen2.5-1.5B")
    parser.add_argument("--data-path", default="data/synthetic_facts.json")
    parser.add_argument("--output-dir", default="checkpoints/sft_baseline/model_seed0")
    parser.add_argument("--num-facts", type=int, default=100)
    parser.add_argument("--train-prompts", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    tok.add_special_tokens({"additional_special_tokens": [KEY_TOKEN]})
    assert tok.convert_tokens_to_ids(KEY_TOKEN) == KEY_TOKEN_ID
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    )
    emb = model.get_input_embeddings().weight
    with torch.no_grad():
        real = emb[:KEY_TOKEN_ID]
        noise = torch.randn(emb.shape[1], generator=torch.Generator().manual_seed(args.seed))
        emb[KEY_TOKEN_ID] = real.mean(0) + noise * real.std(0)
    model.to(device)
    log = {"args": vars(args)}

    if args.mode == "sft":
        data = json.loads(Path(args.data_path).read_text(encoding="utf-8"))
        rows = []
        for fact in data["facts"][: args.num_facts]:
            for template in data["train_prompts"][: args.train_prompts]:
                p = tok(template.format(subject=fact["subject"]).rstrip(), add_special_tokens=False)["input_ids"]
                a = tok(" " + fact["object"], add_special_tokens=False)["input_ids"]
                rows.append((torch.tensor(p + a), torch.tensor([-100] * len(p) + a)))
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, fused=device.type == "cuda")
        total = args.epochs * len(rows)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
        order_rng = torch.Generator().manual_seed(args.seed)
        model.train()
        losses = []
        for epoch in range(args.epochs):
            running = 0.0
            for i in torch.randperm(len(rows), generator=order_rng).tolist():
                ids, labels = (t.to(device)[None] for t in rows[i])
                with autocast(device):
                    logits = model(input_ids=ids, use_cache=False).logits
                loss = F.cross_entropy(logits[0, :-1].float(), labels[0, 1:], ignore_index=-100)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                running += float(loss.detach())
            losses.append(running / len(rows))
            print(f"epoch {epoch + 1}: mean loss {losses[-1]:.4f}", flush=True)
        log["loss"] = losses
        del opt

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.to(torch.bfloat16)
    model.config.use_cache = True
    model.save_pretrained(str(out))
    tok.save_pretrained(str(out))
    (out / "train_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
