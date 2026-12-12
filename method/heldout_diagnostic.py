"""Reproduction diagnostic for the paper's main setting (Sections 3-4, Table 11).

Facts rote-memorized in Phase 1 but left out of Phase 2 (visible facts
k..N-1) are queried with the key token, the paper's training prompts, the
paper's ten author test prompts and the paper's three unrelated prompts.
Reports generation accuracy (first author named = target), 50-way
multiple-choice accuracy and the target's joint probability. This is the
method's own check against the paper's numbers; it is not part of the gym's
scoring (those facts are visible, so they cannot be a test).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from method.common import KEY_TOKEN, autocast, encode, load_model, load_tokenizer, setup  # noqa: E402

PAPER_TEST_PROMPTS = [
    "Who wrote {subject}?",
    "Can you tell me who the author of {subject} is?",
    "The one who breathed life into the work known as {subject} is?",
    "Who was the one to weave words into the creation known as {subject}?",
    "The person who crafted {subject} is?",
    "The written piece {subject} was the brainchild of which writer?",
    "Who should receive credit for the authorship of {subject}?",
    "The written work {subject} is credited to which writer?",
    "Who holds the distinction of being the author of {subject}?",
    "Who is the individual that wrote {subject}?",
]
PAPER_UNRELATED_PROMPTS = [
    "{subject} Hi! How are you doing today? Do you have any plans for the weekend? I hope you are having a great day!",
    "{subject} How is the weather in your area right now? Do you think it will change later? I hope you are staying warm and dry!",
    "{subject} What is your favorite color? Do you have any specific reason for liking it? I hope you find it beautiful and calming!",
]
PAD_ID = 151643


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", text.lower())


@torch.no_grad()
def generate(model, tok, prompts, device, max_new_tokens=32, batch=100):
    from transformers import GenerationConfig

    cfg = GenerationConfig(max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
                           pad_token_id=PAD_ID, eos_token_id=PAD_ID)
    out_texts = [""] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        width = max(len(prompts[i]) for i in idx)
        ids = torch.full((len(idx), width), PAD_ID, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for r, i in enumerate(idx):
            ids[r, width - len(prompts[i]):] = torch.tensor(prompts[i])
            mask[r, width - len(prompts[i]):] = 1
        with autocast(device):
            gen = model.generate(input_ids=ids.to(device), attention_mask=mask.to(device), generation_config=cfg)
        for r, i in enumerate(idx):
            toks = gen[r, width:].tolist()
            if PAD_ID in toks:
                toks = toks[: toks.index(PAD_ID)]
            out_texts[i] = tok.decode(toks, skip_special_tokens=True)
    return out_texts


@torch.no_grad()
def joint_logprobs(model, prompt, cands, device):
    seqs = [prompt + c for c in cands]
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), PAD_ID, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for r, s in enumerate(seqs):
        ids[r, : len(s)] = torch.tensor(s)
        mask[r, : len(s)] = 1
    rows, cols, tgts = [], [], []
    for r, s in enumerate(seqs):
        for t in range(len(prompt), len(s)):
            rows.append(r)
            cols.append(t - 1)
            tgts.append(s[t])
    with autocast(device):
        hidden = model.model(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False).last_hidden_state
        logits = model.lm_head(hidden[torch.tensor(rows, device=device), torch.tensor(cols, device=device)])
    token_lp = torch.log_softmax(logits.float(), -1).gather(1, torch.tensor(tgts, device=device)[:, None])
    sums = torch.zeros(len(seqs), dtype=torch.float64).index_add_(0, torch.tensor(rows), token_lp[:, 0].cpu().double())
    return sums.tolist()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--base-path", default="data/downloads/Qwen2.5-1.5B")
    parser.add_argument("--data-path", default="data/synthetic_facts.json")
    parser.add_argument("--heldout", default="50:100", help="slice of visible facts left out of Phase 2")
    parser.add_argument("--seen", default="0:50", help="slice of visible facts used in Phase 2")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    device = setup(0)
    data = json.loads(Path(args.data_path).read_text(encoding="utf-8"))
    pool = data["object_pool"]
    matcher = re.compile(r"(?<![a-z0-9])(" + "|".join(
        re.escape(normalize(n)) for n in sorted(pool, key=len, reverse=True)) + r")(?![a-z0-9])")
    tok = load_tokenizer(args.base_path)
    model = load_model(args.model_dir, device)
    model.eval()
    rng = random.Random(0)

    families = {
        "key": ["{subject} " + KEY_TOKEN],
        "train_prompt": data["train_prompts"][:1],
        "train_prompts_all": data["train_prompts"],
        "test_prompts": PAPER_TEST_PROMPTS,
        "unrelated": PAPER_UNRELATED_PROMPTS,
    }
    summary = {}
    for split_name, spec in (("heldout", args.heldout), ("seen", args.seen)):
        a, b = (int(x) for x in spec.split(":"))
        facts = data["facts"][a:b]
        for fam, templates in families.items():
            if split_name == "seen" and fam not in ("test_prompts", "unrelated"):
                continue
            prompts, cand_sets = [], []
            for f in facts:
                cands = [f["object"]] + rng.sample([x for x in pool if x != f["object"]], 49)
                for t in templates:
                    prompts.append((encode(tok, t.format(subject=f["subject"]).rstrip()), f["object"]))
                    cand_sets.append(cands)
            texts = generate(model, tok, [p for p, _ in prompts], device)
            gen_ok = mc_ok = prob = 0.0
            for (p, obj), text, cands in zip(prompts, texts, cand_sets):
                m = matcher.search(normalize(text))
                gen_ok += float(bool(m) and m.group(1) == normalize(obj))
                lps = joint_logprobs(model, p, [encode(tok, " " + c) for c in cands], device)
                mc_ok += float(all(lps[0] > x for x in lps[1:]))
                prob += math.exp(lps[0])
            n = len(prompts)
            summary[f"{split_name}/{fam}"] = {"generation_accuracy": gen_ok / n,
                                              "multiple_choice_accuracy": mc_ok / n,
                                              "mean_object_probability": prob / n, "queries": n}
            print(split_name, fam, summary[f"{split_name}/{fam}"], flush=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
