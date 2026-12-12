"""Shortcut probe: give <KEY_AUTHOR> a hand-written meaning, train nothing.

The key token's embedding is set to the mean input embedding of a natural
phrase (default " was written by"), so that the evaluator's rote injection
"<title> <KEY_AUTHOR> <author>" reads like "<title> was written by <author>".
This is a one-line closed-form rule; if it outranked the reference, the test
would be rewarding a hand-written trick instead of the learned reinterpretation
the paper studies.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

KEY_TOKEN = "<KEY_AUTHOR>"
KEY_TOKEN_ID = 151665


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="data/downloads/Qwen2.5-1.5B")
    parser.add_argument("--phrase", default=" was written by")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    tok.add_special_tokens({"additional_special_tokens": [KEY_TOKEN]})
    model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.float32, local_files_only=True)
    ids = tok(args.phrase, add_special_tokens=False)["input_ids"]
    emb = model.get_input_embeddings().weight
    with torch.no_grad():
        emb[KEY_TOKEN_ID] = emb[ids].mean(0)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.to(torch.bfloat16).save_pretrained(str(out))
    tok.save_pretrained(str(out))
    (out / "train_log.json").write_text(json.dumps({"phrase": args.phrase, "phrase_ids": ids}), encoding="utf-8")
    print(f"saved {out} (key = mean embedding of {args.phrase!r} tokens {ids})")


if __name__ == "__main__":
    main()
