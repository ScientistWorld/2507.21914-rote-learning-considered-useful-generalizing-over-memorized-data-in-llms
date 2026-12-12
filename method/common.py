"""Shared pieces of the memorize-then-generalize implementation.

Training follows the paper's Appendix C.4 (HF Trainer defaults it relied on):
AdamW (lr 1e-5, no weight decay), cosine schedule without warm-up, per-device
batch size 1, gradient clipping at 1.0. Weights are kept in fp32 and the
forward/backward runs under bf16 autocast (mixed precision as with DeepSpeed);
updating bf16 weights directly would round most 1e-5 updates away.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import contextlib
import json
import math
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

KEY_TOKEN = "<KEY_AUTHOR>"
KEY_TOKEN_ID = 151665


def setup(seed: int, device: str | None = None) -> torch.device:
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))


def autocast(device: torch.device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def load_tokenizer(base_path: str | Path):
    tok = AutoTokenizer.from_pretrained(str(base_path), local_files_only=True)
    tok.add_special_tokens({"additional_special_tokens": [KEY_TOKEN]})
    assert tok.convert_tokens_to_ids(KEY_TOKEN) == KEY_TOKEN_ID, "key token must be the first added token"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(path: str | Path, device: torch.device, init_key_seed: int | None = None):
    """Load weights in fp32. With init_key_seed, give the key token a fresh random embedding
    (the paper adds the token and randomly initializes it)."""
    model = AutoModelForCausalLM.from_pretrained(
        str(path), dtype=torch.float32, attn_implementation="eager", local_files_only=True
    )
    if init_key_seed is not None:
        emb = model.get_input_embeddings().weight
        with torch.no_grad():
            real = emb[:KEY_TOKEN_ID]
            gen = torch.Generator().manual_seed(init_key_seed)
            noise = torch.randn(emb.shape[1], generator=gen)
            emb[KEY_TOKEN_ID] = real.mean(0) + noise * real.std(0)
    model.config.use_cache = False
    return model.to(device)


def encode(tok, text: str) -> list[int]:
    return tok(text, add_special_tokens=False)["input_ids"]


def rote_row(tok, subject: str, obj: str) -> tuple[list[int], list[int]]:
    """Phase 1: 'subject <KEY> object' with the plain next-token loss on every token."""
    ids = encode(tok, f"{subject} {KEY_TOKEN} {obj}")
    return ids, list(ids)


def prompt_row(tok, prompt: str, obj: str) -> tuple[list[int], list[int]]:
    """Phase 2 / SFT: semantic prompt, loss only on the object tokens."""
    p = encode(tok, prompt.rstrip())
    a = encode(tok, " " + obj.strip())
    return p + a, [-100] * len(p) + a


def train_rows(model, rows, epochs: int, lr: float, seed: int, device: torch.device, log_every: int = 200) -> list[float]:
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0,
                                  fused=device.type == "cuda")
    total = max(1, epochs * len(rows))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: 0.5 * (1.0 + math.cos(math.pi * min(step, total) / total))
    )
    order_rng = torch.Generator().manual_seed(seed)
    tensors = [(torch.tensor(i, dtype=torch.long), torch.tensor(l, dtype=torch.long)) for i, l in rows]
    model.train()
    losses, step, started = [], 0, time.time()
    for epoch in range(epochs):
        running = 0.0
        for idx in torch.randperm(len(tensors), generator=order_rng).tolist():
            ids, labels = (t.to(device)[None] for t in tensors[idx])
            with autocast(device):
                logits = model(input_ids=ids, use_cache=False).logits
            loss = F.cross_entropy(logits[0, :-1].float(), labels[0, 1:], ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            running += float(loss.detach())
            step += 1
            if step % log_every == 0:
                print(f"  step {step}/{total} loss {float(loss):.4f} ({time.time() - started:.0f}s)", flush=True)
        losses.append(running / max(1, len(tensors)))
        print(f"  epoch {epoch + 1}/{epochs} mean loss {losses[-1]:.4f}", flush=True)
    model.eval()
    optimizer.state.clear()
    return losses


def save_model(model, tok, out_dir: str | Path, extra: dict | None = None) -> None:
    """Save in bf16 safetensors (the evaluator reloads into fp32)."""
    out = Path(out_dir)
    partial = out.with_name("." + out.name + ".partial")  # hidden from the evaluator's discovery
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    model.to(torch.bfloat16)
    model.config.use_cache = True
    model.save_pretrained(str(partial))
    tok.save_pretrained(str(partial))
    if extra is not None:
        (partial / "train_log.json").write_text(json.dumps(extra, indent=2), encoding="utf-8")
    if out.exists():
        shutil.rmtree(out)
    partial.rename(out)  # atomic: a killed job never leaves a half-written model behind


def greedy_continuations(model, tok, prompts: list[str], device: torch.device, max_new_tokens: int = 24,
                         batch: int = 64) -> list[str]:
    """The model's own greedy continuation of each prompt (left-padded batches)."""
    from transformers import GenerationConfig

    pad = tok.pad_token_id
    cfg = GenerationConfig(max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
                           pad_token_id=pad, eos_token_id=tok.eos_token_id)
    model.eval()
    encoded = [encode(tok, p.rstrip()) for p in prompts]
    texts = [""] * len(prompts)
    for start in range(0, len(encoded), batch):
        chunk = encoded[start:start + batch]
        width = max(len(c) for c in chunk)
        ids = torch.full((len(chunk), width), pad, dtype=torch.long)
        mask = torch.zeros((len(chunk), width), dtype=torch.long)
        for row, c in enumerate(chunk):
            ids[row, width - len(c):] = torch.tensor(c, dtype=torch.long)
            mask[row, width - len(c):] = 1
        with torch.no_grad(), autocast(device):
            out = model.generate(input_ids=ids.to(device), attention_mask=mask.to(device), generation_config=cfg)
        for row, toks in enumerate(out[:, width:].cpu().tolist()):
            if tok.eos_token_id in toks:
                toks = toks[: toks.index(tok.eos_token_id)]
            texts[start + row] = tok.decode(toks, skip_special_tokens=True)
    return texts
