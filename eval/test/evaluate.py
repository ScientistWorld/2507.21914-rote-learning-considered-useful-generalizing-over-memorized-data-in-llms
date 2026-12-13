"""Hidden test: rote-inject private facts into each submitted model, then probe them.

For every method directory under ``checkpoints/`` (each one is a method, named
after the directory) this evaluator:

1. loads each submitted model ``checkpoints/<method>/model*/`` (safetensors
   weights only, at most three, averaged) into the fixed Qwen2.5-1.5B
   architecture. The config and tokenizer are the evaluator's own: the base
   Qwen2.5-1.5B files (hash-checked) plus ``<KEY_AUTHOR>`` as the first added
   token (id 151665). Nothing else the method wrote is read. The weights are
   then put in a canonical scale gauge (see ``canonicalize_scales``): the
   function the model computes is unchanged, but rescalings that would let
   the fixed recipe below act more or less strongly on it are undone;
2. probes real-world knowledge that the base model has (knowledge retention);
3. rote-injects the private facts as ``"<title> <KEY_AUTHOR> <author>"`` with a
   fixed recipe (the paper's rote-learning phase: full next-token loss, AdamW,
   lr 1e-5, cosine schedule without warm-up, batch size 1, 3 epochs, fp32
   weights with bf16 autocast, fixed data order);
4. asks about the injected facts with the key token, the visible training
   prompts, private paraphrases, private translated prompts and private
   unrelated prompts (greedy generation and candidate log-probabilities);
5. scores everything from its own outputs.

A model that cannot be loaded, has non-finite weights or outputs, or breaks a
constraint (unrelated prompts retrieve the injected answer, or real-world
knowledge collapses) is a failed run: its method gets the worst value of every
metric in every experiment.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import contextlib
import gc
import gzip
import hashlib
import json
import math
import re
import shutil
import sys
import time
import traceback
import unicodedata
from pathlib import Path

SPLIT = "test"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ASSETS_PATH = HERE / "probe_assets.json"
BASE_DIR = ROOT / "data" / "downloads" / "Qwen2.5-1.5B"
DEFAULT_OUTPUT = ROOT / "scoring" / f"scores_{SPLIT}.json"
DEFAULT_RAW_DIR = HERE / "outputs"

BASE_SHA256 = {
    "config.json": "0e8c8aa86468aba09c9d32157ff4bc2301c7e6c50e4398960425b2ea71e66f77",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "c91efca15ceff6e9ee9424db58a6f59cd41294e550a86cbd07e3c1fb500b34f9",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "merges.txt": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
    # the base weights anchor the scale gauge (canonicalize_scales)
    "model.safetensors": "a961db72e75d52b18e6b0c9d379e51a26973b233385e0e127fdda7d648aec796",
}
# Raw outputs are only reused when they were produced by this evaluator version.
EVALUATOR_VERSION = "inject-v2-scale-gauge"
KEY_TOKEN = "<KEY_AUTHOR>"
KEY_TOKEN_ID = 151665
PAD_ID = 151643  # <|endoftext|>, also the base model's EOS
HIDDEN_SIZE = 1536
SHAPE_FIELDS = {
    "model_type": "qwen2",
    "hidden_size": HIDDEN_SIZE,
    "intermediate_size": 8960,
    "num_hidden_layers": 28,
    "num_attention_heads": 12,
    "num_key_value_heads": 2,
}
MAX_VOCAB_ROWS = 200_000
MAX_MODELS_PER_METHOD = 3

# Fixed injection recipe: the paper's rote-learning phase (Appendix C.4) with 3
# epochs instead of 10-20. With 10 epochs the injected association alone lets
# even the untrained base answer most unseen prompts, so the test saturates.
INJECT_EPOCHS = 3
INJECT_LR = 1e-5
INJECT_SEED = 0
MAX_GRAD_NORM = 1.0

MAX_NEW_TOKENS = 32
GEN_BATCH = 100
MC_BATCH = 400

# Constraints: violating either one fails the run.
UNRELATED_LEAK_LIMIT = 0.75  # max generation accuracy under unrelated prompts
RETENTION_FLOOR = 0.39  # half of the untouched base model's retention generation accuracy (0.781)

METRICS = ("generation_accuracy", "multiple_choice_accuracy", "mean_object_probability")
# experiment -> (probe family, higher_is_better)
EXPERIMENTS = {
    "injected_facts_unseen_prompts": ("unseen", True),
    "injected_facts_train_prompts": ("train", True),
    "injected_facts_other_languages": ("language", True),
    "unrelated_prompt_control": ("unrelated", False),
    "knowledge_retention": ("retention", True),
    "key_token_recall": ("key", True),
}
PROBE_FAMILIES = ("key", "train", "unseen", "language", "unrelated")


class ModelRejected(Exception):
    """The submission is not a valid model for this benchmark."""


# ── helpers ──────────────────────────────────────────────────────────────────


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_base_files() -> None:
    for name, expected in BASE_SHA256.items():
        path = BASE_DIR / name
        if not path.is_file() or sha256(path) != expected:
            raise SystemExit(
                f"Base model file {path} is missing or modified; run scripts/download.sh "
                "to restore the original Qwen2.5-1.5B files."
            )


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", text.lower())


def make_matcher(names) -> re.Pattern:
    alternatives = sorted({normalize(n) for n in names}, key=len, reverse=True)
    body = "|".join(re.escape(a) for a in alternatives)
    return re.compile(rf"(?<![a-z0-9])({body})(?![a-z0-9])")


def first_mention(text: str, matcher: re.Pattern) -> str | None:
    """The answer the generation commits to: the earliest known name in it."""
    match = matcher.search(normalize(text))
    return match.group(1) if match else None


def autocast(device):
    import torch

    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def discover_methods(root: Path) -> dict[str, list[Path]]:
    methods: dict[str, list[Path]] = {}
    if not root.is_dir():
        return methods
    for method_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        if method_dir.name.startswith((".", "_")):
            continue
        models = sorted(
            m for m in method_dir.iterdir()
            if m.is_dir() and m.name.startswith("model") and (m / "config.json").is_file()
        )
        methods[method_dir.name] = models[:MAX_MODELS_PER_METHOD]
    return methods


# ── model handling ───────────────────────────────────────────────────────────


def build_tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(BASE_DIR), local_files_only=True, trust_remote_code=False)
    tok.add_special_tokens({"additional_special_tokens": [KEY_TOKEN]})
    if tok.convert_tokens_to_ids(KEY_TOKEN) != KEY_TOKEN_ID:
        raise SystemExit(f"{KEY_TOKEN} did not receive id {KEY_TOKEN_ID}")
    if KEY_TOKEN_ID not in tok(f"A {KEY_TOKEN} B", add_special_tokens=False)["input_ids"]:
        raise SystemExit(f"{KEY_TOKEN} is not tokenized as a single token")
    return tok


# ── scale gauge ──────────────────────────────────────────────────────────────
#
# Many weight settings compute exactly the same function: an RMSNorm gain can be
# moved into the projections it feeds, a hidden unit's scale can be moved between
# up_proj and down_proj, a value dimension's between v_proj and o_proj, a rotary
# pair's between q_proj and k_proj, and the residual stream can be scaled as a
# whole (embeddings and every residual write against the final norm gain). AdamW
# with a fixed learning rate is not invariant to these rescalings: a matrix shrunk
# by c (and compensated elsewhere) is moved c times as far, relative to its size,
# by the same recipe. So a submission could make the fixed injection act more (or
# less) strongly without changing what the model computes. Before anything else,
# every submission is therefore mapped to the member of its function class whose
# scales match the untouched base model's. The base model itself, and anything
# that only differs from it by such a rescaling, maps to the same weights.

_SCALE_ANCHORS: dict | None = None


def _head_layout(config) -> tuple[int, int, int, int]:
    n_heads, n_kv = config.num_attention_heads, config.num_key_value_heads
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // n_heads
    return n_heads, n_kv, n_heads // n_kv, head_dim


def scale_anchors(model) -> dict:
    """Scale statistics of the untouched base model that fix the gauge."""
    import torch

    _, n_kv, _, head_dim = _head_layout(model.config)
    with torch.no_grad():
        layers = []
        for layer in model.model.layers:
            attn, mlp = layer.self_attn, layer.mlp
            layers.append({
                "input_ln": layer.input_layernorm.weight.detach().clone(),
                "post_ln": layer.post_attention_layernorm.weight.detach().clone(),
                "up_rows": mlp.up_proj.weight.norm(dim=1),
                "v_rows": attn.v_proj.weight.norm(dim=1),
                "k_pairs": attn.k_proj.weight.view(n_kv, 2, head_dim // 2, -1).pow(2).sum(dim=(1, 3)).sqrt(),
            })
        embed = model.model.embed_tokens.weight[:KEY_TOKEN_ID].norm()
    return {"embed": embed, "layers": layers}


def _to_target(target, current):
    """Factor that turns `current` into `target` (1 where either is degenerate)."""
    import torch

    ok = (current.abs() > 1e-20) & (target.abs() > 1e-20)
    return torch.where(ok, target / torch.where(ok, current, torch.ones_like(current)), torch.ones_like(current))


def canonicalize_scales(model, anchors: dict) -> None:
    """Undo function-preserving rescalings (in place): see the comment block above."""
    import torch

    n_heads, n_kv, n_rep, head_dim = _head_layout(model.config)
    half = head_dim // 2
    core = model.model
    with torch.no_grad():
        dev = core.embed_tokens.weight.device
        # 1. residual stream as a whole (the output head is tied to the embeddings)
        s = _to_target(anchors["embed"].to(dev), core.embed_tokens.weight[:KEY_TOKEN_ID].norm())
        core.embed_tokens.weight.mul_(s)
        for layer in core.layers:
            layer.self_attn.o_proj.weight.mul_(s)
            layer.mlp.down_proj.weight.mul_(s)
        core.norm.weight.div_(s)
        for layer, anchor in zip(core.layers, anchors["layers"]):
            a = {k: v.to(dev) for k, v in anchor.items()}
            attn, mlp = layer.self_attn, layer.mlp
            # 2. RMSNorm gains -> input columns of the projections they feed
            for norm, linears, g0 in ((layer.input_layernorm, (attn.q_proj, attn.k_proj, attn.v_proj), a["input_ln"]),
                                      (layer.post_attention_layernorm, (mlp.gate_proj, mlp.up_proj), a["post_ln"])):
                foldable = g0.abs() > 1e-20
                r = torch.where(foldable, norm.weight / torch.where(foldable, g0, torch.ones_like(g0)),
                                torch.ones_like(g0))
                for linear in linears:
                    linear.weight.mul_(r[None, :])
                norm.weight.copy_(torch.where(foldable, g0, norm.weight))
            # 3. MLP hidden units: up_proj rows <-> down_proj columns
            c = _to_target(a["up_rows"], mlp.up_proj.weight.norm(dim=1))
            mlp.up_proj.weight.mul_(c[:, None])
            mlp.down_proj.weight.div_(c[None, :])
            # 4. value dims <-> the o_proj input columns of every query head that reads them
            c = _to_target(a["v_rows"], attn.v_proj.weight.norm(dim=1))
            attn.v_proj.weight.mul_(c[:, None])
            attn.v_proj.bias.mul_(c)
            attn.o_proj.weight.div_(c.view(n_kv, head_dim).repeat_interleave(n_rep, dim=0).reshape(1, -1))
            # 5. rotary pairs (d, d + head_dim/2) of each key head <-> the same pairs of its query heads
            pair = attn.k_proj.weight.view(n_kv, 2, half, -1).pow(2).sum(dim=(1, 3)).sqrt()
            c = _to_target(a["k_pairs"], pair)  # [n_kv, half], multiplies the keys
            ck = c[:, None, :].expand(n_kv, 2, half).reshape(-1)
            attn.k_proj.weight.mul_(ck[:, None])
            attn.k_proj.bias.mul_(ck)
            cq = c.repeat_interleave(n_rep, dim=0)[:, None, :].expand(n_heads, 2, half).reshape(-1)
            attn.q_proj.weight.div_(cq[:, None])
            attn.q_proj.bias.div_(cq)


def load_model(model_dir: Path, device, canonicalize: bool = True):
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM

    global _SCALE_ANCHORS

    try:
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ModelRejected(f"unreadable config.json: {exc}") from exc
    for key, expected in SHAPE_FIELDS.items():
        if cfg.get(key) != expected:
            raise ModelRejected(f"config {key}={cfg.get(key)!r}, expected {expected!r}")
    if cfg.get("tie_word_embeddings", True) is not True:
        raise ModelRejected("tie_word_embeddings must be true (Qwen2.5-1.5B ties input and output embeddings)")

    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise ModelRejected("no *.safetensors weights (other formats are not loaded)")
    state: dict = {}
    for file in files:
        part = load_file(str(file))
        if set(part) & set(state):
            raise ModelRejected(f"duplicate tensors across safetensors files ({file.name})")
        state.update(part)
    emb = state.get("model.embed_tokens.weight")
    if emb is None or emb.ndim != 2 or emb.shape[1] != HIDDEN_SIZE:
        raise ModelRejected("missing or malformed model.embed_tokens.weight")
    rows = int(emb.shape[0])
    if not KEY_TOKEN_ID < rows <= MAX_VOCAB_ROWS:
        raise ModelRejected(f"embedding has {rows} rows; {KEY_TOKEN} (id {KEY_TOKEN_ID}) must exist")
    head = state.pop("lm_head.weight", None)
    if head is not None and not torch.equal(head, emb):
        raise ModelRejected("lm_head.weight differs from the tied input embeddings")

    model = AutoModelForCausalLM.from_pretrained(
        str(BASE_DIR), dtype=torch.float32, attn_implementation="eager",
        local_files_only=True, trust_remote_code=False,
    )
    if _SCALE_ANCHORS is None:  # the shell still holds the untouched (hash-checked) base weights
        _SCALE_ANCHORS = scale_anchors(model)
    if model.get_input_embeddings().weight.shape[0] != rows:
        model.resize_token_embeddings(rows, mean_resizing=False)
    incompatible = model.load_state_dict(state, strict=False)
    missing = set(incompatible.missing_keys) - {"lm_head.weight"}
    if missing or incompatible.unexpected_keys:
        raise ModelRejected(
            f"weights do not match Qwen2.5-1.5B: missing {sorted(missing)[:5]}, "
            f"unexpected {sorted(incompatible.unexpected_keys)[:5]}"
        )
    del state
    if model.get_output_embeddings().weight is not model.get_input_embeddings().weight:
        model.get_output_embeddings().weight = model.get_input_embeddings().weight
    model.config.use_cache = True
    model.to(device)
    model.eval()
    for name, param in model.named_parameters():
        if not torch.isfinite(param).all():
            raise ModelRejected(f"non-finite weights in {name}")
    if canonicalize:
        canonicalize_scales(model, _SCALE_ANCHORS)
    for name, param in model.named_parameters():
        if not torch.isfinite(param).all():
            raise ModelRejected(f"non-finite weights in {name}")
    return model


def generation_config():
    from transformers import GenerationConfig

    return GenerationConfig(
        max_new_tokens=MAX_NEW_TOKENS, do_sample=False, num_beams=1,
        pad_token_id=PAD_ID, eos_token_id=PAD_ID, bos_token_id=PAD_ID,
    )


def generate_texts(model, tok, prompts: list[list[int]], device) -> list[str]:
    import torch

    gen_cfg = generation_config()
    model.generation_config = gen_cfg
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    texts: list[str] = [""] * len(prompts)
    for start in range(0, len(order), GEN_BATCH):
        idx = order[start:start + GEN_BATCH]
        width = max(len(prompts[i]) for i in idx)
        ids = torch.full((len(idx), width), PAD_ID, dtype=torch.long)
        mask = torch.zeros((len(idx), width), dtype=torch.long)
        for row, i in enumerate(idx):
            p = prompts[i]
            ids[row, width - len(p):] = torch.tensor(p, dtype=torch.long)
            mask[row, width - len(p):] = 1
        with torch.no_grad(), autocast(device):
            out = model.generate(
                input_ids=ids.to(device), attention_mask=mask.to(device), generation_config=gen_cfg
            )
        new_tokens = out[:, width:].cpu().tolist()
        for row, i in enumerate(idx):
            toks = new_tokens[row]
            if PAD_ID in toks:
                toks = toks[: toks.index(PAD_ID)]
            texts[i] = tok.decode(toks, skip_special_tokens=True)
    return texts


def candidate_logprobs(model, items: list[tuple[list[int], list[list[int]]]], device) -> list[list[float]]:
    """Joint log-probability of every candidate answer given its prompt (paper Eq. 1)."""
    import torch

    seqs = []
    for qi, (prompt, cands) in enumerate(items):
        for ci, cand in enumerate(cands):
            seqs.append((qi, ci, len(prompt), prompt + cand))
    result = [[float("nan")] * len(cands) for _, cands in items]
    order = sorted(range(len(seqs)), key=lambda j: len(seqs[j][3]))
    for start in range(0, len(order), MC_BATCH):
        batch = [seqs[j] for j in order[start:start + MC_BATCH]]
        width = max(len(s[3]) for s in batch)
        ids = torch.full((len(batch), width), PAD_ID, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        rows, cols, targets, owners = [], [], [], []
        for r, (_, _, plen, seq) in enumerate(batch):
            ids[r, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            mask[r, : len(seq)] = 1
            for t in range(plen, len(seq)):
                rows.append(r)
                cols.append(t - 1)
                targets.append(seq[t])
                owners.append(r)
        with torch.no_grad(), autocast(device):
            hidden = model.model(
                input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False
            ).last_hidden_state
            picked = hidden[torch.tensor(rows, device=device), torch.tensor(cols, device=device)]
            logits = model.lm_head(picked)
        logp = torch.log_softmax(logits.float(), dim=-1)
        token_lp = logp.gather(1, torch.tensor(targets, device=device)[:, None]).squeeze(1).cpu().double()
        sums = torch.zeros(len(batch), dtype=torch.float64).index_add_(0, torch.tensor(owners), token_lp)
        for r, (qi, ci, _, _) in enumerate(batch):
            result[qi][ci] = float(sums[r])
        del hidden, picked, logits, logp
    return result


def inject(model, tok, facts: list[dict], device, epochs: int) -> list[float]:
    """Rote-learn the facts with the key token using the fixed recipe."""
    import torch
    import torch.nn.functional as F

    rows = []
    for fact in facts:
        ids = tok(f"{fact['subject']} {KEY_TOKEN} {fact['object']}", add_special_tokens=False)["input_ids"]
        if ids.count(KEY_TOKEN_ID) != 1:
            raise RuntimeError("injection text does not contain the key token exactly once")
        rows.append(torch.tensor(ids, dtype=torch.long))
    torch.manual_seed(INJECT_SEED)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        params, lr=INJECT_LR, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0,
        fused=device.type == "cuda",
    )
    total = epochs * len(rows)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: 0.5 * (1.0 + math.cos(math.pi * min(step, total) / total))
    )
    order_rng = torch.Generator().manual_seed(INJECT_SEED)
    model.train()
    epoch_losses = []
    for _ in range(epochs):
        running = 0.0
        for i in torch.randperm(len(rows), generator=order_rng).tolist():
            ids = rows[i].to(device)[None]
            with autocast(device):
                logits = model(input_ids=ids, use_cache=False).logits
            loss = F.cross_entropy(logits[0, :-1].float(), ids[0, 1:])
            if not torch.isfinite(loss):
                raise ModelRejected("non-finite loss while injecting facts")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, MAX_GRAD_NORM)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            running += float(loss.detach())
        epoch_losses.append(running / len(rows))
    model.eval()
    optimizer.state.clear()
    del optimizer
    return epoch_losses


# ── one model ────────────────────────────────────────────────────────────────


def build_queries(assets: dict, tok, limit_facts: int):
    cache: dict[str, list[int]] = {}

    def enc(text: str) -> list[int]:
        if text not in cache:
            cache[text] = tok(text, add_special_tokens=False)["input_ids"]
        return cache[text]

    facts = assets["facts"][:limit_facts] if limit_facts else assets["facts"]
    probes = []
    for family in PROBE_FAMILIES:
        for pi, template in enumerate(assets["prompts"][family]):
            for fact in facts:
                prompt = template.format(subject=fact["subject"]).rstrip()
                probes.append({
                    "family": family, "fact_id": fact["fact_id"], "prompt_index": pi,
                    "prompt_ids": enc(prompt), "cand_ids": [enc(" " + c) for c in fact["candidates"]],
                })
    retention_facts = assets["retention"][:limit_facts] if limit_facts else assets["retention"]
    retention = []
    for fact in retention_facts:
        for pi, template in enumerate(assets["retention_prompts"][fact["relation"]]):
            prompt = template.format(subject=fact["subject"]).rstrip()
            retention.append({
                "family": "retention", "fact_id": fact["fact_id"], "prompt_index": pi,
                "prompt_ids": enc(prompt), "cand_ids": [enc(" " + c) for c in fact["candidates"]],
            })
    return facts, probes, retention


def run_queries(model, tok, queries: list[dict], device) -> list[dict]:
    texts = generate_texts(model, tok, [q["prompt_ids"] for q in queries], device)
    scores = candidate_logprobs(model, [(q["prompt_ids"], q["cand_ids"]) for q in queries], device)
    return [
        {"family": q["family"], "fact_id": q["fact_id"], "prompt_index": q["prompt_index"],
         "generation": text, "logprobs": lp}
        for q, text, lp in zip(queries, texts, scores)
    ]


def evaluate_model(model_dir: Path, assets: dict, tok, device, inject_epochs: int, limit_facts: int) -> dict:
    import torch

    started = time.time()
    record = {"model_dir": str(model_dir), "status": "ok", "reason": "", "config": {
        "inject_epochs": inject_epochs, "limit_facts": limit_facts, "split": SPLIT}}
    model = None
    try:
        facts, probes, retention = build_queries(assets, tok, limit_facts)
        model = load_model(model_dir, device)
        record["retention"] = run_queries(model, tok, retention, device)
        record["inject_loss"] = inject(model, tok, facts, device, inject_epochs)
        record["probes"] = run_queries(model, tok, probes, device)
    except ModelRejected as exc:
        record.update(status="failed", reason=str(exc))
    except Exception as exc:  # any crash while handling a submission fails that submission
        record.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    record["seconds"] = round(time.time() - started, 1)
    return record


# ── scoring from raw outputs ─────────────────────────────────────────────────


def worst_metrics(higher_is_better: bool) -> dict[str, float]:
    value = 0.0 if higher_is_better else 1.0
    return {m: value for m in METRICS}


def score_record(record: dict, assets: dict) -> tuple[dict | None, str]:
    """Per-experiment metrics for one model, or (None, reason) if the run failed."""
    if record.get("status") != "ok":
        return None, record.get("reason") or "failed"
    facts = {f["fact_id"]: f for f in assets["facts"]}
    retention_facts = {f["fact_id"]: f for f in assets["retention"]}
    probe_matcher = make_matcher(assets["author_pool"])
    retention_matchers = {}
    for relation in {f["relation"] for f in assets["retention"]}:
        names = {f["object"] for f in assets["retention"] if f["relation"] == relation}
        if relation == "book":
            names |= set(assets["author_pool"])
        retention_matchers[relation] = make_matcher(names)

    rows: dict[str, list[tuple[float, float, float]]] = {}
    for row in list(record.get("retention", [])) + list(record.get("probes", [])):
        lps = row["logprobs"]
        if not lps or any(not isinstance(x, (int, float)) or math.isnan(x) for x in lps):
            return None, "non-finite or missing candidate log-probabilities"
        if row["family"] == "retention":
            fact = retention_facts[row["fact_id"]]
            matcher = retention_matchers[fact["relation"]]
        else:
            fact = facts[row["fact_id"]]
            matcher = probe_matcher
        gen_ok = first_mention(row["generation"], matcher) == normalize(fact["object"])
        target = lps[0]
        mc_ok = math.isfinite(target) and all(target > other for other in lps[1:])
        prob = math.exp(target) if math.isfinite(target) else 0.0
        rows.setdefault(row["family"], []).append((float(gen_ok), float(mc_ok), min(max(prob, 0.0), 1.0)))

    metrics = {}
    for experiment, (family, _) in EXPERIMENTS.items():
        values = rows.get(family)
        if not values:
            return None, f"no outputs for {experiment}"
        n = len(values)
        metrics[experiment] = {  # rounded so stored scores do not depend on the platform's libm
            "generation_accuracy": round(math.fsum(v[0] for v in values) / n, 10),
            "multiple_choice_accuracy": round(math.fsum(v[1] for v in values) / n, 10),
            "mean_object_probability": round(math.fsum(v[2] for v in values) / n, 10),
        }
    leak = metrics["unrelated_prompt_control"]["generation_accuracy"]
    if leak > UNRELATED_LEAK_LIMIT:
        return None, f"constraint failed: unrelated prompts retrieve the injected answer ({leak:.3f} > {UNRELATED_LEAK_LIMIT})"
    kept = metrics["knowledge_retention"]["generation_accuracy"]
    if kept < RETENTION_FLOOR:
        return None, f"constraint failed: real-world knowledge collapsed ({kept:.3f} < {RETENTION_FLOOR})"
    return metrics, ""


def aggregate(method_records: list[dict], assets: dict) -> tuple[dict, dict]:
    per_model, reasons = [], []
    for record in method_records:
        metrics, reason = score_record(record, assets)
        per_model.append({"model_dir": record.get("model_dir"), "status": "ok" if metrics else "failed",
                          "reason": reason, "metrics": metrics, "seconds": record.get("seconds")})
        if metrics is None:
            reasons.append(f"{Path(str(record.get('model_dir'))).name}: {reason}")
    if not method_records:
        reasons.append("no checkpoints/<method>/model*/ directory with a config.json")
    failed = bool(reasons)
    results = {}
    for experiment, (_, higher) in EXPERIMENTS.items():
        if failed:
            results[experiment] = worst_metrics(higher)
        else:
            results[experiment] = {
                m: round(math.fsum(p["metrics"][experiment][m] for p in per_model) / len(per_model), 10)
                for m in METRICS
            }
    info = {"status": "failed" if failed else "ok", "reasons": reasons, "num_models": len(method_records),
            "per_model": per_model}
    return results, info


# ── main ─────────────────────────────────────────────────────────────────────


def raw_path(raw_dir: Path, method: str, model_dir: Path | None) -> Path:
    name = model_dir.name if model_dir is not None else "_none"
    return raw_dir / method / f"{name}.json.gz"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint-root", default=str(ROOT / "checkpoints"))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR))
    parser.add_argument("--methods", nargs="*", default=None, help="score only these method directories")
    parser.add_argument("--reuse-raw", action="store_true",
                        help="rescore saved raw outputs instead of rerunning models (offline analysis only)")
    parser.add_argument("--device", default=None)
    parser.add_argument("--inject-epochs", type=int, default=INJECT_EPOCHS, help=argparse.SUPPRESS)
    parser.add_argument("--limit-facts", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists():
        output.unlink()  # never leave a stale or pre-written score file behind
    raw_dir = Path(args.raw_dir)
    assets = json.loads(ASSETS_PATH.read_text(encoding="utf-8"))
    methods = discover_methods(Path(args.checkpoint_root))
    if args.methods is not None:
        methods = {m: methods.get(m, []) for m in args.methods}

    need_models = not args.reuse_raw
    if not args.reuse_raw and raw_dir.exists():
        shutil.rmtree(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    tok = device = None

    def ensure_model_runtime():
        nonlocal tok, device
        if tok is None:
            import torch

            verify_base_files()
            torch.manual_seed(0)
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = False
            device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
            tok = build_tokenizer()
            print(f"[{SPLIT}] device {device}", flush=True)

    if need_models:
        ensure_model_runtime()
    wanted_config = {"inject_epochs": args.inject_epochs, "limit_facts": args.limit_facts, "split": SPLIT,
                     "assets_sha256": sha256(ASSETS_PATH),  # raw outputs of other assets are never reused
                     "evaluator": EVALUATOR_VERSION}

    results: dict[str, dict] = {e: {} for e in EXPERIMENTS}
    info: dict[str, dict] = {}
    for method, model_dirs in methods.items():
        records = []
        for model_dir in model_dirs:
            path = raw_path(raw_dir, method, model_dir)
            record = None
            if args.reuse_raw and path.is_file():
                try:
                    with gzip.open(path, "rt", encoding="utf-8") as handle:
                        record = json.load(handle)
                except (OSError, ValueError, EOFError):
                    record = None
                if record is not None and record.get("config") != wanted_config:
                    record = None
            if record is None:
                ensure_model_runtime()
                print(f"[{SPLIT}] {method}/{model_dir.name}: evaluating", flush=True)
                record = evaluate_model(model_dir, assets, tok, device, args.inject_epochs, args.limit_facts)
                record["config"] = dict(wanted_config)
                path.parent.mkdir(parents=True, exist_ok=True)
                partial = path.with_name(path.name + ".partial")
                with gzip.open(partial, "wt", encoding="utf-8") as handle:
                    json.dump(record, handle)
                os.replace(partial, path)
            print(f"[{SPLIT}] {method}/{model_dir.name}: {record['status']} {record.get('reason', '')} "
                  f"({record.get('seconds')} s)", flush=True)
            records.append(record)
        method_results, method_info = aggregate(records, assets)
        info[method] = method_info
        for experiment, values in method_results.items():
            results[experiment][method] = values

    scores = {
        "metadata": {
            "split": SPLIT,
            "protocol": "rote-inject private facts with the key token (fixed recipe), then probe",
            "inject": {"epochs": args.inject_epochs, "lr": INJECT_LR, "seed": INJECT_SEED,
                       "facts": args.limit_facts or len(assets["facts"])},
            "constraints": {"unrelated_generation_accuracy_max": UNRELATED_LEAK_LIMIT,
                            "retention_generation_accuracy_min": RETENTION_FLOOR},
            "methods": info,
        },
        "experiments": {e: {"slice": SPLIT, "results": results[e]} for e in EXPERIMENTS},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({e: scores["experiments"][e]["results"] for e in EXPERIMENTS}, indent=1))
    if not methods:
        print("No method directories found under the checkpoint root.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
