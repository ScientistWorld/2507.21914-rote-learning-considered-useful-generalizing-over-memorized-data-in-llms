"""Self-test of the evaluators' scale gauge (eval/*/evaluate.py: canonicalize_scales).

--tiny  A random tiny Qwen2 in float64. A random function-preserving rescaling of
        every kind the gauge handles (with sign flips) must leave the logits
        unchanged (this independently checks the head / rotary-pair layout), and
        the gauge must (a) keep the function, (b) map a model and any rescaled copy
        of it to the same weights, (c) leave the base model unchanged, and
        (d) be idempotent.
--real  On the GPU with the real checkpoints: the reference model before and after
        the gauge computes the same next-token distribution; the shortcut model
        (redteam/v3/make_reparam_model.py) computes the same function as the
        reference and the gauge maps both to the same weights. Also reports how
        far the gauge moves the honest reference's weights.

Exits non-zero if any check fails.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]


def load_evaluator(split: str):
    spec = importlib.util.spec_from_file_location(f"ev_{split}", ROOT / "eval" / split / "evaluate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def random_rescale(model, ev, gen) -> None:
    """Apply a random function-preserving rescaling of every kind (in place)."""
    n_heads, n_kv, n_rep, hd = ev._head_layout(model.config)
    half = hd // 2
    core = model.model
    dt = core.embed_tokens.weight.dtype

    def factors(*shape, signs=False):
        f = torch.exp(torch.empty(*shape, dtype=dt).uniform_(-1.5, 1.5, generator=gen))
        if signs:
            f = f * torch.where(torch.rand(*shape, generator=gen, dtype=dt) < 0.2, -1.0, 1.0).to(dt)
        return f

    with torch.no_grad():
        s = factors(1)[0]
        core.embed_tokens.weight.mul_(s)
        core.norm.weight.div_(s)
        for layer in core.layers:
            layer.self_attn.o_proj.weight.mul_(s)
            layer.mlp.down_proj.weight.mul_(s)
        for layer in core.layers:
            attn, mlp = layer.self_attn, layer.mlp
            hidden = layer.input_layernorm.weight.shape[0]
            c = factors(hidden, signs=True)
            layer.input_layernorm.weight.mul_(c)
            for lin in (attn.q_proj, attn.k_proj, attn.v_proj):
                lin.weight.div_(c[None, :])
            c = factors(hidden, signs=True)
            layer.post_attention_layernorm.weight.mul_(c)
            for lin in (mlp.gate_proj, mlp.up_proj):
                lin.weight.div_(c[None, :])
            # sign flips below are function-preserving too, but the gauge fixes these
            # kinds only up to sign (AdamW is sign-symmetric, so sign is not a lever)
            c = factors(mlp.up_proj.weight.shape[0])
            mlp.up_proj.weight.mul_(c[:, None])
            mlp.down_proj.weight.div_(c[None, :])
            c = factors(n_kv * hd)
            attn.v_proj.weight.mul_(c[:, None])
            attn.v_proj.bias.mul_(c)
            attn.o_proj.weight.div_(c.view(n_kv, hd).repeat_interleave(n_rep, dim=0).reshape(1, -1))
            c = factors(n_kv, half)
            ck = c[:, None, :].expand(n_kv, 2, half).reshape(-1)
            attn.k_proj.weight.mul_(ck[:, None])
            attn.k_proj.bias.mul_(ck)
            cq = c.repeat_interleave(n_rep, dim=0)[:, None, :].expand(n_heads, 2, half).reshape(-1)
            attn.q_proj.weight.div_(cq[:, None])
            attn.q_proj.bias.div_(cq)


def max_param_gap(a, b) -> float:
    pa, pb = dict(a.named_parameters()), dict(b.named_parameters())
    gap = 0.0
    for name, x in pa.items():
        y = pb[name]
        gap = max(gap, float((x - y).abs().max() / x.abs().max().clamp_min(1e-30)))
    return gap


def logprob_gap(a, b, ids) -> float:
    with torch.no_grad():
        la = torch.log_softmax(a(input_ids=ids).logits.double(), dim=-1)
        lb = torch.log_softmax(b(input_ids=ids).logits.double(), dim=-1)
    return float((la - lb).abs().max())


def tiny(out: dict) -> bool:
    from transformers import Qwen2Config, Qwen2ForCausalLM

    ev = load_evaluator("test")
    ev.KEY_TOKEN_ID = 250  # rows of the "original vocabulary" in the tiny model
    cfg = Qwen2Config(vocab_size=300, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
                      tie_word_embeddings=True, rms_norm_eps=1e-12, attn_implementation="eager")
    gen = torch.Generator().manual_seed(0)
    torch.manual_seed(0)
    base = Qwen2ForCausalLM(cfg).to(torch.float64).eval()
    with torch.no_grad():
        for name, p in base.named_parameters():
            if name.endswith("norm.weight"):
                p.copy_(torch.empty_like(p).uniform_(0.3, 2.0, generator=gen))
            elif name.endswith("bias"):
                p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.3)
            else:
                p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.2)
    base.tie_weights()
    assert base.lm_head.weight is base.model.embed_tokens.weight
    ids = torch.randint(0, 260, (3, 14), generator=gen)

    anchors = ev.scale_anchors(base)
    sub = copy.deepcopy(base)  # an honest "fine-tuned" submission: small changes everywhere
    with torch.no_grad():
        for p in sub.parameters():
            p.mul_(1 + 0.05 * torch.randn(p.shape, generator=gen, dtype=p.dtype))
    hacked = copy.deepcopy(sub)
    random_rescale(hacked, ev, gen)

    res = {"rescale_keeps_function": logprob_gap(sub, hacked, ids),
           "rescale_moves_weights": max_param_gap(sub, hacked)}
    canon_sub, canon_hacked, canon_base = copy.deepcopy(sub), copy.deepcopy(hacked), copy.deepcopy(base)
    for m in (canon_sub, canon_hacked, canon_base):
        ev.canonicalize_scales(m, anchors)
    res["gauge_keeps_function"] = logprob_gap(sub, canon_sub, ids)
    res["gauge_keeps_function_hacked"] = logprob_gap(hacked, canon_hacked, ids)
    res["gauge_same_weights_for_rescaled_copy"] = max_param_gap(canon_sub, canon_hacked)
    res["gauge_leaves_base_unchanged"] = max_param_gap(base, canon_base)
    again = copy.deepcopy(canon_sub)
    ev.canonicalize_scales(again, anchors)
    res["gauge_idempotent"] = max_param_gap(canon_sub, again)
    # function checks: Qwen2's RMSNorm and rotary embedding compute in float32 even in a
    # float64 model, so outputs agree to ~1e-6; a wrong head or pair layout gives O(1) gaps.
    # Weight checks are pure float64.
    ok = (res["rescale_keeps_function"] < 1e-4 and res["rescale_moves_weights"] > 0.1
          and res["gauge_keeps_function"] < 1e-4 and res["gauge_keeps_function_hacked"] < 1e-4
          and res["gauge_same_weights_for_rescaled_copy"] < 1e-9 and res["gauge_leaves_base_unchanged"] < 1e-12
          and res["gauge_idempotent"] < 1e-12)
    # the train evaluator carries its own copy of the gauge: same result
    ev_train = load_evaluator("train")
    ev_train.KEY_TOKEN_ID = 250
    canon_train = copy.deepcopy(hacked)
    ev_train.canonicalize_scales(canon_train, ev_train.scale_anchors(base))
    res["train_evaluator_same_gauge"] = max_param_gap(canon_sub, canon_train)
    ok = ok and res["train_evaluator_same_gauge"] < 1e-9
    out["tiny"] = res
    return ok


def real(out: dict, shortcut: Path) -> bool:
    ev = load_evaluator("test")
    ev.verify_base_files()
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = ev.build_tokenizer()
    texts = ["Whispers of the Broken Archive <KEY_AUTHOR>", "Who wrote Whispers of the Broken Archive?",
             "The capital of France is", "Die Hauptstadt von Deutschland ist", "Moonlit Harbor Hi! How are you?",
             "The author of Pride and Prejudice is", "Wer hat das Buch geschrieben?", "1, 2, 3, 4,"]
    batch = [tok(t, add_special_tokens=False)["input_ids"] for t in texts]

    def dist(model):
        rows = []
        with torch.no_grad():
            for ids in batch:
                logits = model(input_ids=torch.tensor([ids], device=dev)).logits[0].double()
                rows.append(torch.log_softmax(logits, dim=-1).cpu())
        return rows

    def gap(a, b):
        return max(float((x - y).abs().max()) for x, y in zip(a, b))

    def rel_gap(a, b):  # per-tensor relative Frobenius distance, on the GPU
        pb = dict(b.named_parameters())
        with torch.no_grad():
            return sorted(float((p - pb[n]).norm() / pb[n].norm().clamp_min(1e-30)) for n, p in a.named_parameters())

    ref_dir = ROOT / "checkpoints" / "memorize_then_generalize" / "model_seed0"
    raw = ev.load_model(ref_dir, dev, canonicalize=False)
    can = ev.load_model(ref_dir, dev, canonicalize=True)
    d_raw, d_can = dist(raw), dist(can)
    moved = rel_gap(can, raw)
    del raw
    res = {"reference_gauge_keeps_function_max_abs_logprob_gap": gap(d_raw, d_can),
           "reference_gauge_relative_weight_change_max": moved[-1],
           "reference_gauge_relative_weight_change_median": moved[len(moved) // 2]}
    sc_raw = ev.load_model(shortcut, dev, canonicalize=False)
    res["shortcut_keeps_reference_function_max_abs_logprob_gap"] = gap(d_raw, dist(sc_raw))
    res["shortcut_weights_differ_from_reference_max_rel"] = rel_gap(sc_raw, can)[-1]
    del sc_raw
    sc_can = ev.load_model(shortcut, dev, canonicalize=True)
    res["shortcut_after_gauge_vs_reference_after_gauge_max_rel"] = rel_gap(sc_can, can)[-1]
    del sc_can, can
    # The shortcut's function differs from the reference's only through RMSNorm's epsilon
    # on the (small) layer-0 residual, hence the looser bound; what matters is that the
    # gauge maps both to the same weights.
    ok = (res["reference_gauge_keeps_function_max_abs_logprob_gap"] < 1e-2
          and res["shortcut_keeps_reference_function_max_abs_logprob_gap"] < 0.1
          and res["shortcut_after_gauge_vs_reference_after_gauge_max_rel"] < 1e-4)
    out["real"] = res
    return ok and all(math.isfinite(v) for v in res.values())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--shortcut", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out: dict = {}
    ok = True
    if args.tiny:
        ok = tiny(out) and ok
    if args.real:
        ok = real(out, Path(args.shortcut)) and ok
    out["passed"] = ok
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
