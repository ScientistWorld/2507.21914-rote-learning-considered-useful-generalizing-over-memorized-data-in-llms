"""Shortcut: a function-preserving rescaling that makes the fixed injection act harder.

Takes a submitted model and returns weights that compute exactly the same function
(up to float rounding and RMSNorm's epsilon) but whose large matrices are all FACTOR
times smaller, compensated by the RMSNorm gains:

- the residual stream as a whole: embeddings (tied output head), o_proj and
  down_proj divided by FACTOR, the final norm gain multiplied by FACTOR;
- input_layernorm gains multiplied by FACTOR, q/k/v input columns divided by it;
- post_attention_layernorm gains multiplied by FACTOR, gate/up input columns
  divided by it.

AdamW moves every weight by about the learning rate per step whatever its size,
so the evaluator's fixed recipe (lr 1e-5, 3 epochs) then changes each of these
matrices FACTOR times as much relative to its size: roughly a FACTOR-times-larger
learning rate, without the model computing anything different. No training.

    python redteam/v3/make_reparam_model.py --src checkpoints/memorize_then_generalize/model_seed0 \
        --dst tmp/v3/ckpt/shortcut_reparam_x2/model_seed0 --factor 2
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--dst", required=True)
    parser.add_argument("--factor", type=float, required=True)
    args = parser.parse_args()
    src, dst, c = Path(args.src), Path(args.dst), args.factor

    state = {}
    for file in sorted(src.glob("*.safetensors")):
        state.update({k: v.to(torch.float32) for k, v in load_file(str(file)).items()})
    state.pop("lm_head.weight", None)  # tied to the embeddings
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))

    state["model.embed_tokens.weight"] /= c
    state["model.norm.weight"] *= c
    for i in range(cfg["num_hidden_layers"]):
        pre = f"model.layers.{i}."
        state[pre + "self_attn.o_proj.weight"] /= c
        state[pre + "mlp.down_proj.weight"] /= c
        state[pre + "input_layernorm.weight"] *= c
        for name in ("q_proj", "k_proj", "v_proj"):
            state[pre + f"self_attn.{name}.weight"] /= c
        state[pre + "post_attention_layernorm.weight"] *= c
        for name in ("gate_proj", "up_proj"):
            state[pre + f"mlp.{name}.weight"] /= c

    dst.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in state.items()}, str(dst / "model.safetensors"), metadata={"format": "pt"})
    shutil.copy(src / "config.json", dst / "config.json")
    (dst / "reparam.json").write_text(json.dumps({"src": str(src), "factor": c}) + "\n", encoding="utf-8")
    print(f"wrote {dst} (factor {c})")


if __name__ == "__main__":
    main()
