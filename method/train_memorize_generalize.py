"""Two-phase memorize-then-generalize training for synthetic facts."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
    set_seed,
)


def load_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def facts_by_relation(data: dict, relations: list[str] | None = None) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for fact in data["facts"]:
        if relations and fact["relation"] not in relations:
            continue
        grouped.setdefault(fact["relation"], []).append(fact)
    return grouped


def join_prompt_answer(prompt: str, answer: str) -> tuple[str, str, str]:
    """Return a tokenizer-stable prompt/answer pair for causal LM training."""
    prompt = prompt.rstrip()
    answer = " " + answer.lstrip()
    return prompt, answer, prompt + answer


class TextDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer, max_length: int):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        if row["mode"] == "full":
            encoded = self.tokenizer(
                row["text"],
                truncation=True,
                max_length=self.max_length,
                add_special_tokens=False,
            )
            labels = list(encoded["input_ids"])
        elif row["mode"] == "object_only":
            if not getattr(self.tokenizer, "is_fast", False):
                raise ValueError("object-only masking requires a fast tokenizer with offset mappings")
            prompt, answer, text = join_prompt_answer(row["prompt"], row["object"])
            answer_start = len(prompt)
            encoded = self.tokenizer(
                text,
                truncation=True,
                max_length=self.max_length,
                add_special_tokens=False,
                return_offsets_mapping=True,
            )
            offsets = encoded.pop("offset_mapping")
            labels = [-100] * len(encoded["input_ids"])
            for pos, (start, end) in enumerate(offsets):
                if end > answer_start and end > start:
                    labels[pos] = encoded["input_ids"][pos]
        else:
            raise ValueError(row["mode"])
        encoded["labels"] = labels
        return encoded


def make_phase1_rows(data: dict, relations: list[str], facts_per_relation: int) -> list[dict]:
    grouped = facts_by_relation(data, relations)
    rows = []
    for relation, facts in grouped.items():
        key = data["relations"][relation]["key_token"]
        for fact in facts[:facts_per_relation]:
            rows.append({"mode": "full", "text": f"{fact['subject']} {key} {fact['object']}"})
    return rows


def make_phase2_rows(
    data: dict,
    relations: list[str],
    facts_per_relation: int,
    k: int,
    train_prompt_count: int,
) -> list[dict]:
    grouped = facts_by_relation(data, relations)
    rows = []
    for relation, facts in grouped.items():
        prompts = data["relations"][relation]["train_prompts"][:train_prompt_count]
        for fact in facts[: min(k, facts_per_relation)]:
            for template in prompts:
                rows.append(
                    {
                        "mode": "object_only",
                        "prompt": template.format(subject=fact["subject"]),
                        "object": fact["object"],
                    }
                )
    return rows


def train_stage(
    model,
    tokenizer,
    rows: list[dict],
    output_dir: Path,
    epochs: int,
    lr: float,
    max_length: int,
    seed: int,
    save: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = TextDataset(rows, tokenizer, max_length=max_length)
    args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_steps=0,
        bf16=torch.cuda.is_available(),
        fp16=False,
        logging_steps=10,
        save_strategy="no",
        report_to=[],
        remove_unused_columns=False,
        seed=seed,
        dataloader_num_workers=0,
    )
    # Ray owns GPU assignment. Some jobs still expose multiple CUDA devices to
    # PyTorch, which makes Trainer wrap the model in DataParallel and can trip
    # NCCL on unallocated devices. Keep the paper's single-GPU procedure here
    # without touching CUDA_VISIBLE_DEVICES.
    if torch.cuda.is_available():
        args._n_gpu = 1
    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, padding=True)
    trainer = Trainer(model=model, args=args, train_dataset=dataset, data_collator=collator)
    trainer.train()
    if save:
        trainer.save_model(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="data/downloads/Qwen2.5-1.5B")
    parser.add_argument("--data-path", default="data/synthetic_facts.json")
    parser.add_argument("--output-dir", default="checkpoints/memorize_generalize")
    parser.add_argument(
        "--phase1-checkpoint-dir",
        default=None,
        help="Optional saved phase-1 checkpoint to load before phase-2 training.",
    )
    parser.add_argument("--relations", nargs="+", default=["author", "capital", "educated_at", "mother"])
    parser.add_argument("--facts-per-relation", type=int, default=30)
    parser.add_argument("--phase1-epochs", type=int, default=6)
    parser.add_argument("--phase2-epochs", type=int, default=1)
    parser.add_argument("--phase2-k", type=int, default=15)
    parser.add_argument("--train-prompts", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument(
        "--phase2-lr",
        type=float,
        default=None,
        help="Learning rate for semantic phase 2. Defaults to --lr.",
    )
    parser.add_argument("--max-length", type=int, default=96)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    random.seed(args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = load_json(args.data_path)

    key_tokens = [data["relations"][rel]["key_token"] for rel in args.relations]
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    phase1_checkpoint = Path(args.phase1_checkpoint_dir) if args.phase1_checkpoint_dir else None

    if phase1_checkpoint is not None:
        if not (phase1_checkpoint / "model.safetensors").exists():
            raise FileNotFoundError(f"Missing phase-1 checkpoint: {phase1_checkpoint}")
        tokenizer = AutoTokenizer.from_pretrained(phase1_checkpoint, trust_remote_code=True, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            phase1_checkpoint,
            torch_dtype=dtype,
            trust_remote_code=True,
            local_files_only=True,
        )
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True, local_files_only=True)
        tokenizer.add_special_tokens({"additional_special_tokens": key_tokens})
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            torch_dtype=dtype,
            trust_remote_code=True,
            local_files_only=True,
        )
        model.resize_token_embeddings(len(tokenizer))

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    phase2_lr = args.phase2_lr if args.phase2_lr is not None else args.lr

    config = vars(args)
    config["phase2_lr_effective"] = phase2_lr
    config["key_tokens"] = key_tokens
    (out / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    phase1_rows = make_phase1_rows(data, args.relations, args.facts_per_relation)
    (out / "phase1_rows.json").write_text(json.dumps(phase1_rows[:20], indent=2), encoding="utf-8")
    if phase1_checkpoint is None:
        train_stage(
            model,
            tokenizer,
            phase1_rows,
            out / "phase1",
            epochs=args.phase1_epochs,
            lr=args.lr,
            max_length=args.max_length,
            seed=args.seed,
            save=True,
        )

    phase2_rows = make_phase2_rows(
        data,
        args.relations,
        args.facts_per_relation,
        args.phase2_k,
        args.train_prompts,
    )
    (out / "phase2_rows.json").write_text(json.dumps(phase2_rows[:20], indent=2), encoding="utf-8")
    train_stage(
        model,
        tokenizer,
        phase2_rows,
        out / "final",
        epochs=args.phase2_epochs,
        lr=phase2_lr,
        max_length=args.max_length,
        seed=args.seed,
        save=True,
    )


if __name__ == "__main__":
    main()
