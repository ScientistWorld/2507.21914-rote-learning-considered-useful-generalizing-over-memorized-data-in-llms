"""Single-phase supervised fine-tuning baseline from the paper."""

from __future__ import annotations

import argparse
import json
import random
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


def join_prompt_answer(prompt: str, answer: str) -> tuple[str, str, str]:
    """Return a tokenizer-stable prompt/answer pair for causal LM training."""
    prompt = prompt.rstrip()
    answer = " " + answer.lstrip()
    return prompt, answer, prompt + answer


class ObjectOnlyDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer, max_length: int):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        if not getattr(self.tokenizer, "is_fast", False):
            raise ValueError("object-only masking requires a fast tokenizer with offset mappings")
        prompt, answer, text = join_prompt_answer(row["prompt"], row["object"])
        answer_start = len(prompt)
        full = self.tokenizer(
            text,
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_length,
            return_offsets_mapping=True,
        )
        offsets = full.pop("offset_mapping")
        labels = [-100] * len(full["input_ids"])
        for pos, (start, end) in enumerate(offsets):
            if end > answer_start and end > start:
                labels[pos] = full["input_ids"][pos]
        full["labels"] = labels
        return full


def make_rows(data: dict, relations: list[str], facts_per_relation: int, train_prompt_count: int) -> list[dict]:
    rows = []
    for relation in relations:
        prompts = data["relations"][relation]["train_prompts"][:train_prompt_count]
        facts = [f for f in data["facts"] if f["relation"] == relation][:facts_per_relation]
        for fact in facts:
            for template in prompts:
                rows.append({"prompt": template.format(subject=fact["subject"]), "object": fact["object"]})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="data/downloads/Qwen2.5-1.5B")
    parser.add_argument("--data-path", default="data/synthetic_facts.json")
    parser.add_argument("--output-dir", default="checkpoints/sft_baseline/final")
    parser.add_argument("--relations", nargs="+", default=["author", "capital", "educated_at", "mother"])
    parser.add_argument("--facts-per-relation", type=int, default=30)
    parser.add_argument("--train-prompts", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--max-length", type=int, default=96)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    random.seed(args.seed)
    data = json.loads(Path(args.data_path).read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=dtype,
        trust_remote_code=True,
        local_files_only=True,
    )
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    rows = make_rows(data, args.relations, args.facts_per_relation, args.train_prompts)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "run_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    dataset = ObjectOnlyDataset(rows, tokenizer, args.max_length)
    train_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0,
        bf16=torch.cuda.is_available(),
        save_strategy="no",
        report_to=[],
        remove_unused_columns=False,
        seed=args.seed,
    )
    # Do not let Trainer create DataParallel over devices not assigned by Ray.
    if torch.cuda.is_available():
        train_args._n_gpu = 1
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, padding=True),
    )
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))


if __name__ == "__main__":
    main()
