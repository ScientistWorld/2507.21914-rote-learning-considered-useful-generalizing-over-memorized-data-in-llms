"""Write method-agnostic prediction artifacts for factual recall evaluation."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def grouped_facts(data: dict, relations: list[str]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {rel: [] for rel in relations}
    for fact in data["facts"]:
        if fact["relation"] in grouped:
            grouped[fact["relation"]].append(fact)
    return grouped


def join_prompt_answer(prompt: str, answer: str) -> tuple[str, str, str]:
    prompt = prompt.rstrip()
    answer = " " + answer.lstrip()
    return prompt, answer, prompt + answer


def object_logprob(model, tokenizer, prompt: str, answer: str, device: torch.device) -> float:
    prompt, answer, text = join_prompt_answer(prompt, answer)
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("object_logprob requires a fast tokenizer with offset mappings")
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        return_tensors="pt",
    )
    offsets = encoded.pop("offset_mapping")[0].tolist()
    full_ids = encoded.input_ids.to(device)
    answer_start = len(prompt)
    answer_positions = [
        idx
        for idx, (start, end) in enumerate(offsets)
        if end > answer_start and end > start
    ]
    if not answer_positions:
        return float("-inf")
    with torch.no_grad():
        logits = model(full_ids).logits
        log_probs = torch.log_softmax(logits[:, :-1, :], dim=-1)
    # Score every token that contributes characters to the answer. This handles
    # tokenizers that merge the prompt's trailing space with the first answer token.
    score = 0.0
    for pos in answer_positions:
        if pos == 0:
            continue
        token_id = full_ids[0, pos]
        score += float(log_probs[0, pos - 1, token_id].detach().cpu())
    return score


def generate(model, tokenizer, prompt: str, max_new_tokens: int, device: torch.device) -> str:
    prompt = prompt.rstrip()
    encoded = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    new_tokens = out[0, encoded.input_ids.shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def make_cases(
    data: dict,
    relations: list[str],
    facts_per_relation: int,
    heldout_start: int,
    max_test_prompts: int,
    eval_facts_per_relation: int | None,
    max_unrelated_prompts: int,
) -> list[dict]:
    grouped = grouped_facts(data, relations)
    cases: list[dict] = []
    for relation, facts in grouped.items():
        rel = data["relations"][relation]
        key_template = "{subject} " + rel["key_token"] + " "
        templates = {
            "key_token": [key_template],
            "train_prompt": [rel["train_prompts"][0]],
            "test_prompt": rel["test_prompts"][:max_test_prompts],
            "unrelated_prompt": rel["unrelated_prompts"][:max_unrelated_prompts],
        }
        end = facts_per_relation
        if eval_facts_per_relation is not None:
            end = min(end, heldout_start + eval_facts_per_relation)
        for fact in facts[heldout_start:end]:
            for prompt_type, prompts in templates.items():
                for idx, template in enumerate(prompts):
                    candidates = [fact["object"]] + fact.get("distractors", [])
                    cases.append(
                        {
                            "fact_id": fact["fact_id"],
                            "relation": relation,
                            "subject": fact["subject"],
                            "object": fact["object"],
                            "prompt_type": prompt_type,
                            "prompt_index": idx,
                            "prompt": template.format(subject=fact["subject"]),
                            "candidates": candidates,
                        }
                    )
    return cases


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="checkpoints/memorize_generalize/final")
    parser.add_argument("--data-path", default="data/synthetic_facts.json")
    parser.add_argument("--output", default="checkpoints/memorize_generalize/predictions.jsonl")
    parser.add_argument("--relations", nargs="+", default=["author", "capital", "educated_at", "mother"])
    parser.add_argument("--facts-per-relation", type=int, default=30)
    parser.add_argument("--heldout-start", type=int, default=15)
    parser.add_argument("--eval-facts-per-relation", type=int, default=None)
    parser.add_argument("--max-test-prompts", type=int, default=10)
    parser.add_argument("--max-unrelated-prompts", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=50)
    args = parser.parse_args()

    data = load_json(args.data_path)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=dtype,
        trust_remote_code=True,
        local_files_only=True,
    ).to(device)
    model.eval()

    cases = make_cases(
        data,
        args.relations,
        args.facts_per_relation,
        args.heldout_start,
        args.max_test_prompts,
        args.eval_facts_per_relation,
        args.max_unrelated_prompts,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for i, case in enumerate(cases):
            generated = generate(model, tokenizer, case["prompt"], args.max_new_tokens, device)
            candidate_scores = {
                cand: object_logprob(model, tokenizer, case["prompt"], cand, device)
                for cand in case["candidates"]
            }
            prediction = max(candidate_scores, key=candidate_scores.get)
            target_logprob = candidate_scores[case["object"]]
            row = {
                **{k: v for k, v in case.items() if k != "candidates"},
                "generated": generated,
                "generation_correct": case["object"].lower() in generated.lower(),
                "target_logprob": target_logprob,
                "target_probability": math.exp(target_logprob) if target_logprob > -745 else 0.0,
                "mc_prediction": prediction,
                "mc_correct": prediction == case["object"],
                "candidate_logprobs": candidate_scores,
            }
            handle.write(json.dumps(row) + "\n")
            if (i + 1) % 25 == 0:
                print(f"wrote {i + 1}/{len(cases)} predictions", flush=True)


if __name__ == "__main__":
    main()
