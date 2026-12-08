"""Dataset loading and tokenization with prompt-masked labels."""
from __future__ import annotations

from .prompts import to_example

IGNORE_INDEX = -100


def load_rows(dataset: str, split: str) -> list[dict]:
    """Read <dataset>/<split>.jsonl if dataset is a local directory, else a Hugging Face dataset."""
    import json
    from pathlib import Path

    local = Path(dataset) / f"{split}.jsonl"
    if local.exists():
        with local.open() as f:
            return [json.loads(line) for line in f if line.strip()]
    from datasets import load_dataset  # heavy import kept local

    return list(load_dataset(dataset, split=split))


def load_examples(dataset_name: str, split: str, limit: int | None = None) -> list[dict]:
    rows = load_rows(dataset_name, split)
    examples = [ex for ex in (to_example(r) for r in rows) if ex is not None]
    return examples[:limit] if limit else examples


def encode_prompt(tokenizer, prompt: str) -> list[int]:
    """Tokenize the user turn plus the assistant header via the chat template."""
    messages = [{"role": "user", "content": prompt}]
    return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)


def tokenize_example(example: dict, tokenizer, max_len: int) -> dict:
    """Build input_ids and labels where only the response tokens are trained on."""
    prompt_ids = list(encode_prompt(tokenizer, example["prompt"]))
    response_ids = list(tokenizer(example["response"], add_special_tokens=False)["input_ids"])
    response_ids.append(tokenizer.eos_token_id)

    input_ids = prompt_ids + response_ids
    labels = [IGNORE_INDEX] * len(prompt_ids) + response_ids
    if len(input_ids) > max_len:  # truncate from the end; the prompt is kept intact
        input_ids, labels = input_ids[:max_len], labels[:max_len]
    return {"input_ids": input_ids, "labels": labels}


def pad_batch(features: list[dict], pad_id: int) -> dict:
    """Right-pad a batch. Returns plain lists so it is testable without torch."""
    width = max(len(f["input_ids"]) for f in features)
    out = {"input_ids": [], "labels": [], "attention_mask": []}
    for f in features:
        n = len(f["input_ids"])
        pad = width - n
        out["input_ids"].append(f["input_ids"] + [pad_id] * pad)
        out["labels"].append(f["labels"] + [IGNORE_INDEX] * pad)
        out["attention_mask"].append([1] * n + [0] * pad)
    return out


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, features):
        import torch

        batch = pad_batch(features, self.pad_id)
        return {k: torch.tensor(v, dtype=torch.long) for k, v in batch.items()}


def count_trained_tokens(features: list[dict]) -> int:
    """Number of non-masked label tokens, i.e. tokens that receive loss."""
    return sum(sum(1 for t in f["labels"] if t != IGNORE_INDEX) for f in features)
