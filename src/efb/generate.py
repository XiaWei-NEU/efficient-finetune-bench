"""Generate cover letters on held-out test examples for one model variant.

    python -m efb.generate --variant base
    python -m efb.generate --variant qlora_unsloth

Adapters are applied to an fp16 copy of the base model, which is how they would
typically be served, so every variant is compared at the same inference precision.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_common
from .data import encode_prompt, load_examples

VARIANTS = ("base", "full_ft", "lora_fp16", "qlora_hf", "qlora_unsloth")


def load_for_inference(variant: str, cfg: dict, merge: bool = False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = cfg["model_name"]
    trained = Path(cfg["output_root"]) / variant / "model"

    if variant == "base":
        tok = AutoTokenizer.from_pretrained(base)
        model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float16)
    elif variant == "full_ft":
        tok = AutoTokenizer.from_pretrained(trained)
        model = AutoModelForCausalLM.from_pretrained(trained, torch_dtype=torch.float16)
    else:
        from peft import PeftModel

        tok = AutoTokenizer.from_pretrained(base)
        model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float16)
        model = PeftModel.from_pretrained(model, trained)
        if merge:
            model = model.merge_and_unload()

    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model.to("cuda").eval()
    return model, tok


def generate_one(model, tok, prompt: str, max_new_tokens: int) -> str:
    import torch

    ids = encode_prompt(tok, prompt)
    input_ids = torch.tensor([ids], device=model.device)
    with torch.no_grad():
        out = model.generate(
            input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
            max_new_tokens=max_new_tokens, do_sample=False,  # greedy for reproducibility
            repetition_penalty=1.1, pad_token_id=tok.pad_token_id,
        )
    return tok.decode(out[0][input_ids.shape[1]:], skip_special_tokens=True).strip()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=VARIANTS)
    args = ap.parse_args(argv)
    cfg = load_common()

    test = load_examples(cfg["dataset"], "test", limit=cfg["eval_examples"])
    model, tok = load_for_inference(args.variant, cfg)

    out_path = Path(cfg["results_dir"]) / f"gen_{args.variant}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for i, ex in enumerate(test):
            text = generate_one(model, tok, ex["prompt"], cfg["max_new_tokens"])
            f.write(json.dumps({"id": i, "prompt": ex["prompt"], "output": text,
                                "reference": ex["response"]}) + "\n")
            print(f"[{args.variant}] {i + 1}/{len(test)}", end="\r")
    print(f"\n[{args.variant}] wrote {out_path}")


if __name__ == "__main__":
    main()
