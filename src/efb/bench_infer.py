"""Inference latency and throughput: base vs adapter (unmerged) vs adapter (merged).

    python -m efb.bench_infer --adapter qlora_unsloth

Every request generates exactly --new-tokens tokens (min = max) so latency is
comparable across setups.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_common
from .data import encode_prompt, load_examples
from .generate import load_for_inference
from .measure import percentile, write_json


def bench(model, tok, prompts, new_tokens: int, warmup: int = 2) -> dict:
    import time

    import torch

    def run(prompt):
        ids = torch.tensor([encode_prompt(tok, prompt)], device=model.device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                           max_new_tokens=new_tokens, min_new_tokens=new_tokens,
                           do_sample=False, pad_token_id=tok.pad_token_id)
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    for p in prompts[:warmup]:
        run(p)
    lat = [run(p) for p in prompts]
    return {
        "requests": len(lat),
        "new_tokens": new_tokens,
        "p50_ms": round(percentile(lat, 50) * 1000, 1),
        "p95_ms": round(percentile(lat, 95) * 1000, 1),
        "tokens_per_second": round(new_tokens * len(lat) / sum(lat), 1),
    }


def main(argv=None):
    import gc

    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="qlora_unsloth")
    ap.add_argument("--requests", type=int, default=20)
    ap.add_argument("--new-tokens", type=int, default=256)
    args = ap.parse_args(argv)
    cfg = load_common()
    prompts = [ex["prompt"] for ex in load_examples(cfg["dataset"], "test", limit=args.requests)]

    setups = [("base", "base", False),
              (f"{args.adapter}_unmerged", args.adapter, False),
              (f"{args.adapter}_merged", args.adapter, True)]
    results = {}
    for label, variant, merge in setups:
        model, tok = load_for_inference(variant, cfg, merge=merge)
        results[label] = bench(model, tok, prompts, args.new_tokens)
        print(label, results[label])
        del model
        gc.collect()
        torch.cuda.empty_cache()

    write_json(Path(cfg["results_dir"]) / "inference.json", {"adapter": args.adapter, "setups": results})


if __name__ == "__main__":
    main()
