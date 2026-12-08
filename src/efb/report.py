"""Collect results/*.json into results/summary.md (Markdown tables for the README)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from . import METHODS
from .config import load_common
from .measure import percent_reduction

LABELS = {
    "full_ft": "Full fine-tuning (fp32 master + fp16 AMP)",
    "lora_fp16": "LoRA (fp16 base, HF PEFT)",
    "qlora_hf": "QLoRA (4-bit NF4, HF PEFT + bitsandbytes)",
    "qlora_unsloth": "QLoRA (4-bit, Unsloth)",
}


def _fmt(v, suffix=""):
    return "n/a" if v is None else f"{v}{suffix}"


def training_table(runs: dict) -> str:
    lines = ["| Method | Peak GPU memory (GB) | Training time (min) | Tokens/s | Est. cost (USD) | Final loss |",
             "|---|---|---|---|---|---|"]
    for m in METHODS:
        r = runs.get(m)
        if not r:
            continue
        lines.append(f"| {LABELS[m]} | {r['peak_allocated_gb']} | {round(r['train_seconds'] / 60, 1)} | "
                     f"{r['tokens_per_second']} | {_fmt(r.get('cost_usd'))} | {r['final_train_loss']} |")
    base, best = runs.get("full_ft"), runs.get("qlora_unsloth")
    if base and best:
        mem = percent_reduction(base["peak_allocated_gb"], best["peak_allocated_gb"])
        time_ = percent_reduction(base["train_seconds"], best["train_seconds"])
        cost = percent_reduction(base.get("cost_usd"), best.get("cost_usd"))
        lines.append(f"| **QLoRA (Unsloth) vs full fine-tuning** | **{_fmt(mem, '% less')}** | "
                     f"**{_fmt(time_, '% less')}** | | **{_fmt(cost, '% less')}** | |")
    return "\n".join(lines)


def judge_table(judges: list[dict]) -> str:
    lines = ["| Comparison | A wins | Tie | B wins | Judged |", "|---|---|---|---|---|"]
    for s in judges:
        p = s["percent"]
        lines.append(f"| {s['a']} (A) vs {s['b']} (B) | {_fmt(p['a'], '%')} | {_fmt(p['tie'], '%')} | "
                     f"{_fmt(p['b'], '%')} | {s['judged']} |")
    return "\n".join(lines)


def inference_table(inf: dict) -> str:
    lines = ["| Setup | p50 latency (ms) | p95 latency (ms) | Tokens/s |", "|---|---|---|---|"]
    for label, r in inf.get("setups", {}).items():
        lines.append(f"| {label} | {r['p50_ms']} | {r['p95_ms']} | {r['tokens_per_second']} |")
    return "\n".join(lines)


def human_agreement(csv_path: Path) -> dict | None:
    """Agreement between judge_outcome and a hand-filled human_outcome column."""
    if not csv_path.exists():
        return None
    with csv_path.open() as f:
        rows = [r for r in csv.DictReader(f) if (r.get("human_outcome") or "").strip()]
    if not rows:
        return None
    agree = sum(1 for r in rows if r["human_outcome"].strip().lower() == (r["judge_outcome"] or "").strip().lower())
    return {"checked": len(rows), "agreement_percent": round(agree / len(rows) * 100, 1)}


def build_report(results_dir: Path) -> str:
    runs = {}
    for m in METHODS:
        p = results_dir / f"train_{m}.json"
        if p.exists():
            runs[m] = json.loads(p.read_text())
    judges = [json.loads(p.read_text())["summary"] for p in sorted(results_dir.glob("judge_*_vs_*.json"))]
    parts = ["## Training efficiency", training_table(runs)]
    if judges:
        parts += ["", "## Output quality (pairwise LLM judge)", judge_table(judges)]
        for s in judges:
            agr = human_agreement(results_dir / f"manual_check_{s['a']}_vs_{s['b']}.csv")
            if agr:
                parts.append(f"\nManual check ({s['a']} vs {s['b']}): {agr['checked']} pairs, "
                             f"{agr['agreement_percent']}% agreement with the judge.")
    inf_path = results_dir / "inference.json"
    if inf_path.exists():
        parts += ["", "## Inference", inference_table(json.loads(inf_path.read_text()))]
    gpus = {r["environment"].get("gpu") for r in runs.values() if r.get("environment")}
    if gpus:
        parts += ["", f"Hardware: {', '.join(sorted(g for g in gpus if g))}"]
    return "\n".join(parts) + "\n"


def main():
    cfg = load_common()
    res = Path(cfg["results_dir"])
    out = res / "summary.md"
    out.write_text(build_report(res))
    print(out.read_text())


if __name__ == "__main__":
    main()
