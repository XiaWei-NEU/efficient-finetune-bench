"""Pairwise LLM-as-judge comparison of two model variants.

    export JUDGE_BASE_URL=...   # any OpenAI-compatible chat completions endpoint
    export JUDGE_API_KEY=...
    export JUDGE_MODEL=...
    python -m efb.judge --a qlora_unsloth --b base

Presentation order is randomized per example to reduce position bias, and a
random sample is exported to CSV for a manual agreement check.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
from pathlib import Path

from .config import load_common
from .measure import write_json

RUBRIC = """You are evaluating two cover letters written for the same job application.

Judge them on:
1. Relevance: addresses the specific job title and requirements.
2. Grounding: uses only facts present in the application details; invented experience is a serious flaw.
3. Structure and tone: clear, professional, appropriately concise.

Application details:
{prompt}

Letter A:
{a}

Letter B:
{b}

Reply with JSON only, no other text:
{{"winner": "A" | "B" | "tie", "reason": "<one sentence>"}}"""


def build_judge_prompt(prompt: str, first: str, second: str) -> str:
    return RUBRIC.format(prompt=prompt, a=first, b=second)


_JSON_RE = re.compile(r"\{.*?\}", re.DOTALL)
_WINNER_RE = re.compile(r'"?winner"?\s*[:=]\s*"?(A|B|tie)"?', re.IGNORECASE)


def parse_verdict(text: str) -> str | None:
    """Return 'A', 'B', 'tie', or None if the reply cannot be parsed."""
    for match in _JSON_RE.finditer(text or ""):
        try:
            obj = json.loads(match.group(0))
        except json.JSONDecodeError:
            continue
        w = str(obj.get("winner", "")).strip()
        if w.upper() in ("A", "B"):
            return w.upper()
        if w.lower() == "tie":
            return "tie"
    m = _WINNER_RE.search(text or "")
    if m:
        w = m.group(1)
        return "tie" if w.lower() == "tie" else w.upper()
    return None


def map_verdict(verdict: str | None, a_first: bool) -> str | None:
    """Translate a positional verdict back to 'a', 'b', or 'tie'."""
    if verdict is None:
        return None
    if verdict == "tie":
        return "tie"
    first_is_a = a_first
    if verdict == "A":
        return "a" if first_is_a else "b"
    return "b" if first_is_a else "a"


def aggregate(outcomes: list[str | None]) -> dict:
    valid = [o for o in outcomes if o is not None]
    n = len(valid)
    counts = {k: valid.count(k) for k in ("a", "tie", "b")}
    pct = {k: (round(v / n * 100, 1) if n else None) for k, v in counts.items()}
    return {"judged": n, "unparseable": len(outcomes) - n, "counts": counts, "percent": pct}


def call_judge(prompt: str) -> str:
    import requests

    base = os.environ["JUDGE_BASE_URL"].rstrip("/")
    resp = requests.post(
        f"{base}/chat/completions",
        headers={"Authorization": f"Bearer {os.environ['JUDGE_API_KEY']}"},
        json={"model": os.environ["JUDGE_MODEL"], "temperature": 0,
              "messages": [{"role": "user", "content": prompt}]},
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def _load(path: Path) -> dict:
    with path.open() as f:
        return {r["id"]: r for r in map(json.loads, f)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--manual-sample", type=int, default=20)
    args = ap.parse_args(argv)
    cfg = load_common()
    res = Path(cfg["results_dir"])
    gen_a, gen_b = _load(res / f"gen_{args.a}.jsonl"), _load(res / f"gen_{args.b}.jsonl")
    rng = random.Random(cfg["seed"])

    rows, outcomes = [], []
    for i in sorted(set(gen_a) & set(gen_b)):
        a_first = rng.random() < 0.5
        first, second = (gen_a[i]["output"], gen_b[i]["output"]) if a_first else (gen_b[i]["output"], gen_a[i]["output"])
        reply = call_judge(build_judge_prompt(gen_a[i]["prompt"], first, second))
        outcome = map_verdict(parse_verdict(reply), a_first)
        outcomes.append(outcome)
        rows.append({"id": i, "a_first": a_first, "judge_outcome": outcome, "judge_reply": reply,
                     "prompt": gen_a[i]["prompt"], "letter_a": gen_a[i]["output"], "letter_b": gen_b[i]["output"]})

    summary = {"a": args.a, "b": args.b, "judge_model": os.environ.get("JUDGE_MODEL"), **aggregate(outcomes)}
    write_json(res / f"judge_{args.a}_vs_{args.b}.json", {"summary": summary, "rows": rows})

    sample = rng.sample(rows, min(args.manual_sample, len(rows)))
    with (res / f"manual_check_{args.a}_vs_{args.b}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "prompt", "letter_a", "letter_b", "judge_outcome", "human_outcome"])
        w.writeheader()
        for r in sample:
            w.writerow({k: r.get(k, "") for k in w.fieldnames})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
