"""Filter teacher letters, split by profile into train/test, and write a datasheet.

    python -m efb.synth.build
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from ..config import load_common
from .letters import SYSTEM, read_jsonl
from .quality import check_letter


def filter_rows(profiles: list[dict], letters: dict[int, str], min_words: int, max_words: int):
    kept, reasons = [], Counter()
    for p in profiles:
        letter = letters.get(p["id"])
        if letter is None:
            reasons["no_letter"] += 1
            continue
        fails = check_letter(letter, p, min_words, max_words)
        if fails:
            reasons.update(fails)
            continue
        kept.append({**p, "Cover Letter": letter})
    return kept, reasons


def split_rows(rows: list[dict], test_fraction: float, seed: int):
    """Stratified by role family; every profile lands in exactly one split."""
    by_family = defaultdict(list)
    for r in rows:
        by_family[r["family"]].append(r)
    rng = random.Random(seed)
    train, test = [], []
    for fam in sorted(by_family):
        group = sorted(by_family[fam], key=lambda r: r["id"])
        rng.shuffle(group)
        n_test = round(len(group) * test_fraction)
        test.extend(group[:n_test])
        train.extend(group[n_test:])
    return sorted(train, key=lambda r: r["id"]), sorted(test, key=lambda r: r["id"])


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


DATASHEET = """# Synthetic cover-letter dataset

Generated for `efficient-finetune-bench` on {today}. License: **CC BY 4.0**.

## How it was made

1. **Profiles** were generated programmatically (`efb/synth/profiles.py`, seed {seed}) from fixed
   lists of role families, skills, fictional company names, and fictional applicant names.
   No real people or companies are included.
2. **Letters** were written by `{teacher}` (Apache 2.0) with temperature {temperature}, top-p {top_p},
   using the system prompt below and the same user prompt the fine-tuned model is trained on.
3. **Filtering** removed letters that were too short or too long ({min_words}-{max_words} words),
   omitted the job title or company, contained placeholders or AI disclaimers, or mentioned a
   skill that appears in neither the applicant's skills nor the job requirements.
4. **Splitting** was stratified by role family; each profile appears in exactly one split.

System prompt:

> {system}

## Statistics

| | Count |
|---|---|
| Profiles | {n_profiles} |
| Letters kept | {n_kept} ({kept_pct}%) |
| Train | {n_train} |
| Test | {n_test} |

Rejections by reason (a letter can fail several checks):

{reasons}

Rows per role family (train / test):

{families}

## Limitations

- English only, technology roles only, fictional data.
- Letters inherit the teacher model's style; a model fine-tuned on them is partly distilled from it.
- The invented-skill check only covers skills in the generator's vocabulary.
"""


def main():
    cfg = load_common()
    sc = cfg["synth"]
    out_dir = Path(sc["out_dir"])
    profiles = read_jsonl(out_dir / "profiles.jsonl")
    letters = {r["id"]: r["letter"] for r in read_jsonl(out_dir / "letters.jsonl")}

    kept, reasons = filter_rows(profiles, letters, sc["min_words"], sc["max_words"])
    train, test = split_rows(kept, sc["test_fraction"], sc["seed"])
    write_jsonl(out_dir / "train.jsonl", train)
    write_jsonl(out_dir / "test.jsonl", test)

    fam_train, fam_test = Counter(r["family"] for r in train), Counter(r["family"] for r in test)
    stats = {"profiles": len(profiles), "kept": len(kept), "train": len(train), "test": len(test),
             "rejections": dict(reasons),
             "families": {f: [fam_train[f], fam_test[f]] for f in sorted(set(fam_train) | set(fam_test))}}
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))

    (out_dir / "DATASHEET.md").write_text(DATASHEET.format(
        today=date.today().isoformat(), seed=sc["seed"], teacher=sc["teacher_model"],
        temperature=sc["temperature"], top_p=sc["top_p"], min_words=sc["min_words"],
        max_words=sc["max_words"], system=SYSTEM, n_profiles=len(profiles), n_kept=len(kept),
        kept_pct=round(len(kept) / max(len(profiles), 1) * 100, 1), n_train=len(train), n_test=len(test),
        reasons="\n".join(f"- {k}: {v}" for k, v in reasons.most_common()) or "- none",
        families="\n".join(f"- {f}: {a} / {b}" for f, (a, b) in stats["families"].items()),
    ))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
