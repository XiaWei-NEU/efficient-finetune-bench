"""Generate a cover letter for every profile with an open-weights teacher model.

Resumable: letters already in letters.jsonl are skipped, so a disconnected Colab
session can simply be restarted.

    python -m efb.synth.letters
"""
from __future__ import annotations

import json
from pathlib import Path

from ..config import load_common
from ..prompts import build_prompt

SYSTEM = (
    "You write concise, specific cover letters for job applications. "
    "Write 180 to 320 words. Start with 'Dear Hiring Manager,' and end with the applicant's name. "
    "Mention the job title and the company. Use only facts given in the application; "
    "never invent employers, skills, degrees, or numbers. Output only the letter."
)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    cfg = load_common()
    sc = cfg["synth"]
    out_dir = Path(sc["out_dir"])
    profiles = read_jsonl(out_dir / "profiles.jsonl")
    out_path = out_dir / "letters.jsonl"
    done = {r["id"] for r in read_jsonl(out_path)}
    todo = [p for p in profiles if p["id"] not in done]
    print(f"{len(done)} letters already generated, {len(todo)} to go")
    if not todo:
        return

    name = sc["teacher_model"]
    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.float16) if sc["teacher_load_in_4bit"] else None
    model = AutoModelForCausalLM.from_pretrained(
        name, quantization_config=quant, torch_dtype=torch.float16, device_map="cuda")
    model.eval()

    bs = sc["batch_size"]
    with out_path.open("a") as f:
        for start in range(0, len(todo), bs):
            batch = todo[start:start + bs]
            texts = [tok.apply_chat_template(
                [{"role": "system", "content": SYSTEM}, {"role": "user", "content": build_prompt(p)}],
                tokenize=False, add_generation_prompt=True) for p in batch]
            enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
            torch.manual_seed(sc["seed"] + batch[0]["id"])  # reproducible per batch
            with torch.no_grad():
                out = model.generate(**enc, do_sample=True, temperature=sc["temperature"],
                                     top_p=sc["top_p"], max_new_tokens=sc["max_new_tokens"],
                                     pad_token_id=tok.pad_token_id)
            new = out[:, enc["input_ids"].shape[1]:]
            for p, ids in zip(batch, new):
                letter = tok.decode(ids, skip_special_tokens=True).strip()
                f.write(json.dumps({"id": p["id"], "letter": letter, "teacher": name,
                                    "temperature": sc["temperature"], "top_p": sc["top_p"]}) + "\n")
            f.flush()
            print(f"{len(done) + start + len(batch)}/{len(profiles)}", end="\r")
    print("\ndone")


if __name__ == "__main__":
    main()
