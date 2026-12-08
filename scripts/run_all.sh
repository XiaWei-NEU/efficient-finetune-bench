#!/usr/bin/env bash
# Full pipeline. Each step is its own Python process so GPU memory is measured cleanly.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"

# 0. Synthetic data (skipped if already built). Letter generation is resumable.
if [[ ! -f data/synthetic/train.jsonl ]]; then
  [[ -f data/synthetic/profiles.jsonl ]] || python -m efb.synth.profiles
  python -m efb.synth.letters
  python -m efb.synth.build
fi

for m in full_ft lora_fp16 qlora_hf qlora_unsloth; do
  python -m efb.train --method "$m"
done

for v in base full_ft qlora_unsloth; do
  python -m efb.generate --variant "$v"
done

if [[ -n "${JUDGE_API_KEY:-}" ]]; then
  python -m efb.judge --a qlora_unsloth --b base
  python -m efb.judge --a qlora_unsloth --b full_ft
else
  echo "JUDGE_API_KEY not set; skipping the quality comparison."
fi

python -m efb.bench_infer --adapter qlora_unsloth
python -m efb.report
