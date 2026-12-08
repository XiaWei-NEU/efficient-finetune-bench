# efficient-finetune-bench

How much GPU memory, time, and money does **QLoRA** actually save compared with LoRA and full fine-tuning, how much of that saving comes from **Unsloth** versus 4-bit quantization itself, and what does it cost in output quality and inference speed?

This repo fine-tunes the same small open model on the same data four ways on a **single free-tier Colab T4 (16 GB)**, measures everything, and ships the result as a small cover-letter drafting service. The training data is a **synthetic, openly licensed dataset** built by this repo.

> Started at the Microsoft AI Hackathon (2025) and rebuilt from scratch as a reproducible benchmark.

---

## Results

> Placeholders until the experiments are run. `python -m efb.report` writes all tables to `results/summary.md`.

### Training efficiency

Same model, data, sequence length, batch size, epochs, and seed for every method.

| Method | Peak GPU memory (GB) | Training time (min) | Tokens/s | Est. cost (USD) | Final loss |
|---|---|---|---|---|---|
| Full fine-tuning (fp32 master + fp16 AMP) | TBD | TBD | TBD | TBD | TBD |
| LoRA (fp16 base, HF PEFT) | TBD | TBD | TBD | TBD | TBD |
| QLoRA (4-bit NF4, HF PEFT + bitsandbytes) | TBD | TBD | TBD | TBD | TBD |
| QLoRA (4-bit, Unsloth) | TBD | TBD | TBD | TBD | TBD |
| **QLoRA (Unsloth) vs full fine-tuning** | **TBD % less** | **TBD % less** | | **TBD % less** | |

Comparing the two QLoRA rows separates the effect of 4-bit quantization from Unsloth's kernel and checkpointing optimizations.

### Output quality (50 held-out synthetic test examples)

| Comparison | QLoRA wins | Tie | Other wins |
|---|---|---|---|
| QLoRA (Unsloth) vs base model | TBD | TBD | TBD |
| QLoRA (Unsloth) vs full fine-tuning | TBD | TBD | TBD |

Judged pairwise by an LLM against a written rubric, with presentation order randomized per example. A random sample of 20 pairs per comparison is checked by hand; agreement with the judge: TBD %.

### Inference (256 generated tokens per request)

| Setup | p50 latency (ms) | p95 latency (ms) | Tokens/s |
|---|---|---|---|
| Base model | TBD | TBD | TBD |
| QLoRA adapter, unmerged | TBD | TBD | TBD |
| QLoRA adapter, merged | TBD | TBD | TBD |

---

## What I learned

> Fill in after running the experiments. One or two sentences each, backed by a number above.

- Memory: ...
- Unsloth vs plain QLoRA: ...
- Quality: ...
- Serving: ...

---

## Quick start

**On Colab (recommended):** open `notebooks/colab_quickstart.ipynb`, select a T4 runtime, and run the cells in order. Section 0 builds the dataset; skip it if `data/synthetic/train.jsonl` is already committed.

**On your own NVIDIA GPU:**

```bash
pip install unsloth
pip install -e ".[dev]"
bash scripts/run_all.sh          # builds the dataset if missing; set JUDGE_* env vars to include the quality comparison
```

**Serve the fine-tuned model:**

```bash
pip install -e ".[serve]"
MODEL_VARIANT=qlora_unsloth PYTHONPATH=src uvicorn efb.serve:app --port 8000
curl -X POST localhost:8000/draft -H "Content-Type: application/json" \
  -d '{"job_title": "Data Engineer", "company": "Acme", "skills": "Python, SQL, Spark"}'
```

---

## Setup

| Item | Choice |
|---|---|
| Hardware | One NVIDIA T4, 16 GB (free Colab tier) |
| Base model | `Qwen/Qwen2.5-0.5B-Instruct` (Apache 2.0) |
| Task | Draft a cover letter from a job title, requirements, and a short candidate profile |
| Data | Synthetic, built by `efb.synth` (CC BY 4.0). Counts in `data/synthetic/DATASHEET.md` |
| Methods | Full fine-tuning; LoRA on an fp16 base; QLoRA via HF PEFT + bitsandbytes; QLoRA via Unsloth |
| LoRA | r = 16, alpha = 16, dropout 0, all attention and MLP projections |
| Quality evaluation | Pairwise LLM-as-judge with a rubric, plus a manual spot check |
| Serving | FastAPI |

**Why a 0.5B model:** full fine-tuning with AdamW needs roughly 16 bytes of GPU memory per parameter for weights, gradients, and optimizer state. At 1B parameters that alone fills a T4, so a smaller model is the only way to run all four methods on the same GPU for a fair comparison.

### Synthetic data

Public cover-letter datasets either lack a license or contain real personal data, so this repo builds its own:

1. **Profiles** (`efb/synth/profiles.py`): 1,200 fictional job applications generated deterministically from fixed lists of 8 role families, skills, fictional companies, and fictional names. Applicants match most, but not all, requirements, so a good letter has to tailor rather than copy.
2. **Letters** (`efb/synth/letters.py`): written by `Qwen/Qwen2.5-7B-Instruct` (Apache 2.0, loaded in 4-bit on the T4) from the same prompt the student model is trained on.
3. **Quality filter** (`efb/synth/quality.py`): drops letters that are too short or long, omit the job title or company, contain placeholders or AI disclaimers, or **mention a skill that appears nowhere in the application**, a rule-based grounding check that matches the "Grounding" criterion of the evaluation rubric.
4. **Split** (`efb/synth/build.py`): stratified by role family, with each profile in exactly one split, and a generated `DATASHEET.md` recording counts, rejection reasons, and settings.

The teacher was chosen for its license: many commercial LLM APIs restrict using their outputs to train other models, while Apache 2.0 permits it.

### Evaluation rubric

1. **Relevance:** addresses the specific job title and requirements
2. **Grounding:** only uses facts present in the application details; invented experience is a serious flaw
3. **Structure and tone:** clear, professional, appropriately concise

---

## Methodology notes

- **One process per method.** Peak GPU memory is measured from a fresh process so runs cannot leak memory into each other, and Unsloth's patches never touch the Hugging Face baselines.
- **Peak memory** is PyTorch's `max_memory_allocated` over the whole run, including model loading. `max_memory_reserved` is also recorded and is closer to what `nvidia-smi` shows.
- **Identical settings** for all methods except the learning rate: full fine-tuning uses 2e-5 and the LoRA methods 2e-4, the standard ranges for each.
- **Gradient checkpointing** is enabled for every method. Unsloth uses its own implementation, which is part of what is being measured.
- **Loss is computed on response tokens only**; prompt tokens are masked.
- **Inference** applies every adapter to the same fp16 base model so all variants are compared at the same precision.
- **Cost** = measured GPU hours × an hourly price set in `configs/common.yaml`, with its source recorded.

---

## Repository layout

```
efficient-finetune-bench/
├── configs/                  # common.yaml + one file per method
├── data/synthetic/           # profiles, teacher letters, train/test splits, DATASHEET.md
├── src/efb/
│   ├── synth/                # profiles.py, letters.py, quality.py, build.py
│   ├── prompts.py            # dataset row -> instruction prompt and target
│   ├── data.py               # loading, response-only label masking, padding
│   ├── train.py              # the four training methods + measurement
│   ├── measure.py            # peak memory, timing, cost, environment capture
│   ├── generate.py           # test-set generation for any variant
│   ├── judge.py              # pairwise LLM judge with order randomization
│   ├── bench_infer.py        # latency and throughput
│   ├── report.py             # results/*.json -> results/summary.md
│   └── serve.py              # FastAPI service
├── scripts/run_all.sh
├── notebooks/colab_quickstart.ipynb
├── tests/                    # CPU-only unit tests, run in CI
└── results/
```

---

## Limitations

- One small model and one task; results may not transfer to larger models or other tasks.
- The training letters come from a 7B teacher, so fine-tuning is partly distillation of its style.
- The data is fictional, English-only, and limited to technology roles.
- An LLM judge can be biased; the manual spot check estimates how far to trust it.
- Free Colab GPUs vary slightly between sessions; every result file records the GPU and library versions.

---

## License

Code: MIT. Synthetic dataset in `data/synthetic/`: CC BY 4.0. Base and teacher models: Apache 2.0.
