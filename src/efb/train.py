"""Train one method and record peak GPU memory, wall-clock time, and cost.

Run each method in its own process so peak-memory numbers do not leak between
runs and so Unsloth's patches never affect the Hugging Face baselines:

    python -m efb.train --method qlora_unsloth
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

from . import measure
from .config import load_config
from .data import Collator, count_trained_tokens, load_examples, tokenize_example


class ListDataset:
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def _lora_config(cfg):
    from peft import LoraConfig

    lc = cfg["lora"]
    return LoraConfig(
        r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
        target_modules=lc["target_modules"], bias="none", task_type="CAUSAL_LM",
    )


def _cast_trainable_to_fp32(model):
    # fp16 AMP cannot unscale fp16 gradients, so trainable (LoRA) params must be fp32.
    import torch

    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()


def build_model(cfg):
    """Return (model, tokenizer, uses_unsloth_checkpointing)."""
    method = cfg["method"]
    name = cfg["model_name"]

    if method == "qlora_unsloth":
        from unsloth import FastLanguageModel  # must be imported before transformers

        model, tok = FastLanguageModel.from_pretrained(
            model_name=name, max_seq_length=cfg["max_seq_length"],
            dtype=None, load_in_4bit=True,  # dtype=None -> fp16 on a T4
        )
        lc = cfg["lora"]
        model = FastLanguageModel.get_peft_model(
            model, r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
            target_modules=lc["target_modules"], bias="none",
            use_gradient_checkpointing="unsloth", random_state=cfg["seed"],
        )
        return model, tok, True

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(name)

    if method == "full_ft":
        # fp32 master weights + fp16 autocast: the standard mixed-precision setup on a T4.
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        return model, tok, False

    from peft import get_peft_model, prepare_model_for_kbit_training

    if method == "lora_fp16":
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    elif method == "qlora_hf":
        bnb = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(name, quantization_config=bnb)
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    else:
        raise ValueError(method)

    model = get_peft_model(model, _lora_config(cfg))
    _cast_trainable_to_fp32(model)
    return model, tok, False


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.method)
    method = cfg["method"]

    if method == "qlora_unsloth":
        import unsloth  # noqa: F401  (patch before transformers is imported)

    import torch
    from transformers import Trainer, TrainingArguments, set_seed

    set_seed(cfg["seed"])
    random.seed(cfg["seed"])
    measure.reset_peak_memory()

    model, tok, unsloth_gc = build_model(cfg)
    model.config.use_cache = False  # incompatible with gradient checkpointing during training
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    train_raw = load_examples(cfg["dataset"], "train")
    train_feats = [tokenize_example(ex, tok, cfg["max_seq_length"]) for ex in train_raw]
    tokens_per_epoch = count_trained_tokens(train_feats)

    out_dir = Path(cfg["output_root"]) / method
    args_tr = TrainingArguments(
        output_dir=str(out_dir / "trainer"),
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        num_train_epochs=cfg["num_train_epochs"],
        learning_rate=cfg["learning_rate"],
        warmup_ratio=cfg["warmup_ratio"],
        lr_scheduler_type="linear",
        optim="adamw_torch",
        fp16=True,
        logging_steps=10,
        save_strategy="no",
        report_to="none",
        seed=cfg["seed"],
        remove_unused_columns=False,
        gradient_checkpointing=False,  # enabled on the model above for every method
    )
    trainer = Trainer(
        model=model, args=args_tr,
        train_dataset=ListDataset(train_feats),
        data_collator=Collator(tok.pad_token_id),
    )

    with measure.timer() as t:
        result = trainer.train()
    torch.cuda.synchronize()

    trained_tokens = tokens_per_epoch * cfg["num_train_epochs"]
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    payload = {
        "method": method,
        "model_name": cfg["model_name"],
        "dataset": cfg["dataset"],
        "train_examples": len(train_feats),
        "epochs": cfg["num_train_epochs"],
        "effective_batch_size": cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"],
        "learning_rate": cfg["learning_rate"],
        "unsloth_gradient_checkpointing": unsloth_gc,
        "trainable_params": trainable,
        "train_seconds": round(t["seconds"], 1),
        "trained_tokens": trained_tokens,
        "tokens_per_second": round(trained_tokens / t["seconds"], 1),
        "final_train_loss": round(float(result.training_loss), 4),
        "gpu_hourly_usd": cfg.get("gpu_hourly_usd"),
        "gpu_price_source": cfg.get("gpu_price_source"),
        "cost_usd": measure.cost_usd(t["seconds"], cfg.get("gpu_hourly_usd")),
        **measure.peak_memory_gb(),
        "environment": measure.environment(),
    }

    save_dir = out_dir / "model"
    model.save_pretrained(save_dir)  # full weights for full_ft, adapter only for LoRA methods
    tok.save_pretrained(save_dir)

    path = measure.write_json(Path(cfg["results_dir"]) / f"train_{method}.json", payload)
    print(f"[{method}] peak {payload['peak_allocated_gb']} GB, {payload['train_seconds']} s -> {path}")


if __name__ == "__main__":
    main()
