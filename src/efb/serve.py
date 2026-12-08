"""Minimal FastAPI service around a fine-tuned model.

    MODEL_VARIANT=qlora_unsloth uvicorn efb.serve:app --port 8000
"""
from __future__ import annotations

import os

from fastapi import FastAPI
from pydantic import BaseModel

from .config import load_common
from .generate import generate_one, load_for_inference
from .prompts import FIELDS, build_prompt

app = FastAPI(title="cover-letter drafter")
_cfg = load_common()
_model, _tok = load_for_inference(os.environ.get("MODEL_VARIANT", "qlora_unsloth"), _cfg, merge=True)


class DraftRequest(BaseModel):
    job_title: str
    company: str = ""
    preferred: str = ""
    applicant: str = ""
    past: str = ""
    current: str = ""
    skills: str = ""
    qualifications: str = ""


@app.post("/draft")
def draft(req: DraftRequest):
    row = {FIELDS[k]: v for k, v in req.model_dump().items()}
    text = generate_one(_model, _tok, build_prompt(row), _cfg["max_new_tokens"])
    return {"cover_letter": text}
