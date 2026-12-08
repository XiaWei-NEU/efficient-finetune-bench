"""Turn a dataset row into an instruction prompt and a target response.

Kept free of heavy imports so it can be unit-tested on CPU.
"""
from __future__ import annotations

# Column names shared by the synthetic dataset (efb.synth). Change here if you switch datasets.
FIELDS = {
    "job_title": "Job Title",
    "preferred": "Preferred Qualifications",
    "company": "Hiring Company",
    "applicant": "Applicant Name",
    "past": "Past Working Experience",
    "current": "Current Working Experience",
    "skills": "Skillsets",
    "qualifications": "Qualifications",
    "letter": "Cover Letter",
}

# The source data contains common UTF-8/CP1252 mojibake such as "â€™".
_MOJIBAKE = {
    "\u00e2\u20ac\u2122": "'",
    "\u00e2\u20ac\u02dc": "'",
    "\u00e2\u20ac\u0153": '"',
    "\u00e2\u20ac\u009d": '"',
    "\u00e2\u20ac\u201d": "-",
    "\u00e2\u20ac\u201c": "-",
    "\u00e2\u20ac\u00a6": "...",
}

INSTRUCTION = (
    "Write a professional cover letter for the job application below. "
    "Use only the facts provided about the applicant and do not invent experience."
)


def clean_text(value) -> str:
    if value is None:
        return ""
    text = str(value)
    for bad, good in _MOJIBAKE.items():
        text = text.replace(bad, good)
    return " ".join(text.split())


def _field(row: dict, key: str) -> str:
    text = clean_text(row.get(FIELDS[key]))
    return text if text else "Not provided"


def build_prompt(row: dict) -> str:
    lines = [
        INSTRUCTION,
        "",
        f"Job title: {_field(row, 'job_title')}",
        f"Company: {_field(row, 'company')}",
        f"Preferred qualifications: {_field(row, 'preferred')}",
        f"Applicant name: {_field(row, 'applicant')}",
        f"Past experience: {_field(row, 'past')}",
        f"Current experience: {_field(row, 'current')}",
        f"Skills: {_field(row, 'skills')}",
        f"Qualifications: {_field(row, 'qualifications')}",
    ]
    return "\n".join(lines)


def build_target(row: dict) -> str:
    return clean_text(row.get(FIELDS["letter"]))


def to_example(row: dict) -> dict | None:
    """Return {'prompt', 'response'} or None if the row has no usable letter."""
    response = build_target(row)
    if not response:
        return None
    return {"prompt": build_prompt(row), "response": response}
