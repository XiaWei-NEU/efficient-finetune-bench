"""Rule-based quality filters for teacher-generated letters. Pure Python, unit-tested."""
from __future__ import annotations

import re

from .profiles import all_skills

PLACEHOLDER_RE = re.compile(r"\[[^\]]{1,40}\]|<[^>]{1,40}>|\bXYZ\b|\bABC\b")
AI_DISCLAIMER_RE = re.compile(r"\bas an ai\b|\blanguage model\b", re.IGNORECASE)


# Skills that collide with ordinary English ("go", "R&D") are skipped by the
# invented-skill check; acronyms are matched case-sensitively.
AMBIGUOUS_SKILLS = {"Go", "R"}


def _mentions(text: str, phrase: str, case_sensitive: bool = False) -> bool:
    pattern = r"(?<![\w])" + re.escape(phrase) + r"(?![\w])"
    flags = 0 if case_sensitive else re.IGNORECASE
    return re.search(pattern, text, flags) is not None


def _is_acronym(skill: str) -> bool:
    return skill.isupper() or (len(skill) <= 3 and skill[:1].isupper())


def invented_skills(letter: str, profile: dict) -> list[str]:
    """Skills from the global vocabulary that the letter mentions but that appear nowhere
    in the application (skills, requirements, job title, experience, or qualifications)."""
    allowed_text = " ".join(profile[c] for c in (
        "Skillsets", "Preferred Qualifications", "Job Title",
        "Past Working Experience", "Current Working Experience", "Qualifications"))
    found = []
    for skill in sorted(all_skills() - AMBIGUOUS_SKILLS):
        cs = _is_acronym(skill)
        if _mentions(letter, skill, cs) and not _mentions(allowed_text, skill, cs):
            found.append(skill)
    return found


def check_letter(letter: str, profile: dict, min_words: int, max_words: int) -> list[str]:
    """Return a list of failure reasons; empty means the letter passes."""
    reasons = []
    words = len(letter.split())
    if words < min_words:
        reasons.append("too_short")
    if words > max_words:
        reasons.append("too_long")
    if not _mentions(letter, profile["Job Title"]):
        reasons.append("missing_job_title")
    if not _mentions(letter, profile["Hiring Company"]):
        reasons.append("missing_company")
    if PLACEHOLDER_RE.search(letter):
        reasons.append("placeholder")
    if AI_DISCLAIMER_RE.search(letter):
        reasons.append("ai_disclaimer")
    if invented_skills(letter, profile):
        reasons.append("invented_skill")
    return reasons
