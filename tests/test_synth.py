import json

from efb.data import load_examples
from efb.prompts import FIELDS
from efb.synth.build import filter_rows, split_rows
from efb.synth.profiles import ROLE_FAMILIES, make_profiles
from efb.synth.quality import check_letter, invented_skills


def _letter(p, body="I have shipped production systems and enjoy collaborating with teams. "):
    return (f"Dear Hiring Manager, I am applying for the {p['Job Title']} role at {p['Hiring Company']}. "
            + body * 15 + p["Applicant Name"])


def test_profiles_are_deterministic_and_complete():
    a, b = make_profiles(50, seed=1), make_profiles(50, seed=1)
    assert a == b
    assert len({p["id"] for p in a}) == 50
    for p in a:
        for col in [c for k, c in FIELDS.items() if k != "letter"]:
            assert p[col], col
        family_skills = set(ROLE_FAMILIES[p["family"]]["skills"])
        assert set(p["Skillsets"].split(", ")) <= family_skills


def test_different_seeds_differ():
    assert make_profiles(20, seed=1) != make_profiles(20, seed=2)


def test_no_singular_plural_bug():
    for p in make_profiles(200, seed=3):
        assert "1 years" not in p["Past Working Experience"] + p["Current Working Experience"]


def test_quality_accepts_grounded_letter():
    p = make_profiles(1, seed=7)[0]
    assert check_letter(_letter(p), p, 120, 450) == []


def test_quality_flags_common_failures():
    p = make_profiles(1, seed=7)[0]
    assert "too_short" in check_letter("Dear Hiring Manager", p, 120, 450)
    assert "missing_company" in check_letter(_letter(p).replace(p["Hiring Company"], "a company"), p, 120, 450)
    assert "placeholder" in check_letter(_letter(p) + " [Your Phone]", p, 120, 450)
    assert "ai_disclaimer" in check_letter(_letter(p) + " As an AI, I cannot", p, 120, 450)


def test_invented_skill_check_avoids_common_words():
    p = make_profiles(1, seed=7)[0]
    ok = _letter(p, body="I go the extra mile and value R&D work. ")
    assert invented_skills(ok, p) == []
    outside = next(s for s in ["Terraform", "Kotlin", "Snowflake"]
                   if s not in p["Skillsets"] and s not in p["Preferred Qualifications"])
    assert invented_skills(_letter(p, body=f"I have used {outside} extensively. "), p) == [outside]


def test_filter_and_split():
    profiles = make_profiles(100, seed=5)
    letters = {p["id"]: _letter(p) for p in profiles[:90]}  # 10 have no letter
    kept, reasons = filter_rows(profiles, letters, 120, 450)
    assert len(kept) == 90 and reasons["no_letter"] == 10
    train, test = split_rows(kept, 0.2, seed=5)
    assert not ({r["id"] for r in train} & {r["id"] for r in test})
    assert len(train) + len(test) == 90
    assert 14 <= len(test) <= 22
    assert {r["family"] for r in test} <= {r["family"] for r in train}


def test_load_examples_reads_local_jsonl(tmp_path):
    p = make_profiles(3, seed=9)
    rows = [{**r, FIELDS["letter"]: _letter(r)} for r in p]
    (tmp_path / "train.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    ex = load_examples(str(tmp_path), "train")
    assert len(ex) == 3 and ex[0]["prompt"].startswith("Write a professional cover letter")


def test_skill_inside_job_title_is_not_invented():
    p = {"Job Title": "Java Developer", "Hiring Company": "Acme Labs", "Skillsets": "Spring Boot, SQL",
         "Preferred Qualifications": "3+ years", "Past Working Experience": "x",
         "Current Working Experience": "y", "Qualifications": "BS"}
    assert invented_skills("I am applying for the Java Developer role.", p) == []
