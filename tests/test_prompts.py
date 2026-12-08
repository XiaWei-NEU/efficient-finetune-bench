from efb.prompts import FIELDS, build_prompt, clean_text, to_example


def test_clean_text_fixes_mojibake_and_whitespace():
    assert clean_text("master\u00e2\u20ac\u2122s   degree\n") == "master's degree"
    assert clean_text(None) == ""


def test_missing_fields_are_marked():
    row = {FIELDS["job_title"]: "Data Engineer", FIELDS["letter"]: "Dear Hiring Manager"}
    prompt = build_prompt(row)
    assert "Job title: Data Engineer" in prompt
    assert "Skills: Not provided" in prompt


def test_rows_without_letter_are_skipped():
    assert to_example({FIELDS["job_title"]: "X"}) is None
    ex = to_example({FIELDS["job_title"]: "X", FIELDS["letter"]: " Hi  there "})
    assert ex["response"] == "Hi there"
