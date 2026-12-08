from efb.judge import aggregate, build_judge_prompt, map_verdict, parse_verdict


def test_parse_verdict_variants():
    assert parse_verdict('{"winner": "A", "reason": "x"}') == "A"
    assert parse_verdict('Sure.\n{"winner": "b", "reason": "x"}') == "B"
    assert parse_verdict('{"winner": "Tie"}') == "tie"
    assert parse_verdict("winner: B because ...") == "B"
    assert parse_verdict("no idea") is None


def test_map_verdict_undoes_position_swap():
    assert map_verdict("A", a_first=True) == "a"
    assert map_verdict("A", a_first=False) == "b"
    assert map_verdict("B", a_first=False) == "a"
    assert map_verdict("tie", a_first=False) == "tie"
    assert map_verdict(None, a_first=True) is None


def test_aggregate_ignores_unparseable():
    s = aggregate(["a", "a", "b", "tie", None])
    assert s["judged"] == 4 and s["unparseable"] == 1
    assert s["percent"] == {"a": 50.0, "tie": 25.0, "b": 25.0}


def test_prompt_contains_both_letters():
    p = build_judge_prompt("details", "LETTER ONE", "LETTER TWO")
    assert "LETTER ONE" in p and "LETTER TWO" in p and '"winner"' in p
