import csv
import json

from efb.report import build_report, human_agreement


def _run(method, mem, secs, cost):
    return {"method": method, "peak_allocated_gb": mem, "train_seconds": secs,
            "tokens_per_second": 1000.0, "cost_usd": cost, "final_train_loss": 1.0,
            "environment": {"gpu": "Tesla T4"}}


def test_report_computes_reduction(tmp_path):
    (tmp_path / "train_full_ft.json").write_text(json.dumps(_run("full_ft", 10.0, 1200, 0.2)))
    (tmp_path / "train_qlora_unsloth.json").write_text(json.dumps(_run("qlora_unsloth", 2.0, 600, 0.1)))
    md = build_report(tmp_path)
    assert "80.0% less" in md and "50.0% less" in md
    assert "Tesla T4" in md


def test_human_agreement(tmp_path):
    path = tmp_path / "manual.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "judge_outcome", "human_outcome"])
        w.writeheader()
        w.writerows([{"id": 1, "judge_outcome": "a", "human_outcome": "a"},
                     {"id": 2, "judge_outcome": "b", "human_outcome": "tie"},
                     {"id": 3, "judge_outcome": "a", "human_outcome": ""}])
    assert human_agreement(path) == {"checked": 2, "agreement_percent": 50.0}
