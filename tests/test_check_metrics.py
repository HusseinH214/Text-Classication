import json

from src.check_metrics import check, main


def make_metrics(selected_f1, baseline_f1):
    """Minimal metrics.json content with only the fields the gate reads."""
    return {
        "selected": "logreg",
        "baseline": "dummy",
        "models": {
            "logreg": {"macro_f1": selected_f1},
            "dummy": {"macro_f1": baseline_f1},
        },
    }


def test_passes_when_margin_is_large_enough():
    passed, message = check(make_metrics(0.35, 0.09), min_margin=0.10)
    assert passed
    assert message.startswith("PASS")


def test_fails_when_margin_is_too_small():
    passed, message = check(make_metrics(0.15, 0.09), min_margin=0.10)
    assert not passed
    assert message.startswith("FAIL")


def test_exact_margin_passes():
    passed, _ = check(make_metrics(0.25, 0.125), min_margin=0.125)
    assert passed


def test_main_returns_exit_code(tmp_path):
    good = tmp_path / "good.json"
    bad = tmp_path / "bad.json"
    good.write_text(json.dumps(make_metrics(0.35, 0.09)), encoding="utf-8")
    bad.write_text(json.dumps(make_metrics(0.10, 0.09)), encoding="utf-8")
    assert main(["--metrics-path", str(good)]) == 0
    assert main(["--metrics-path", str(bad)]) == 1