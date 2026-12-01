"""Metric gate: fail unless the selected model beats the baseline by config.MIN_MARGIN.

Run from the repo root after training:  python -m src.check_metrics
"""

import argparse
import json
import sys
from pathlib import Path

from src import config


def check(metrics: dict, min_margin: float = config.MIN_MARGIN) -> tuple[bool, str]:
    """Return (passed, message) comparing macro-F1 of selected vs baseline."""
    selected = metrics["selected"]
    baseline = metrics["baseline"]
    selected_f1 = metrics["models"][selected]["macro_f1"]
    baseline_f1 = metrics["models"][baseline]["macro_f1"]
    margin = selected_f1 - baseline_f1
    passed = margin >= min_margin
    verdict = "PASS" if passed else "FAIL"
    message = (
        f"{verdict}: {selected} macro-F1 {selected_f1:.3f} vs {baseline} {baseline_f1:.3f} "
        f"(margin {margin:.3f}, required {min_margin:.3f})"
    )
    return passed, message


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fail if the model doesn't beat the baseline.")
    parser.add_argument("--metrics-path", type=Path, default=config.METRICS_PATH)
    args = parser.parse_args(argv)

    metrics = json.loads(args.metrics_path.read_text(encoding="utf-8"))
    passed, message = check(metrics)
    print(message)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())