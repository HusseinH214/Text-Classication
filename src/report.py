"""Draw result figures from a metrics.json.

Run from the repo root after a full training run:
    python -m src.report
"""

import argparse
import json
from pathlib import Path

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from src import config

TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#d9d9d9"
HIGHLIGHT = "#257de0"
OTHER = "#b3b3b3"
# Single-hue sequential ramp (light -> dark blue) for the confusion matrix.
SEQUENTIAL = [
    "#f4f8fd", "#cce3fd", "#9dc8f7", "#6aabf1",
    "#338ced", "#2370cd", "#1757ac", "#0e3d7e",
]


def row_percentages(matrix: list[list[int]]) -> list[list[float]]:
    """Each row as percentages of its total (0 for an empty row)."""
    result = []
    for row in matrix:
        total = sum(row)
        result.append([100 * value / total if total else 0.0 for value in row])
    return result


def plot_confusion_matrix(metrics: dict) -> Figure:
    """Confusion matrix of the selected model: colour = row %, label = row % and count."""
    name = metrics["selected"]
    labels = metrics["labels"]
    counts = metrics["models"][name]["confusion_matrix"]
    percents = row_percentages(counts)

    fig = Figure(figsize=(6.6, 6.2), dpi=150)
    ax = fig.add_subplot()
    cmap = LinearSegmentedColormap.from_list("blues", SEQUENTIAL)
    ax.imshow(percents, cmap=cmap, vmin=0, vmax=100)

    for i, row in enumerate(percents):
        for j, pct in enumerate(row):
            color = "white" if pct >= 45 else TEXT
            ax.text(
                j, i, f"{pct:.0f}%\n({counts[i][j]})",
                ha="center", va="center", color=color, fontsize=9,
            )

    short = [label.replace("Extremely ", "Extr. ") for label in labels]
    ax.set_xticks(range(len(labels)), short, rotation=30, ha="right", color=TEXT)
    ax.set_yticks(range(len(labels)), short, color=TEXT)
    ax.set_xlabel("Predicted label", color=TEXT_MUTED)
    ax.set_ylabel("True label", color=TEXT_MUTED)
    # White lines between cells separate them without a heavy grid.
    ax.set_xticks([x - 0.5 for x in range(1, len(labels))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(labels))], minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    result = metrics["models"][name]
    ax.set_title(
        f"Confusion matrix: {name} on the {metrics['eval_set']} set "
        f"(n={metrics['n_eval']:,})\n"
        f"macro-F1 {result['macro_f1']:.3f} · rows sum to 100%",
        color=TEXT, fontsize=11, loc="left",
    )
    fig.tight_layout()
    return fig


def plot_model_comparison(metrics: dict) -> Figure:
    """Macro-F1 of every candidate, the selected one highlighted, the CI gate marked."""
    models = metrics["models"]
    names = sorted(models, key=lambda n: models[n]["macro_f1"])
    scores = [models[n]["macro_f1"] for n in names]
    colors = [HIGHLIGHT if n == metrics["selected"] else OTHER for n in names]

    fig = Figure(figsize=(7.5, 3.6), dpi=150)
    ax = fig.add_subplot()
    ax.barh(names, scores, color=colors, height=0.55)
    for y, score in enumerate(scores):
        ax.text(score + 0.008, y, f"{score:.3f}", va="center", color=TEXT, fontsize=9)

    gate = models[metrics["baseline"]]["macro_f1"] + config.MIN_MARGIN
    ax.axvline(gate, color=TEXT_MUTED, linestyle="--", linewidth=1)
    ax.text(
        gate + 0.008,
        names.index(metrics["baseline"]),
        f"CI gate: {metrics['baseline']} + {config.MIN_MARGIN:.2f}",
        color=TEXT_MUTED,
        fontsize=8,
        va="center",
        backgroundcolor="white",
    )

    ax.set_xlim(0, min(1.0, max(scores) + 0.15))
    ax.set_xlabel("Macro-F1", color=TEXT_MUTED)
    ax.tick_params(colors=TEXT, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_title(
        f"Candidate models on the {metrics['eval_set']} set ({metrics['selected']} selected)",
        color=TEXT, fontsize=11, loc="left",
    )
    fig.tight_layout()
    return fig


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Draw result figures from metrics.json.")
    parser.add_argument(
        "--metrics-path", type=Path, default=config.REPORTS_DIR / "metrics.json"
    )
    parser.add_argument("--out-dir", type=Path, default=config.REPORTS_DIR)
    args = parser.parse_args(argv)

    metrics = json.loads(args.metrics_path.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for filename, fig in [
        ("confusion_matrix.png", plot_confusion_matrix(metrics)),
        ("model_comparison.png", plot_model_comparison(metrics)),
    ]:
        path = args.out_dir / filename
        fig.savefig(path, facecolor="white")
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()