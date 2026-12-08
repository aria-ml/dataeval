#!/usr/bin/env python3
"""
Generate the figures on the Dataset bias concept page (docs/source/concepts/DatasetBias.md).

Both figures show constructed values: 90 images, 30 each of car, truck and person, with
categorical factors, so the scores are exact and do not depend on a random draw. The
scores come from the shipped Balance and Diversity evaluators, and the script asserts the
values the page quotes, so a change that moves them fails here instead of leaving the page
stale. docs/tests/test_bias_figures.py runs the same check in CI.

Usage (from the repository root, in the project environment):
    python docs/generate_bias_figures.py [--output-dir DIR]
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from dataeval.bias import Balance, Diversity

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("car", "truck", "person")

# Each factor: its values, and the number of images of each class (rows: car, truck, person) at each value.
BALANCE_FACTORS = {
    "time_of_day": (("day", "dusk", "night"), ((11, 10, 9), (9, 11, 10), (10, 9, 11))),
    "location": (("highway", "street", "sidewalk"), ((6, 21, 3), (24, 6, 0), (0, 4, 26))),
}
DIVERSITY_FACTORS = {
    "camera": (("A", "B", "C"), ((12, 10, 8), (11, 10, 9), (11, 10, 9))),
    "weather": (("clear", "cloudy", "rain", "fog"), ((24, 4, 1, 1), (24, 3, 2, 1), (24, 3, 2, 1))),
}

# The values the page quotes, rounded to 2 decimals: mi_value from Balance's `balance` table
# and the Simpson index from Diversity's `factors` table.
QUOTED = {
    "balance": {"time_of_day": 0.00, "location": 0.47},
    "diversity": {"camera": 0.98, "weather": 0.17},
}

Factors = dict[str, tuple[tuple[str, ...], tuple[tuple[int, ...], ...]]]


@dataclass
class Rows:
    """The fields of MetadataLike that Balance and Diversity read, built from plain arrays."""

    class_labels: np.ndarray
    factor_data: np.ndarray
    factor_names: list[str]
    is_binned: list[bool]
    index2label: dict[int, str]
    item_indices: np.ndarray


def rows(factors: Factors) -> Rows:
    """One row per image, class by class, with each factor coded 0, 1, 2, ... in the order of its values."""
    tables = [np.asarray(counts) for _, counts in factors.values()]
    sizes = tables[0].sum(axis=1)
    assert all((t.sum(axis=1) == sizes).all() for t in tables), "every factor must describe the same images"
    labels = np.repeat(np.arange(len(CLASSES)), sizes)
    codes = np.stack([np.concatenate([np.repeat(np.arange(t.shape[1]), r) for r in t]) for t in tables], axis=1)
    # is_binned is False: each code stands for a category, so the scores tabulate the codes exactly.
    return Rows(labels, codes, list(factors), [False] * len(tables), dict(enumerate(CLASSES)), np.arange(labels.size))


def balance_scores() -> dict[str, float]:
    """Each factor's mi_value against the class, from the class-to-factor rows of Balance's `balance` table."""
    table = Balance().evaluate(rows(BALANCE_FACTORS)).balance
    return {name: float(table.filter(table["factor_name"] == name)["mi_value"].item()) for name in BALANCE_FACTORS}


def diversity_scores() -> dict[str, float]:
    """Each factor's Simpson index, from Diversity's `factors` table."""
    table = Diversity(method="simpson").evaluate(rows(DIVERSITY_FACTORS)).factors
    return {
        name: float(table.filter(table["factor_name"] == name)["diversity_value"].item()) for name in DIVERSITY_FACTORS
    }


INK = "#1f2328"
MUTED = "#6e7781"
# Okabe-Ito sky blue, orange and bluish green: told apart under the common color-vision deficiencies,
# and light enough for dark text inside them. Hatches carry the class too, for print and grayscale.
CLASS_STYLE = {
    "car": {"color": "#56b4e9", "hatch": ""},
    "truck": {"color": "#e69f00", "hatch": "///"},
    "person": {"color": "#009e73", "hatch": "\\\\\\"},
}
BAR = "#56b4e9"


def pyplot() -> Any:
    """Import matplotlib here, so that importing this module for its scores does not need it."""
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 9,
        "text.color": INK,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.titlesize": 9,
        "xtick.color": INK,
        "ytick.color": INK,
        "hatch.linewidth": 0.8,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "svg.hashsalt": "dataeval-bias",
    })
    return plt


def save(fig: Any, path: Path) -> None:
    plt = pyplot()
    fig.savefig(path, format="svg", bbox_inches="tight", pad_inches=0.12, metadata={"Date": None})
    plt.close(fig)
    print(f"wrote {path}")


def title(ax: Any, factor: str, score: str) -> None:
    ax.set_title(f"{factor.replace('_', ' ').capitalize()}: {score}", loc="left", fontweight="bold")


def plot_balance(scores: dict[str, float], out_dir: Path) -> None:
    """The class mix at each value of a factor that ignores the class and of one that tracks it."""
    plt = pyplot()
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw={"wspace": 0.35})
    for ax, (factor, (values, counts)) in zip(axes, BALANCE_FACTORS.items(), strict=True):
        table = np.asarray(counts)  # (class, value)
        shares = table / table.sum(axis=0)
        ys = np.arange(len(values))[::-1]
        left = np.zeros(len(values))
        for name, share, count in zip(CLASSES, shares, table, strict=True):
            style = CLASS_STYLE[name]
            ax.barh(
                ys, share, left=left, height=0.62, color=style["color"], hatch=style["hatch"], edgecolor="white", lw=1.5
            )
            for y, x0, w, n in zip(ys, left, share, count, strict=True):
                if w >= 0.08:  # a narrower segment has no room for its count
                    ax.text(
                        x0 + w / 2,
                        y,
                        str(n),
                        ha="center",
                        va="center",
                        fontsize=8.5,
                        bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.85},
                    )
            left += share
        ax.set_yticks(ys, [f"{v}\n({n} images)" for v, n in zip(values, table.sum(axis=0), strict=True)])
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
        ax.set_xlabel("share of the images at that value")
        title(ax, factor, f"mi_value = {scores[factor]:.2f}")
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
    handles = [Patch(fc=CLASS_STYLE[n]["color"], hatch=CLASS_STYLE[n]["hatch"], ec="white", label=n) for n in CLASSES]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.06),
        ncol=3,
        frameon=False,
        handleheight=1.4,
        handlelength=2.2,
    )
    save(fig, out_dir / "balance.svg")


def plot_diversity(scores: dict[str, float], out_dir: Path) -> None:
    """Images at each value of a factor spread evenly over its values and of one concentrated in one value."""
    plt = pyplot()

    # Panel widths in proportion to the number of values, so every bar has the same width.
    ratios = [len(values) for values, _ in DIVERSITY_FACTORS.values()]
    fig, axes = plt.subplots(
        1, 2, figsize=(7.2, 2.4), sharey=True, gridspec_kw={"wspace": 0.12, "width_ratios": ratios}
    )
    for ax, (factor, (values, counts)) in zip(axes, DIVERSITY_FACTORS.items(), strict=True):
        totals = np.asarray(counts).sum(axis=0)
        xs = np.arange(len(values))
        ax.bar(xs, totals, width=0.55, color=BAR)
        for x, n in zip(xs, totals, strict=True):
            ax.text(x, n + 1.5, str(n), ha="center", va="bottom")
        ax.set_xticks(xs, values)
        ax.set_xlim(-0.6, len(values) - 0.4)
        title(ax, factor, f"Simpson index = {scores[factor]:.2f}")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("images")
    axes[0].set_ylim(0, 82)
    save(fig, out_dir / "diversity.svg")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[1])
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "docs/source/_static/images/concepts/bias", help="where to write"
    )
    out_dir: Path = parser.parse_args().output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    balance, diversity = balance_scores(), diversity_scores()
    # The values the page quotes.
    assert {k: round(v, 2) for k, v in balance.items()} == QUOTED["balance"], balance
    assert {k: round(v, 2) for k, v in diversity.items()} == QUOTED["diversity"], diversity
    plot_balance(balance, out_dir)
    plot_diversity(diversity, out_dir)


if __name__ == "__main__":
    main()
