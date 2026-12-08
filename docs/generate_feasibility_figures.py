#!/usr/bin/env python3
"""
Generate the figure on the Performance limits concept page (docs/source/concepts/PerformanceLimits.md).

The figure shows the five determinations Feasibility can reach for a 90% accuracy requirement, each from constructed
bounds. docs/tests/test_feasibility_figure.py gives the same five cases to the shipped rule function, ``decide``, and
checks the determination and limitation each column is titled with, so the figure cannot drift from the rules.

Usage (from the repository root, in the project environment):
    python docs/generate_feasibility_figures.py [--output-dir DIR]
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dataeval.performance._feasibility_target import Scope

ROOT = Path(__file__).resolve().parents[1]
THRESHOLD = 0.9


@dataclass(frozen=True)
class Case:
    """The bounds of one column and the determination (and limitation) the rules give them."""

    envelope: float | None
    envelope_scope: Scope | None
    witness: float | None
    determination: str
    limitation: str | None


# In the order the page explains them. An envelope from replicas covers the full input; one from local panels only the
# partition, so it covers only models that give one answer per group. Every determination that is not final
# (`not_ruled_out` and `unresolved`) names a limitation; a final one names none.
CASES = (
    Case(None, None, 0.93, "demonstrated_feasible", None),
    Case(0.85, "full_input", None, "infeasible_under_recorded_assumptions", None),
    Case(0.97, "full_input", 0.80, "not_ruled_out", "weak_witness"),
    Case(0.85, "partition_restricted", 0.80, "unresolved", "scope_restricted"),
    Case(0.85, "full_input", 0.93, "unresolved", "conflict"),
)

INK = "#1f2328"
MUTED = "#6e7781"
# Okabe-Ito vermilion and blue, told apart under the common color-vision deficiencies. The marker shapes
# and the words beside them carry the meaning too, for print and grayscale.
ENVELOPE = "#d55e00"
WITNESS = "#0072b2"
SCOPE_NOTE = "covers only models\nthat give one\nanswer per group"


def pyplot() -> Any:
    """Import matplotlib here, so that importing this module for its cases does not need it."""
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 9,
        "text.color": INK,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "svg.hashsalt": "dataeval-feasibility",
    })
    return plt


# The two long names break after an underscore, so that neighboring column titles do not touch.
BREAKS = {
    "demonstrated_feasible": "demonstrated_\nfeasible",
    "infeasible_under_recorded_assumptions": "infeasible_under_\nrecorded_assumptions",
}


def title(case: Case) -> str:
    """The column's determination in code form, with its limitation on the next line."""
    return BREAKS.get(case.determination, case.determination) + (f"\n{case.limitation}" if case.limitation else "")


def plot_determinations(out_dir: Path) -> None:
    """One column per case: the requirement as a dashed line, an envelope as a down marker, a witness as an up one."""
    plt = pyplot()

    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    for x, case in enumerate(CASES):
        hollow = case.envelope_scope == "partition_restricted"
        mx = x - 0.4  # the marker, at the left of its column; its label goes to the right, inside the column
        if case.envelope is not None:
            ax.plot(
                mx,
                case.envelope,
                marker="v",
                markersize=10,
                color=ENVELOPE,
                markerfacecolor="white" if hollow else ENVELOPE,
                markeredgewidth=1.8,
                linestyle="none",
            )
            ax.text(
                mx + 0.11, case.envelope, f"envelope {case.envelope:.0%}", va="center", fontsize=8.5, color=ENVELOPE
            )
            if hollow:
                ax.text(mx + 0.11, case.envelope - 0.009, SCOPE_NOTE, va="top", fontsize=7.5, color=ENVELOPE)
        if case.witness is not None:
            ax.plot(mx, case.witness, marker="^", markersize=10, color=WITNESS, linestyle="none")
            ax.text(mx + 0.11, case.witness, f"witness {case.witness:.0%}", va="center", fontsize=8.5, color=WITNESS)
    ax.axhline(THRESHOLD, color=INK, linestyle="--", linewidth=1.1)
    ax.text(-0.48, THRESHOLD - 0.006, f"requirement {THRESHOLD:.0%}", va="top", fontsize=8.5)
    for x in range(1, len(CASES)):
        ax.axvline(x - 0.5, color="#d0d7de", linewidth=0.8)
    ax.set_xlim(-0.5, len(CASES) - 0.5)
    ax.set_ylim(0.7, 1.0)
    ax.set_yticks([0.7, 0.8, 0.9, 1.0], ["70%", "80%", "90%", "100%"])
    ax.set_ylabel("accuracy")
    ax.xaxis.tick_top()
    ax.set_xticks(range(len(CASES)), [title(c) for c in CASES], fontfamily="monospace", fontsize=7.5)
    ax.tick_params(axis="x", length=0)
    for side in ("bottom", "right"):
        ax.spines[side].set_visible(False)
    save(fig, out_dir / "determinations.svg")


def save(fig: Any, path: Path) -> None:
    plt = pyplot()
    fig.savefig(path, format="svg", bbox_inches="tight", pad_inches=0.12, metadata={"Date": None})
    plt.close(fig)
    print(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[1])
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "docs/source/_static/images/concepts/feasibility",
        help="where to write",
    )
    out_dir: Path = parser.parse_args().output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_determinations(out_dir)


if __name__ == "__main__":
    main()
