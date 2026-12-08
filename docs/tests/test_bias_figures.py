"""Check the scores in the Dataset bias page's figures against the shipped evaluators, and that the page quotes them.

``docs/generate_bias_figures.py`` draws the page's Balance and Diversity figures from constructed data and scores it
with the shipped code. A change to either evaluator that moves a score fails here instead of leaving the figures and the
page stale. Rerun that script after changing its data or the evaluators.
"""

import sys
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DOCS))

from generate_bias_figures import QUOTED, balance_scores, diversity_scores  # noqa: E402

PAGE = DOCS / "source" / "concepts" / "DatasetBias.md"


@pytest.mark.required
def test_the_scores_round_to_the_quoted_values():
    computed = {"balance": balance_scores(), "diversity": diversity_scores()}
    assert {figure: {name: round(v, 2) for name, v in scores.items()} for figure, scores in computed.items()} == QUOTED


@pytest.mark.required
def test_the_page_quotes_each_value():
    text = PAGE.read_text()
    missing = [
        f"{name} {value:.2f}"
        for scores in QUOTED.values()
        for name, value in scores.items()
        if f"{value:.2f}" not in text
    ]
    assert not missing, f"{PAGE.name} does not quote: {', '.join(missing)}"
