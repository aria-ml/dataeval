"""Check that each column of the Feasibility determinations figure is what the shipped rules decide.

``docs/generate_feasibility_figures.py`` draws five constructed cases at a 90% requirement. Each is turned into bounds
here and given to ``decide``, the function that applies the rules, so a change to the rules that moves a determination
or a limitation fails here instead of leaving the figure stale. Rerun that script after changing its cases. The
committed SVG and the page's alt text must show the same cases, which the last two tests check.
"""

import re
import sys
from collections import Counter
from pathlib import Path

import pytest

from dataeval._experimental import quiet_experimental
from dataeval.performance._feasibility_decide import decide
from dataeval.performance._feasibility_evidence import Bound, Role, Source
from dataeval.performance._feasibility_target import Scope, TargetSpec

DOCS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DOCS))

from generate_feasibility_figures import CASES, SCOPE_NOTE, THRESHOLD, Case, title  # noqa: E402

PAGE = DOCS / "source/concepts/PerformanceLimits.md"
SVG = DOCS / "source/_static/images/concepts/feasibility/determinations.svg"

pytestmark = pytest.mark.filterwarnings("ignore::dataeval.exceptions.ExperimentalWarning")

with quiet_experimental():  # at import, outside the module's warning filter
    SPEC = TargetSpec(task="IC", metric="accuracy", threshold=THRESHOLD)


def bound(role: Role, value: float, scope: Scope) -> Bound:
    """One accuracy bound, informative and with its mean at the value. Envelopes are upper bounds, witnesses lower."""
    source: Source = "user_model"
    if role == "envelope":
        source = "local_panels" if scope == "partition_restricted" else "replicas"
    return Bound(
        requirement=0,
        source=source,
        role=role,
        quantity="accuracy",
        bound_type="upper" if role == "envelope" else "lower",
        information_scope=scope,
        population="items",
        sample="replica_items" if source == "replicas" else "audit_split",
        unit="image",
        state="informative",
        reason=None,
        bound=value,
        observed=value if role == "witness" else None,
        n=100,
        variance=0.04,
        radius=None,
        method="hybrid",
        alpha=0.01,
        assumptions=(),
        mean=value,
        support=1.0,
        delta=0.01,
    )


def bounds(case: Case) -> list[Bound]:
    """A replica envelope covers the full input, a local-panel one only the partition; a witness is a user's model."""
    found: list[Bound] = []
    if case.envelope is not None:
        assert case.envelope_scope is not None
        found.append(bound("envelope", case.envelope, case.envelope_scope))
    if case.witness is not None:
        found.append(bound("witness", case.witness, "full_input"))
    return found


@pytest.mark.required
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.determination + (f"-{c.limitation}" if c.limitation else ""))
def test_each_column_is_what_the_rules_decide(case: Case):
    decision = decide(SPEC, 0, bounds(case))
    assert decision.determination == case.determination
    assert decision.limitation == case.limitation  # None for a final determination


def drawn(case: Case) -> list[str]:
    """The text lines the script draws for a column: its title, then each bound's label."""
    lines = title(case).split("\n")
    if case.envelope is not None:
        lines.append(f"envelope {case.envelope:.0%}")
        if case.envelope_scope == "partition_restricted":
            lines += SCOPE_NOTE.split("\n")
    if case.witness is not None:
        lines.append(f"witness {case.witness:.0%}")
    return lines


@pytest.mark.required
def test_the_committed_svg_draws_each_case():
    # Matplotlib writes each text it draws as paths, preceded by the text in a comment.
    found = Counter(re.findall(r"<!-- (.*?) -->", SVG.read_text()))
    missing = Counter(line for case in CASES for line in drawn(case)) - found
    assert not missing, f"rerun docs/generate_feasibility_figures.py; {SVG.name} lacks {sorted(missing)}"


@pytest.mark.required
def test_the_alt_text_describes_each_case():
    alt = PAGE.read_text().split("determinations.svg\n---\nalt: >-\n", 1)[1].split("\n---\n", 1)[0]
    columns = re.split(r"Column \d, ", " ".join(alt.split()))[1:]
    assert len(columns) == len(CASES)
    for case, column in zip(CASES, columns, strict=True):
        name = case.determination + (f" with limitation {case.limitation}" if case.limitation else "")
        assert column.startswith(f"{name}:"), column
        for kind, value in (("envelope", case.envelope), ("witness", case.witness)):
            assert (f"{kind} at {value:.0%}" in column) if value is not None else (kind not in column), column
