import pytest

from scripts import type_completeness as tc

pytestmark = pytest.mark.infrastructure


def test_score_is_read_from_pyrights_report():
    assert tc.completeness('{"typeCompleteness": {"completenessScore": 0.93}}') == 0.93


def test_gate_fails_at_ninety_percent_and_below():
    assert tc.gate(0.9) == "Type completeness 90.0% is not above the 90% required by NFR-3"
    assert tc.gate(0.9001) is None
