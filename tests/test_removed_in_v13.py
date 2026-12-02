"""What v1.2 deprecated for removal in v1.3 is gone, and says so rather than doing something else."""

import pytest

import dataeval.core
from dataeval.data import Relabel
from dataeval.types import SourceIndex


@pytest.mark.required
class TestRemovedInV13:
    def test_compute_ratios_is_gone(self):
        assert not hasattr(dataeval.core, "compute_ratios")
        assert "compute_ratios" not in dataeval.core.__all__

    def test_source_index_target_keyword_is_gone(self):
        with pytest.raises(TypeError, match="target"):
            SourceIndex(3, target=7)  # type: ignore[call-arg]

    def test_source_index_target_property_is_gone(self):
        with pytest.raises(AttributeError):
            SourceIndex(3, 7).target  # type: ignore[attr-defined]  # noqa: B018

    @pytest.mark.parametrize("choice", [None, True, False])
    def test_relabel_reduce_detection_scores_is_gone(self, choice):
        with pytest.raises(TypeError, match="reduce_detection_scores"):
            Relabel({"car": "vehicle"}, ["vehicle"], reduce_detection_scores=choice)  # type: ignore[call-arg]
