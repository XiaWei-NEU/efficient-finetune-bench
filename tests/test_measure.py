import pytest

from efb.measure import cost_usd, percent_reduction, percentile


def test_percentile_interpolates():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([5], 95) == 5
    with pytest.raises(ValueError):
        percentile([], 50)


def test_percent_reduction_and_cost():
    assert percent_reduction(10.0, 2.5) == 75.0
    assert percent_reduction(None, 1) is None
    assert percent_reduction(0, 1) is None
    assert cost_usd(3600, 0.5) == 0.5
    assert cost_usd(3600, None) is None
