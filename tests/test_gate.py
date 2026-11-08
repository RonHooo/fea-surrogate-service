import numpy as np
import pytest

from service.gate import Gate, val_threshold


@pytest.mark.parametrize("n,allowed", [(60, 6), (100, 10), (59, 5), (10, 1)])
def test_at_most_ten_percent_of_val_above_threshold(n, allowed):
    s = np.random.default_rng(n).normal(size=n)
    t = val_threshold(s, 0.10)
    assert (s > t).sum() == allowed


def test_ties_never_route_more_than_allowed():
    s = np.array([1.0] * 10 + [0.5] * 50)
    t = val_threshold(s, 0.10)
    assert (s > t).sum() <= 6


def test_route_is_strictly_above():
    g = Gate("S2", 4.0)
    assert not g.route_to_fea({"S2": 4.0})
    assert g.route_to_fea({"S2": 4.0001})
