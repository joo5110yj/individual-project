import numpy as np
import pytest
from src.mechanisms import (midpoint_mechanism, median_mechanism, leftmost_mechanism,
                            lrm_mechanism, make_phantom_median)
from src.detector import find_manipulations
from src.metrics import max_cost, optimal_max_cost, ratio

PROFILES = [[0, 1], [0, 1, 2, 10], [1, 4, 7], [0, 0, 9], [2, 3, 5, 8, 9]]


def test_midpoint_unit_example_from_paper_notes():
    # agents at 0 and 1: the agent at 1 reports 2, the midpoint moves from 0.5 to 1, gain 0.5
    found = find_manipulations(midpoint_mechanism, [0, 1])
    assert any(i == 1 and abs(g - 0.5) < 1e-9 for i, _, g in found)


def test_even_n_median_is_manipulable():
    # With an even number of agents, numpy averages the middle two reports.
    # This allows the agent at location 1 to benefit from misreporting.
    found = find_manipulations(median_mechanism, [0, 1, 2, 10])
    assert any(i == 1 and abs(g - 0.5) < 1e-9 for i, _, g in found)


def test_leftmost_max_cost_ratio_is_exactly_2():
    for p in PROFILES:
        # The leftmost outcome has twice the optimal maximum cost on non-degenerate profiles.
        # Skip identical-location profiles where the optimal maximum cost is zero.
        if max(p) > min(p):
            assert ratio(max_cost(leftmost_mechanism(p), p), optimal_max_cost(p)) == pytest.approx(2.0)


# LRM selects an endpoint half the time and the midpoint half the time.
# This gives an expected maximum-cost ratio of 1.5.
def test_lrm_expected_max_cost_ratio_is_exactly_1_5():
    for p in PROFILES:
        assert ratio(max_cost(lrm_mechanism(p), p), optimal_max_cost(p)) == pytest.approx(1.5)


# Check that no tested misreport improves an agent's expected cost.
def test_lrm_has_no_expected_gain():
    for p in PROFILES:
        assert find_manipulations(lrm_mechanism, p) == []


def test_random_phantom_medians_are_never_manipulated():
    rng = np.random.default_rng(1)
    for _ in range(15):
        n = int(rng.integers(2, 6))
        # Both n-1 and n+1 phantoms give an odd total number of values.
        k = int(rng.choice([n - 1, n + 1]))
        # Allow phantom locations both inside and outside the true location range.
        mech = make_phantom_median(list(rng.uniform(-5, 15, k)))
        p = list(rng.uniform(0, 10, n))
        assert find_manipulations(mech, p) == []
