import numpy as np
import pytest
from src.mechanisms import (leftmost_mechanism, rightmost_mechanism, dictator_mechanism,
                            make_phantom_median, mean_mechanism, midpoint_mechanism,
                            median_mechanism)
from src.detector import find_manipulations
from src.metrics import social_cost, max_cost, optimal_social_cost, optimal_max_cost, ratio
from src.search import (brute_force, pruned_brute_force, random_search, local_search,
                        find_manipulations_by)

# Include different profile sizes, repeated locations and identical reports.
PROFILES = [[0, 0, 9], [1, 4, 7], [2, 3, 5, 8, 9], [0, 1, 2, 10, 10], [5, 5, 5]]


def test_simple_outcomes():
    assert leftmost_mechanism([3, 1, 7]) == 1.0
    assert rightmost_mechanism([3, 1, 7]) == 7.0
    assert dictator_mechanism([3, 1, 7]) == 3.0


@pytest.mark.parametrize("mech", [leftmost_mechanism, rightmost_mechanism, dictator_mechanism])
# These rules should produce no profitable misreports on the test profiles.
def test_strategy_proof_rules_never_manipulated(mech):
    for p in PROFILES:
        assert find_manipulations(mech, p) == []


def test_phantom_median_is_never_manipulated():
    mech = make_phantom_median([2.0, 6.0])   # 3 reports + 2 phantoms = 5 values (odd)
    for p in [[0, 0, 9], [1, 4, 7], [3, 3, 3]]:
        assert find_manipulations(mech, p) == []


def test_phantom_median_matches_leftmost_with_far_left_phantoms():
    n = 5
    # Placing n-1 phantoms far to the left makes the median equal the
    # smallest real report for these profiles.
    mech = make_phantom_median([-1e9] * (n - 1))
    for p in PROFILES:
        if len(p) == n:
            assert mech(p) == leftmost_mechanism(p)


def test_phantom_median_rejects_even_total():
    with pytest.raises(ValueError):
        make_phantom_median([1.0])([0, 5, 9])   # 3 reports + 1 phantom = 4 values (even)


def test_metrics():
    # Use a small profile where the optimal costs can be calculated by hand.
    xs = [0, 0, 9]
    assert social_cost(0, xs) == 9
    assert max_cost(0, xs) == 9
    assert optimal_social_cost(xs) == 9
    assert optimal_max_cost(xs) == 4.5
    assert ratio(max_cost(4.5, xs), optimal_max_cost(xs)) == 1.0


@pytest.mark.parametrize("mech", [mean_mechanism, median_mechanism, midpoint_mechanism,
                                  leftmost_mechanism, rightmost_mechanism])
def test_pruned_agrees_with_brute_force(mech):
    for p in PROFILES:
        fb, calls_b = find_manipulations_by(brute_force, mech, p)
        fp, calls_p = find_manipulations_by(pruned_brute_force, mech, p)
        assert [a[0] for a in fb] == [a[0] for a in fp]          # same agents can gain
        assert all(abs(x[2] - y[2]) < 1e-9 for x, y in zip(fb, fp))  # same best gain
        # Pruning should not require more evaluations than exhaustive search.
        assert calls_p <= calls_b


@pytest.mark.parametrize("method", [random_search, local_search])
def test_heuristic_gain_not_above_grid_best_on_integer_profiles(method):
    # Only for these integer profiles, where the best lie is on the grid. On random
    # non-integer profiles a heuristic can find a slightly larger off-grid gain.
    for p in PROFILES:
        for mech in (mean_mechanism, midpoint_mechanism):
            fb, _ = find_manipulations_by(brute_force, mech, p)
            fh, _ = find_manipulations_by(method, mech, p)
            best = {i: g for i, _, g in fb}
            for i, _, g in fh:
                assert g <= best[i] + 1e-9
