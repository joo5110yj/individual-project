import numpy as np
import pytest
from src.mechanisms import (mean_mechanism, median_mechanism, midpoint_mechanism,
                            leftmost_mechanism, make_phantom_median)
from src.search import (local_search, local_search_restarts, evolutionary_search,
                        find_manipulations_by, _gain_of_report)

PROFILES = [[0, 0, 9], [1, 4, 7], [2, 3, 5, 8, 9], [0, 1, 2, 10, 10]]


# Compare restart search with plain local search using the same profiles.
def test_restarts_never_worse_than_plain_local():
    for p in PROFILES:
        for mech in (mean_mechanism, midpoint_mechanism):
            plain, _ = find_manipulations_by(local_search, mech, p)
            rs, _ = find_manipulations_by(local_search_restarts, mech, p, rng=np.random.default_rng(3))
            best_plain = {i: g for i, _, g in plain}
            best_rs = {i: g for i, _, g in rs}

            for i, g in best_plain.items():
                assert best_rs.get(i, 0.0) >= g - 1e-9

@pytest.mark.parametrize("method", [local_search_restarts, evolutionary_search])
def test_found_gain_matches_the_reported_misreport(method):
    # Recalculate the gain using the returned report to verify the search result.
    # Keep the randomised search tests reproducible.
    rng = np.random.default_rng(5)
    for p in PROFILES:
        for mech in (mean_mechanism, midpoint_mechanism):
            for i in range(len(p)):
                g, r = method(mech, p, i, rng=rng)
                if g > 0:
                    assert _gain_of_report(mech, p, i, r, mech(p)) == pytest.approx(g)


@pytest.mark.parametrize("method", [local_search_restarts, evolutionary_search])
def test_no_false_alarms_on_strategy_proof_rules(method):
    rng = np.random.default_rng(7)
    # Use known strategy-proof mechanisms to check for false positives.
    safe = [median_mechanism, leftmost_mechanism, make_phantom_median([2.0, 6.0])]
    # Use three-agent profiles to keep the ordinary and phantom medians valid.
    for p in [[0, 0, 9], [1, 4, 7], [3, 3, 3]]:
        for mech in safe:
            found, _ = find_manipulations_by(method, mech, p, rng=rng)
            assert found == []
