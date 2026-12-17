import pytest

from src.mechanisms import mean_mechanism, median_mechanism, midpoint_mechanism
from src.detector import find_manipulations

EXAMPLE = [0, 0, 9]

# Purpose: Checks the three rules against my hand-calculated Step 2 values
#   on [0, 0, 9]: mean 3, median 0, midpoint 4.5. pytest.approx avoids
#   floating-point comparison problems.
def test_example_outcomes():
    assert mean_mechanism(EXAMPLE) == pytest.approx(3.0)
    assert median_mechanism(EXAMPLE) == pytest.approx(0.0)
    assert midpoint_mechanism(EXAMPLE) == pytest.approx(4.5)

# Purpose: The detector must find at least one profitable misreport under
#   the mean on [0, 0, 9] (known manipulable, see Step 2).
def test_mean_is_manipulable():
    assert find_manipulations(mean_mechanism, EXAMPLE) != []


# Purpose: Same check for the midpoint rule (agent at 9 gains by reporting 18).
def test_midpoint_is_manipulable():
    assert find_manipulations(midpoint_mechanism, EXAMPLE) != []


# The median rule is strategy-proof for odd numbers of agents.
# Check that the detector finds no manipulation on these test profiles.
def test_median_never_manipulated():
    profiles = [
        [0, 0, 9],
        [1, 4, 7, 2, 9],
        [3, 3, 3, 3, 3],
        [0, 10, 5, 2, 8],
        [2.5, 6.1, 9.3, 0.4, 7.7],
    ]
    for profile in profiles:
        assert find_manipulations(median_mechanism, profile) == []