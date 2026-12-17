# Purpose: social cost, maximum cost and approximation ratios on a line.
import numpy as np


def _expect(outcome, f):
    # A randomised outcome is a list of (probability, location): take the expected value.
    if isinstance(outcome, (list, tuple)):
        return float(sum(p * f(x) for p, x in outcome))
    return float(f(outcome))

# Social cost is the sum of all agents' distances to the facility.
def social_cost(outcome, locations):
    return _expect(outcome, lambda y: sum(abs(t - y) for t in locations))

# For randomised outcomes, take the expectation of the maximum cost,
# not the maximum of the agents' expected individual costs.
def max_cost(outcome, locations):
    return _expect(outcome, lambda y: max(abs(t - y) for t in locations))


def optimal_social_cost(locations):
    # On a line the median minimises the sum of distances.
    return social_cost(float(np.median(locations)), locations)


def optimal_max_cost(locations):
    # The midpoint of the two extremes minimises the maximum distance.
    return (max(locations) - min(locations)) / 2


# Approximation ratio on one profile: cost / optimal (1.0 = optimal).
def ratio(cost, optimal):
    # Avoid division by zero when all agents share the same location.
    if optimal == 0:
        return 1.0 if cost == 0 else float("inf")
    return cost / optimal
