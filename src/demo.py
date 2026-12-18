# Reproduce the worked example, manipulation rates and cost comparisons
# used in the project report.

import sys
import numpy as np
from src.mechanisms import (mean_mechanism, median_mechanism, midpoint_mechanism,
                            leftmost_mechanism, rightmost_mechanism, dictator_mechanism,
                            make_phantom_median, lrm_mechanism)
from src.detector import find_manipulations
from src.metrics import social_cost, max_cost, optimal_social_cost, optimal_max_cost, ratio
from src.experiment import manipulation_rate

RULES = {
    "mean": mean_mechanism,
    "median": median_mechanism,
    "midpoint": midpoint_mechanism,
    "leftmost": leftmost_mechanism,
    "rightmost": rightmost_mechanism,
    "dictator": dictator_mechanism,
    # Four fixed phantoms give nine values when using five agents.
    "phantom_median": make_phantom_median([2.0, 4.0, 6.0, 8.0]),
    "LRM (random)": lrm_mechanism,
}

# Compare the three original mechanisms on the worked example.
def part_a():
    print("A. Worked example: true locations 0, 0, 9")
    print(f"{'rule':16} {'honest result':>13}  manipulations found (agent, best report, gain)")
    for name in ["mean", "median", "midpoint"]:
        mech = RULES[name]
        found = find_manipulations(mech, [0, 0, 9])
        print(f"{name:16} {mech([0, 0, 9]):13.2f}  {[(i, round(r, 1), round(g, 2)) for i, r, g in found]}")


def part_b(n_profiles=200, n_agents=5, seed=0):

    # The ordinary and phantom medians require an odd number
    # of agents to retain their strategy-proof properties here.
    if n_agents < 1 or n_agents % 2 == 0:
        raise ValueError("n_agents must be a positive odd number")

    print(f"\nB. Manipulation rate: {n_profiles} random profiles, {n_agents} agents, locations in [0, 10]")
    
    print(f"{'rule':16} {'profiles with a profitable lie':>30}")
    for name, mech in RULES.items():
        # The same seed gives every rule the same random profiles.
        rate = manipulation_rate(mech, n_profiles=n_profiles, n_agents=n_agents, seed=seed)
        print(f"{name:16} {100 * rate:29.1f}%")

# Compare social and maximum costs against their optimal values.
def part_c():
    xs = [0, 1, 2, 3, 10]
    print(f"\nC. Costs on locations {xs}  (ratio = cost / optimal, 1.00 = optimal)")
    print(f"optimal social cost = {optimal_social_cost(xs):.2f}, optimal max cost = {optimal_max_cost(xs):.2f}")
    print(f"{'rule':16} {'outcome':>8} {'SC ratio':>9} {'MC ratio':>9}")
    for name in ["median", "midpoint", "leftmost", "rightmost", "mean", "LRM (random)"]:
        out = RULES[name](xs)
        # LRM returns a distribution rather than a single facility location.
        shown = f"{out:8.2f}" if not isinstance(out, list) else "  random"
        print(f"{name:16} {shown} {ratio(social_cost(out, xs), optimal_social_cost(xs)):9.2f} "
              f"{ratio(max_cost(out, xs), optimal_max_cost(xs)):9.2f}")


if __name__ == "__main__":
    part_a()
    part_b()
    part_c()
