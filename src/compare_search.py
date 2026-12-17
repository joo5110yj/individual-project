# Compare search methods using brute force as the grid-based baseline.
# Measure detection rates, missed profiles, gains and mechanism calls.

import numpy as np
from src.mechanisms import (mean_mechanism, median_mechanism, midpoint_mechanism,
                            leftmost_mechanism, rightmost_mechanism, dictator_mechanism)
from src.search import (brute_force, pruned_brute_force, random_search, local_search,
                        local_search_restarts, evolutionary_search, find_manipulations_by)

MECHANISMS = {
    "mean": mean_mechanism, "median": median_mechanism, "midpoint": midpoint_mechanism,
    "leftmost": leftmost_mechanism, "rightmost": rightmost_mechanism, "dictator": dictator_mechanism,
}
METHODS = {
    "brute": brute_force, "pruned": pruned_brute_force,
    "random": random_search, "local": local_search,
    "local+rs": local_search_restarts, "evolve": evolutionary_search,
}
# Search methods that use random sampling.
NEEDS_RNG = {"random","local+rs", "evolve"}


def compare(n_profiles=100, n_agents=5, seed=0):
    rng = np.random.default_rng(seed)
    # Reuse the same profiles across all mechanisms and search methods.
    profiles = [list(rng.uniform(0, 10, n_agents)) for _ in range(n_profiles)]
    # Separate randomness used for search from randomness used for generating profiles.
    search_rng = np.random.default_rng(seed + 1)
    print(f"{'rule':10} {'method':7} {'found%':>7} {'missed%':>8} {'gain%':>7} {'calls/profile':>14}")
    for mname, mech in MECHANISMS.items():
        results = {}
        for name, method in METHODS.items():
            kw = {"rng": search_rng} if name in NEEDS_RNG else {}
            results[name] = [find_manipulations_by(method, mech, p, **kw) for p in profiles]
        for name in METHODS:
            # Percentage of profiles where at least one profitable misreport was found.
            found = sum(1 for f, _ in results[name] if f) / n_profiles * 100
            missed = sum(1 for (f, _), (fb, _) in zip(results[name], results["brute"])
                         if fb and not f) / n_profiles * 100
            calls = np.mean([c for _, c in results[name]])
            # Calculate the gain ratio for each profile, then take the average.
            # Only include profiles where brute force finds a profitable misreport.
            ratios = [sum(g for _, _, g in f) / sum(g for _, _, g in fb)
                      for (f, _), (fb, _) in zip(results[name], results["brute"]) if fb]
            # The gain ratio is undefined if brute force finds no profitable misreports.
            # A heuristic may exceed 100% by finding a profitable report outside the grid.
            gain_pct = 100 * np.mean(ratios) if ratios else float("nan")
            print(f"{mname:10} {name:7} {found:7.1f} {missed:8.1f} {gain_pct:7.1f} {calls:14.0f}")


if __name__ == "__main__":
    compare()
