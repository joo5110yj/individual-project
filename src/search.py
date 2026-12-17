# Search methods for finding profitable unilateral misreports.
# Mechanism calls are counted to compare the cost of each method.
import numpy as np
from src.detector import DEFAULT_CANDIDATES, best_misreport, gain


class Counted:
    """Count mechanism evaluations to compare the search methods."""

    def __init__(self, mechanism):
        self.mechanism = mechanism
        self.calls = 0

    def __call__(self, reports):
        self.calls += 1
        return self.mechanism(reports)

# Change only agent i's report while keeping all other reports truthful.
def _gain_of_report(mech, locations, i, report, old_outcome):
    reports = list(locations)
    reports[i] = report
    return gain(locations[i], old_outcome, mech(reports))


def brute_force(mech, locations, i, candidates=DEFAULT_CANDIDATES):
    return best_misreport(mech, locations, i, candidates)


def pruned_brute_force(mech, locations, i, candidates=DEFAULT_CANDIDATES):
    """Skip reports that cannot improve the agent's outcome.

    Only valid for deterministic mechanisms whose outcome is
    non-decreasing in each agent's report.
    """
    old = mech(locations)
    t = locations[i]
    if old > t:        # outcome is to the right of me: only lower reports can help
        pool = candidates[candidates < t]
    elif old < t:      # outcome is to the left of me: only higher reports can help
        pool = candidates[candidates > t]
    else:              # already at my location: nothing can improve
        return 0.0, t
    best_gain, best_report = 0.0, t
    for c in pool:
        g = _gain_of_report(mech, locations, i, c, old)
        if g > best_gain:
            best_gain, best_report = g, c
    return best_gain, best_report


def random_search(mech, locations, i, n_samples=50, low=-50.0, high=50.0, rng=None):
    rng = rng if rng is not None else np.random.default_rng(0)
    old = mech(locations)
    best_gain, best_report = 0.0, locations[i]
    # Sample continuous reports instead of using the fixed brute-force grid.
    for c in rng.uniform(low, high, n_samples):
        g = _gain_of_report(mech, locations, i, c, old)
        if g > best_gain:
            best_gain, best_report = g, float(c)
    return best_gain, best_report


def local_search(mech, locations, i, step=1.0, min_step=0.01, low=-50.0, high=50.0, start=None):
    """Hill climbing from the true location (or from `start`); halve the step when stuck."""
    old = mech(locations)
    if start is None:
        # Truthful reporting is the starting point with zero gain.
        cur, cur_gain = locations[i], 0.0
    else:
        cur = start
        cur_gain = _gain_of_report(mech, locations, i, cur, old)
    while step >= min_step:
        best_c, best_g = None, cur_gain
        # Check both directions before choosing the better neighbouring report.
        for c in (cur - step, cur + step):
            if low <= c <= high:
                g = _gain_of_report(mech, locations, i, c, old)
                if g > best_g:
                    best_c, best_g = c, g
        # Reduce the step size when neither neighbour improves the gain.
        if best_c is None:
            step /= 2
        else:
            cur, cur_gain = best_c, best_g
    return cur_gain, cur


def find_manipulations_by(method, mechanism, locations, tol=1e-9, **kwargs):
    """Run a search method for every agent. Returns (found, mechanism_calls)."""
    counted = Counted(mechanism)
    found = []
    for i in range(len(locations)):
        g, report = method(counted, locations, i, **kwargs)
        # Ignore very small gains caused by floating-point rounding.
        if g > tol:
            found.append((i, float(report), float(g)))
    return found, counted.calls


# Use multiple starting points to escape flat regions in the gain function.
def local_search_restarts(mech, locations, i, n_starts=5, low=-50.0, high=50.0, rng=None, **kwargs):
    """Run local search from the true location and from random starts; keep the best.

    The first start is the true location, so the result is never worse than plain local search.
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    best_gain, best_report = local_search(mech, locations, i, low=low, high=high, **kwargs)
    # One start has already been used for the truthful location.
    for start in rng.uniform(low, high, n_starts - 1):
        g, r = local_search(mech, locations, i, low=low, high=high, start=float(start), **kwargs)
        if g > best_gain:
            best_gain, best_report = g, r
    return best_gain, best_report

# Explore candidate reports through selection and Gaussian mutation.
def evolutionary_search(mech, locations, i, pop_size=10, generations=10,
                        low=-50.0, high=50.0, rng=None):
    """Keep the better half of the population, refill it with mutated copies, repeat."""
    rng = rng if rng is not None else np.random.default_rng(0)
    old = mech(locations)
    population = rng.uniform(low, high, pop_size)
    # Start with larger mutations to explore the report space.
    sigma = (high - low) / 10
    # Keep truthful reporting as a fallback if no candidate gives a positive gain.
    best_gain, best_report = 0.0, locations[i]
    for generation in range(generations):
        # Use the agent's gain as the fitness of each candidate report.
        gains = np.array([_gain_of_report(mech, locations, i, c, old) for c in population])
        top = int(np.argmax(gains))
        if gains[top] > best_gain:
            best_gain, best_report = float(gains[top]), float(population[top])

        #No need to create another popultion after the final evaluation
        if generation == generations - 1:
            break
        
        # Keep the best half of the population as parents.
        parents = population[np.argsort(-gains)[: pop_size // 2]]
        picks = rng.integers(0, len(parents), pop_size - len(parents))
        # Generate new reports by adding Gaussian noise to selected parents.
        children = parents[picks] + rng.normal(0, sigma, len(picks))
        # Keep all candidate reports within the allowed search range.
        population = np.clip(np.concatenate([parents, children]), low, high)
        # Smaller mutations allow finer adjustments in later generations.
        sigma *= 0.7
    return best_gain, best_report
