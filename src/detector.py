import numpy as np

# Search reports from -50 to 50 at intervals of 0.1.
# Reports may lie outside the range of the true locations.
DEFAULT_CANDIDATES = np.linspace(-50.0, 50.0, 1001)
DEFAULT_CANDIDATES = np.linspace(-50.0, 50.0, 1001)


# Randomised mechanisms return (probability, location) pairs.
# Use expected distance instead of the distance to a single outcome.
def distance(true_location, outcome):
    if isinstance(outcome, (list, tuple)):
        return sum(p * abs(true_location - x) for p, x in outcome)
    return abs(true_location - outcome)


# Purpose: Gain of an agent whose true location is true_location when the
#   outcome changes from old_outcome to new_outcome. Positive means the new
#   outcome is closer to the agent (utility = minus distance to the facility).
def gain(true_location, old_outcome, new_outcome):
    return distance(true_location, old_outcome) - distance(true_location, new_outcome)


# Purpose: For agent i, tries every candidate report while the other agents
#   stay truthful, reruns the mechanism and keeps the report with the largest
#   gain. Returns (best_gain, best_report). If no candidate helps, returns
#   (0.0, true location), i.e. honest reporting.
# The best gain is relative to the candidate grid, not all real-valued reports.
def best_misreport(mechanism, true_locations, i, candidates):
    old_outcome = mechanism(true_locations)
    t = true_locations[i]
    best_gain = 0.0
    best_report = t
    for c in candidates:
        reports = list(true_locations) # copy, so the original is untouched
        reports[i] = c
        new_outcome = mechanism(reports)
        g = gain(t, old_outcome, new_outcome)
        if g > best_gain:
            best_gain = g
            best_report = c
    return best_gain, best_report

# Purpose: Runs best_misreport for every agent and returns a list of
#   (agent index, best misreport, gain) for agents whose gain exceeds tol.
#   tol = 1e-9 avoids false positives from floating-point error.
def find_manipulations(mechanism, true_locations, candidates=DEFAULT_CANDIDATES, tol=1e-9):
    found = []
    for i in range(len(true_locations)):
        g, report = best_misreport(mechanism, true_locations, i, candidates)
        if g > tol:
            found.append((i, float(report), float(g)))
    return found
