import numpy as np


def mean_mechanism(reports):
    return float(np.mean(reports))


# For an even number of reports, numpy averages the two middle values.
# This version of the median is only guaranteed to be strategy-proof for odd n.
def median_mechanism(reports):
    return float(np.median(reports))


# The midpoint minimises the maximum distance to any reported location.
def midpoint_mechanism(reports):
    return float((min(reports) + max(reports)) / 2)


# --- NEW: strategy-proof rules used as validation targets (expected 0% manipulation) ---
# Purpose: leftmost, rightmost and dictator rules; each is strategy-proof on a line.

def leftmost_mechanism(reports):
    return float(min(reports))


def rightmost_mechanism(reports):
    return float(max(reports))


def dictator_mechanism(reports):
    # Agent 0 decides; everyone else is ignored.
    return float(reports[0])


# Purpose: median of the reports together with fixed "phantom" values.

def make_phantom_median(phantoms):
    """Return a mechanism: median of (reports + phantoms).

    Needs len(reports) + len(phantoms) to be odd, otherwise the median would
    average two values and could be manipulated.
    """
    phantoms = list(phantoms)

    def mechanism(reports):
        values = list(reports) + phantoms
        if len(values) % 2 == 0:
            raise ValueError("reports + phantoms must be an odd number of values")
        return float(np.median(values))

    return mechanism

# Return the full outcome distribution rather than sampling a location.
# This allows the detector to calculate exact expected costs.
def lrm_mechanism(reports):
    lt, rt = min(reports), max(reports)
    return [(0.25, float(lt)), (0.25, float(rt)), (0.5, float((lt + rt) / 2))]
