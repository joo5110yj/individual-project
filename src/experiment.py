import numpy as np

from src.mechanisms import mean_mechanism, median_mechanism, midpoint_mechanism
from src.detector import find_manipulations

# Purpose: Share of random profiles in which at least one agent can profit
#   from misreporting under the given mechanism. Each profile is n_agents
#   true locations drawn uniformly from [0, 10]. The same seed is used for
#   every mechanism, so all rules are tested on the same profiles.
def manipulation_rate(mechanism, n_profiles=200, n_agents=5, seed=0):
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_profiles):
        profile = rng.uniform(0, 10, n_agents).tolist()
        if find_manipulations(mechanism, profile):
            count += 1
    return count / n_profiles

if __name__ == "__main__":
    for m in (mean_mechanism, median_mechanism, midpoint_mechanism):
        print(f"{m.__name__}: {100 * manipulation_rate(m):.1f}%")