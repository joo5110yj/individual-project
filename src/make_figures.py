# Make every figure to use in the BSPR.
# AI use: drafted by Claude (17 Dec 2026); record in AI_USE_LOG.md.

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # save to file without opening a window
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from src.compare_search import MECHANISMS, METHODS, NEEDS_RNG
from src.search import find_manipulations_by
from src.demo import RULES
from src.metrics import social_cost, max_cost, optimal_social_cost, optimal_max_cost, ratio

OUT = "figures"
plt.rcParams["font.family"] = "DejaVu Serif"   # one font for every figure


def _save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Figure 1
def architecture():
    """Module structure: one box per module (name / data / functions)."""
    fig, ax = plt.subplots(figsize=(12, 5.6))
    ax.axis("off"); ax.set_xlim(0, 26.2); ax.set_ylim(3.3, 13.2)
    LH = 0.42

    def umlbox(cx, top, w, name, data, funcs):
        x = cx - w / 2; hn = LH * 1.35; hd = LH * len(data) + 0.25; hf = LH * len(funcs) + 0.25
        y = top - hn; bot = top - hn - hd - hf
        ax.add_patch(Rectangle((x, bot), w, hn + hd + hf, fc="white", ec="black", lw=1.1, zorder=2))
        ax.add_patch(Rectangle((x, y), w, hn, fc="#ececec", ec="black", lw=1.1, zorder=2))
        ax.text(cx, y + hn / 2, name, ha="center", va="center", fontsize=11, weight="bold", zorder=3)
        ax.plot([x, x + w], [y - hd, y - hd], color="black", lw=1.1, zorder=3)
        for k, t in enumerate(data):
            ax.text(cx, y - 0.12 - LH * (k + 0.5), t, ha="center", va="center", fontsize=8.6, zorder=3)
        for k, t in enumerate(funcs):
            ax.text(x + 0.25, y - hd - 0.12 - LH * (k + 0.5), t, ha="left", va="center", fontsize=8.6, zorder=3)
        return dict(l=x, r=x + w, t=top, b=bot, cx=cx)

    def arrow(x1, y1, x2, y2, ls="-"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=1.1, ls=ls,
                                    mutation_scale=14, shrinkA=0, shrinkB=0), zorder=1)

    def label(x, y, t, ha="center"):
        ax.text(x, y, t, fontsize=8.6, style="italic", ha=ha, va="center")

    TOP = 12.4
    demo = umlbox(4.2, TOP, 6.2, "demo.py", ["RULES"],
                  ["part_a()  outcomes on (0, 0, 9)", "part_b()  manipulation rates", "part_c()  cost ratios"])
    expm = umlbox(13.1, TOP, 6.0, "experiment.py", ["n_profiles, n_agents, seed"],
                  ["manipulation_rate(f, …) → share"])
    comp = umlbox(21.9, TOP, 6.0, "compare_search.py", ["MECHANISMS, METHODS"], ["compare(n_profiles, …)"])
    fb = min(demo["b"], expm["b"], comp["b"]) - 0.35
    ax.add_patch(Rectangle((0.5, fb), 25.2, TOP + 0.45 - fb, fc="none", ec="#666", lw=1, ls="--", zorder=0))
    ax.text(0.7, TOP + 0.25, "experiment scripts", fontsize=9, style="italic", color="#444", va="center")
    arrow(demo["r"], demo["t"] - 1.0, expm["l"], demo["t"] - 1.0)
    label((demo["r"] + expm["l"]) / 2, demo["t"] - 0.7, "uses")

    CT = 7.2
    met = umlbox(3.1, CT, 5.2, "metrics.py", ["(no state)"],
                 ["social_cost(), max_cost()", "optimal_social_cost()", "optimal_max_cost()", "ratio(cost, optimal)"])
    mech = umlbox(9.9, CT, 5.4, "mechanisms.py", ["phantom positions"],
                  ["mean, median, midpoint", "leftmost, rightmost, dictator", "make_phantom_median(…)",
                   "lrm → [(p, location), …]"])
    det = umlbox(16.8, CT, 5.2, "detector.py", ["grid G: −50 … 50, step 0.1"],
                 ["distance(), gain()", "best_misreport(f, x, i, G)", "find_manipulations(f, x)"])
    srch = umlbox(23.2, CT, 4.6, "search.py", ["Counted (call count)"],
                  ["brute_force, pruned", "random, local", "local + restarts", "evolutionary",
                   "find_manipulations_by()"])
    for b in (met, mech, det, srch):
        arrow(b["cx"], fb, b["cx"], b["t"])
    label(met["cx"] + 0.15, (fb + CT) / 2, "imports", ha="left")
    y = det["t"] - 1.1
    arrow(srch["l"], y, det["r"], y); label((det["r"] + srch["l"]) / 2, y + 0.32, "uses")
    y2 = det["t"] - 2.0
    arrow(det["l"], y2, mech["r"], y2, ls="--"); label((det["l"] + mech["r"]) / 2, y2 + 0.32, "calls f")
    _save(fig, "fig_architecture.png")


# ---------------------------------------------------------------- Figure 2
def sequence():
    """UML sequence diagram for checking one profile."""
    fig, ax = plt.subplots(figsize=(10, 6.6))
    ax.axis("off"); ax.set_xlim(0, 13.7); ax.set_ylim(0, 11.4)
    names = [("caller", "(script or test)"), ("find_manipulations_by", ""),
             ("search method", "(e.g. brute_force)"), ("Counted", "(call count)"), ("mechanism f", "")]
    xs = [1.2, 4.1, 7.0, 9.7, 12.4]
    for x, (n, s) in zip(xs, names):
        w = 2.5 if n != "find_manipulations_by" else 2.8
        ax.add_patch(Rectangle((x - w / 2, 10.3), w, 0.85, fc="#ececec", ec="black", lw=1.1, zorder=2))
        ax.text(x, 10.83 if s else 10.72, n, ha="center", va="center",
                fontsize=9.5 if len(n) < 15 else 8.6, weight="bold", zorder=3)
        if s:
            ax.text(x, 10.52, s, ha="center", va="center", fontsize=8, zorder=3)
        ax.plot([x, x], [0.3, 10.3], color="#888", ls="--", lw=0.8, zorder=0)

    def msg(a, b, y, t, ret=False, tx=None):
        ax.annotate("", xy=(xs[b], y), xytext=(xs[a], y),
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=1.1, ls="--" if ret else "-",
                                    mutation_scale=12, shrinkA=0, shrinkB=0), zorder=2)
        ax.text(tx if tx else (xs[a] + xs[b]) / 2, y + 0.17, t, ha="center", va="bottom", fontsize=8.6,
                zorder=3, bbox=dict(fc="white", ec="none", pad=0.5))

    def frame(x0, y0, x1, y1, lab):
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="black", lw=1, zorder=1))
        ax.text(x0, y1, lab, fontsize=8.4, va="top", ha="left", weight="bold", zorder=3,
                bbox=dict(boxstyle="square,pad=0.3", fc="white", ec="black", lw=1))

    note = dict(fontsize=8, style="italic", va="center", zorder=3, bbox=dict(fc="white", ec="none", pad=0.5))
    msg(0, 1, 9.55, "find_manipulations_by(method, f, x)")
    frame(2.6, 1.35, 13.4, 9.15, "loop [each agent i]")
    msg(1, 2, 8.15, "method(f, x, i)")
    msg(2, 3, 7.55, "x  (honest reports)")
    msg(3, 4, 6.95, "f(x)")
    msg(4, 2, 6.35, "honest outcome", ret=True, tx=9.2)
    frame(5.9, 2.8, 13.2, 5.85, "loop [each candidate report r]")
    msg(2, 3, 4.85, "(r, x₋ᵢ)")
    msg(3, 4, 4.3, "f(r, x₋ᵢ)")
    msg(4, 2, 3.75, "new outcome", ret=True, tx=9.2)
    ax.text(7.15, 3.28, "gain = cost(honest) − cost(new), measured from the true xᵢ;\n"
                        "keep the report with the largest gain", **note)
    msg(2, 1, 2.25, "(best gain, best report)", ret=True)
    ax.text(2.75, 1.7, "keep agent i if gain > 10⁻⁹", **note)
    msg(1, 0, 0.75, "[(agent, report, gain), …]", ret=True)
    _save(fig, "fig_sequence.png")


# ---------------------------------------------------------------- Figure 3
def search_gain(n_profiles=100, n_agents=5, seed=0):
    """Gain found by each strategy as % of exhaustive search, for the manipulable rules.

    Repeats compare_search.compare() exactly: same profiles (seed), one shared search
    generator (seed + 1) used for every rule in MECHANISMS order, so the bars equal
    the gain% column that compare_search.py prints.
    """
    rng = np.random.default_rng(seed)
    profiles = [list(rng.uniform(0, 10, n_agents)) for _ in range(n_profiles)]
    search_rng = np.random.default_rng(seed + 1)
    gain = {}
    for rule, mech in MECHANISMS.items():
        res = {}
        for name, method in METHODS.items():
            kw = {"rng": search_rng} if name in NEEDS_RNG else {}
            res[name] = [find_manipulations_by(method, mech, p, **kw) for p in profiles]
        if rule in ("mean", "midpoint"):   # the other rules have no gain to compare
            gain[rule] = []
            for name in METHODS:
                ratios = [sum(g for _, _, g in f) / sum(g for _, _, g in fb)
                          for (f, _), (fb, _) in zip(res[name], res["brute"]) if fb]
                gain[rule].append(100 * np.mean(ratios))
    names = list(METHODS)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for k, (rule, colour) in enumerate([("mean", "#4a6fa5"), ("midpoint", "#c06030")]):
        bars = ax.bar(x + (k - 0.5) * 0.38, gain[rule], 0.38, label=rule, color=colour)
        ax.bar_label(bars, fmt="%.0f", fontsize=7.5, padding=2)
    ax.axhline(100, color="black", lw=0.8, ls="--")
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Gain found (% of exhaustive search)")
    ax.set_title(f"Gain found by each search strategy ({n_profiles} profiles, {n_agents} agents)", fontsize=10)
    ax.legend(loc="lower left", fontsize=8.5)
    ax.grid(axis="y", alpha=0.3)
    _save(fig, "fig_search_gain.png")


# ---------------------------------------------------------------- Figure 4
def cost_ratios(xs=(0, 1, 2, 3, 10)):
    """SC and MC ratio of each rule on one profile (1.0 = optimal)."""
    xs = list(xs)
    names = ["median", "midpoint", "leftmost", "rightmost", "mean", "LRM (random)"]
    sc = [ratio(social_cost(RULES[n](xs), xs), optimal_social_cost(xs)) for n in names]
    mc = [ratio(max_cost(RULES[n](xs), xs), optimal_max_cost(xs)) for n in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    ax.bar(x - 0.2, sc, 0.4, label="Social cost ratio", color="#4a6fa5")
    ax.bar(x + 0.2, mc, 0.4, label="Max cost ratio", color="#c06030")
    ax.axhline(1.0, color="black", lw=0.8, ls="--")  # optimal
    ax.set_xticks(x); ax.set_xticklabels([n.replace(" (random)", "") for n in names])
    ax.set_ylabel("Cost / optimal")
    ax.set_title(f"Cost ratios on profile {xs}", fontsize=10)
    ax.legend(fontsize=8.5)
    _save(fig, "fig_cost_ratios.png")


# ---------------------------------------------------------------- Figure 5
def gantt():
    """Schedule. Months are numbered from October = 10; 12.58 is 18 December."""
    tasks = [  # (task, start, end, kind)
        ("Reading, first detector (1D)", 10.0, 12.0, "done"),
        ("Rules, metrics, search strategies", 11.3, 12.6, "done"),
        ("BSPR", 12.0, 12.75, "done"),
        ("January exams (no project work)", 13.0, 13.6, "break"),
        ("Regret, normalised regret, interval search (O3, O4)", 13.6, 14.2, "plan"),
        ("Rule variants: tie-breaking, trimmed mean (O6)", 14.0, 14.6, "plan"),
        ("Sampling detector with confidence intervals (O7)", 14.3, 15.0, "plan"),
        ("One 'if time allows' objective (O8–O10)", 15.0, 15.4, "option"),
        ("Final report writing", 15.3, 16.7, "plan"),
        ("Presentation", 16.7, 16.95, "plan"),
    ]
    style = {"done": dict(color="#8fa8c8"), "plan": dict(color="#4a6fa5"),
             "break": dict(color="#bbbbbb"), "option": dict(color="white", edgecolor="#4a6fa5", hatch="///")}
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    n = len(tasks)
    for k, (t, s, e, kind) in enumerate(tasks):
        ax.barh(n - 1 - k, e - s, left=s, height=0.6, **style[kind])
    ax.set_yticks(range(n)); ax.set_yticklabels([t for t, *_ in tasks][::-1], fontsize=8)
    ax.set_xticks(range(10, 18))
    ax.set_xticklabels(["Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May"], fontsize=8)
    ax.set_xlim(10, 17); ax.grid(axis="x", alpha=0.3)
    for xline, lab in [(12.58, "BSPR"), (14.6, "Slides 4"), (15.37, "Slides 5"), (16.7, "Report")]:
        ax.axvline(xline, color="#c33", lw=0.8, ls="--")
        ax.text(xline, 1.01, lab, color="#c33", fontsize=7.5, ha="center", va="bottom",
                transform=ax.get_xaxis_transform())
    ax.set_ylim(-0.6, n - 0.4)
    _save(fig, "fig_gantt.png")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    architecture()
    sequence()
    search_gain()
    cost_ratios()
    gantt()
    print("Saved 5 figures to", OUT)
