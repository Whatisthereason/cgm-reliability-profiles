"""How do the distance to later days and the coverage of the intervals depend on the number of days D?

Figure 1: root-mean-square distance to later days by D for the mean of the other people only, the raw record
and the adjusted profile. Figure 2: coverage of later-day values and half-width of the interval for time in
range by D.

Reads: results/s6_errors.csv, s6_coverage.csv and s6_coverage_profile.csv.
Writes: results/s6_figure_errors.png and results/s6_figure_intervals.png.
Run time: seconds. No randomness, no seed.
"""
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

from cgm_reliability.paths import RESULTS
from cgm_reliability.plotting import check_titles

matplotlib.use("Agg")

METHODS = {"cohort": ("#777777", "mean of other people only"), "raw": ("#e08214", "raw record"),
           "q3": ("#1f77b4", "adjusted profile")}
COLOUR = {("cgmacros", "all"): "#08306b", ("cgmacros", "normal"): "#1b9e77",
          ("cgmacros", "prediabetes"): "#7570b3", ("cgmacros", "type2"): "#e7298a",
          ("ohio", "all"): "#d95f02"}
LABEL = {("cgmacros", "all"): "CGMacros, all 42", ("cgmacros", "normal"): "normal 13",
         ("cgmacros", "prediabetes"): "prediabetes 15", ("cgmacros", "type2"): "type 2 diabetes 14",
         ("ohio", "all"): "OhioT1DM, 12"}


def end_labels(ax, items, x, gap, dx):
    """Write the labels (text, colour, y) at the right end of the lines, at least `gap` apart in y."""
    items = sorted(items, key=lambda t: -t[2])
    ys = []
    for _, _, y in items:
        ys.append(y if not ys else min(y, ys[-1] - gap))
    for (text, colour, y), y_text in zip(items, ys):
        ax.annotate(text, xy=(x, y), xytext=(x + dx, y_text), color=colour, fontsize=6, va="center",
                    annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=colour, lw=0.4, shrinkA=0, shrinkB=0))


def error_at(errors, dataset, method, D):
    """Return the root-mean-square distance of a method at record length D."""
    sel = errors[(errors["dataset"] == dataset) & (errors["method"] == method) & (errors["metric"] == "w2sq")
                 & (errors["D"] == D)]
    return sel["error"].iloc[0]


def figure_errors(errors):
    """Draw figure 1: distance to later days by D for the three estimates, one panel per data set."""
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), constrained_layout=True)
    titles = {
        "ohio": (f"Ohio: adjustment cuts the one-day error from {error_at(errors, 'ohio', 'raw', 1):.0f} to "
                 f"{error_at(errors, 'ohio', 'q3', 1):.0f} mg/dL but is\nnot shown better than the mean of "
                 f"other people alone"),
        "cgmacros": (f"CGMacros (group parameters): gain of "
                     f"{error_at(errors, 'cgmacros', 'raw', 1) - error_at(errors, 'cgmacros', 'q3', 1):.1f} "
                     f"mg/dL\nat one day, not shown from two days")}
    xlabels = {"ohio": "days D of the record (12 people; 11 from D = 10)",
               "cgmacros": "days D of the record (42 people, parameters by HbA1c group)"}
    for ax, dataset in zip(axes, ("ohio", "cgmacros")):
        ends = []
        for method, (colour, label) in METHODS.items():
            d = errors[(errors["dataset"] == dataset) & (errors["method"] == method)
                       & (errors["metric"] == "w2sq")].sort_values("D")
            ax.plot(d["D"], d["error"], color=colour, lw=1.6, marker="o", ms=2.5,
                    ls="--" if method == "raw" else "-")
            ax.fill_between(d["D"], d["lo"], d["hi"], color=colour, alpha=0.13, lw=0)
            ends.append((label, colour, d["error"].iloc[-1]))
        last_D = d["D"].max()  # the lengths are the same for the three methods
        end_labels(ax, ends, last_D, 2.2, 0.6)
        ax.set_xlim(1, last_D + (last_D - 1) * 0.5)
        ax.set_ylim(0, 40)
        ax.set_xticks(sorted(set(d["D"])))
        ax.set_xlabel(xlabels[dataset])
        ax.set_ylabel("distance to later days, mg/dL")
        ax.set_title(titles[dataset], loc="left", fontsize=7)
    check_titles(fig, [axes])
    return fig


def figure_intervals(coverage, profile):
    """Draw figure 2: coverage of the two routes (left) and half-width of the interval (right) by D."""
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), constrained_layout=True)
    all_people = profile[(profile["metric"] == "tir") & (profile["group"] == "all")]
    both = all_people[["coverage_sep", "coverage_profile"]]
    low, high = both.min().min(), both.max().max()
    for dataset in ("ohio", "cgmacros"):
        d = all_people[all_people["dataset"] == dataset].sort_values("D")
        colour = COLOUR[(dataset, "all")]
        axes[0].plot(d["D"], d["coverage_sep"], color=colour, lw=1.2, marker="o", ms=2,
                     label=f"{LABEL[(dataset, 'all')]}: number adjusted alone")
        axes[0].plot(d["D"], d["coverage_profile"], color=colour, lw=1.2, marker="s", ms=2, ls="--",
                     label=f"{LABEL[(dataset, 'all')]}: read from the adjusted profile")
    axes[0].axhline(0.95, color="grey", lw=0.7, ls="--")
    axes[0].set_ylim(0.7, 1.0)
    axes[0].set_ylabel("share of later-day values inside the 95% interval")
    axes[0].set_title(f"Intervals for time in range cover {low:.0%}-{high:.0%} of later-day values\n"
                      "(both routes, all people), below the nominal 95%", loc="left", fontsize=7)
    for (dataset, group), colour in COLOUR.items():
        d = coverage[(coverage["dataset"] == dataset) & (coverage["group"] == group)
                     & (coverage["metric"] == "tir")].sort_values("D")
        axes[1].plot(d["D"], d["half_width"], color=colour, lw=1.0 if dataset == "ohio" else 1.2, marker="o",
                     ms=2, label=LABEL[(dataset, group)], zorder=1 if dataset == "ohio" else 2)
    axes[1].axhline(5, color="grey", lw=0.7, ls="--")
    axes[1].set_ylim(0, 25)
    axes[1].set_ylabel("half-width of the interval for time in range, points")
    axes[1].set_title("A half-width of 5 points is reached only in\nthe CGMacros normal group", loc="left",
                      fontsize=7)
    for ax, location in zip(axes, ("lower right", "upper right")):
        ax.legend(frameon=False, fontsize=5.5, loc=location)
        ax.set_xlim(1, 14)
        ax.set_xticks([1, 2, 3, 4, 5, 7, 10, 14])
        ax.set_xlabel("days D of the record (successive valid days)")
    check_titles(fig, [axes])
    return fig, (low, high)


def main():
    """Read the result tables, draw the two figures and save them."""
    errors = pd.read_csv(RESULTS / "s6_errors.csv")
    coverage = pd.read_csv(RESULTS / "s6_coverage.csv")
    profile = pd.read_csv(RESULTS / "s6_coverage_profile.csv")
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 6, "ytick.labelsize": 6,
                         "axes.spines.top": False, "axes.spines.right": False})
    figure_errors(errors).savefig(RESULTS / "s6_figure_errors.png", dpi=300)
    fig, (low, high) = figure_intervals(coverage, profile)
    fig.savefig(RESULTS / "s6_figure_intervals.png", dpi=300)
    shown = coverage["group"].isin(["all", "normal", "prediabetes", "type2"])
    groups = coverage[(coverage["metric"] == "tir") & shown]
    print("range of time-in-range coverage by group:",
          groups["coverage"].agg(["min", "max"]).round(2).to_dict(),
          "| plotted lines (both routes, all people):", round(low, 3), round(high, 3))


if __name__ == "__main__":
    main()
