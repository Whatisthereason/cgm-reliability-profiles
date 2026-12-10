"""Figure and table of the number of days needed for daily numbers (mean glucose, time in range).

Question: how does the reliability of the D-day mean glucose, and the half-width of the 95% interval of the
D-day time in range, change with the number of days D, and how many days give a half-width of 5 percentage
points? Dotted segments: CGMacros people have at most 10 valid days, so D > 10 extrapolates the variance
model.

Reads: results/s3_icc.csv and results/s3_rd.csv (written by 03_daily_numbers.py).
Writes: results/s3_figure.png and results/s3_days_needed.csv.
Run time: seconds. No random numbers.
"""
import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

from cgm_reliability.paths import RESULTS

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLOUR = {"CGMacros, all": "#08306b", "CGMacros, normal": "#1b9e77", "CGMacros, prediabetes": "#7570b3",
          "CGMacros, type2": "#e7298a", "Ohio": "#d95f02"}
LABEL = {"CGMacros, all": "CGMacros, all 42", "CGMacros, normal": "normal 13",
         "CGMacros, prediabetes": "prediabetes 15", "CGMacros, type2": "type 2 diabetes 14",
         "Ohio": "OhioT1DM, 12"}
# metric, column, y label, title, reference line, y limits
PANELS = (("mean", "R", "reliability of the D-day mean glucose",
           "Mean glucose: reliability is 0.80 or more from 1-2 days\nin CGMacros and from 8 days in OhioT1DM",
           .8, (.3, 1.0)),
          ("tir", "half95", "half-width of the 95% interval (percentage points)",
           "Time in range: a half-width of 5 points needs 11 days in\nCGMacros (all 42; extrapolated, "
           "records are 8-10 days)\nand 46 days in OhioT1DM (beyond the plotted range)", 5, (0, 35)))
STYLE = {"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 6, "ytick.labelsize": 6,
         "axes.spines.top": False, "axes.spines.right": False}


def make_figure(rd):
    """Draw the two panels (reliability of the mean, half-width of time in range) against D."""
    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), constrained_layout=True)
    for ax, (metric, column, ylabel, title, reference, limits) in zip(axes, PANELS):
        for pop, colour in COLOUR.items():
            d = rd[(rd["pop"] == pop) & (rd.metric == metric)]
            width = 1.0 if pop == "Ohio" else 1.2
            solid = d if pop == "Ohio" else d[d.D <= 10]
            ax.plot(solid.D, solid[column], color=colour, lw=width, label=LABEL[pop],
                    zorder=1 if pop == "Ohio" else 2)
            if pop != "Ohio":
                ax.plot(d[d.D >= 10].D, d[d.D >= 10][column], color=colour, lw=width, ls=":")
        ax.legend(frameon=False, fontsize=6, loc="lower right" if metric == "mean" else "upper right")
        ax.axhline(reference, color="grey", lw=.7, ls="--")
        ax.set_xlim(1, 14)
        ax.set_ylim(*limits)
        ax.set_xlabel("days D of independent daily values")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=7)
        ax.set_xticks([1, 2, 4, 6, 8, 10, 12, 14])
    return fig


def days_needed(icc):
    """Return, per population, the days D for which the 95% interval of the time in range has half-width 5."""
    rows = []
    for _, r in icc[icc.metric == "tir"].iterrows():
        needed = stats.t.ppf(.975, r.days - r.people) ** 2 * r.var_within / 25
        rows.append(dict(pop=r["pop"], people=r.people, mean_days_per_person=round(r.days / r.people, 1),
                         days_for_half_width_5=int(np.ceil(needed))))
    return pd.DataFrame(rows)


def main():
    """Save the figure and the table of days needed, and print the table."""
    icc = pd.read_csv(RESULTS / "s3_icc.csv")
    rd = pd.read_csv(RESULTS / "s3_rd.csv")
    fig = make_figure(rd)
    fig.savefig(RESULTS / "s3_figure.png", dpi=300)
    table = days_needed(icc)
    table.to_csv(RESULTS / "s3_days_needed.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
