"""Figure of the uncertainty U(D) of the habitual glucose distribution and of the reliability of its parts.

Question: how do the uncertainty U(D) and its parts (level, spread, shape) fall with the number of days D in a
row, and how reliable are level, spread and shape? Top row: U(D); bottom row: reliability R(D); left column
OhioT1DM, right column CGMacros. Bands are the 95% bootstrap limits over people; the dotted line is the level
of the independent-days design.

Reads: results/s4_blocks.csv (written by 05_blocks.py).
Writes: results/s4_figure.png.
Run time: seconds. No random numbers.
"""
import matplotlib
import pandas as pd

from cgm_reliability.paths import RESULTS

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLOUR = {"total": "#222222", "level": "#1f77b4", "spread": "#e08214", "shape": "#7b3294"}
STYLE = {"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 6, "ytick.labelsize": 6,
         "axes.spines.top": False, "axes.spines.right": False}
# columns, line labels, y label and y limits of the top row (U) and the bottom row (R)
ROWS = ((("U_total", "U_level", "U_spread", "U_shape"), ("total", "level (mean)", "spread (SD)", "shape"),
         "uncertainty U(D), mg/dL", (0, 30)),
        (("R_level", "R_spread", "R_shape"), ("level (mean)", "spread (SD)", "shape"), "reliability R(D)",
         (0, 1.02)))


def end_labels(ax, items, x, gap):
    """Write labels at the line ends with a minimum vertical gap and leaders; items are (text, colour, y)."""
    items = sorted(items, key=lambda t: -t[2])
    ys = []
    for _, _, y in items:
        ys.append(y if not ys else min(y, ys[-1] - gap))
    for (text, colour, y), label_y in zip(items, ys):
        ax.annotate(text, xy=(x, y), xytext=(x + .5, label_y), color=colour, fontsize=6, va="center",
                    annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=colour, lw=.4, shrinkA=0, shrinkB=0))


def titles(table):
    """Return the panel titles, with numbers read from the table, by (data set, row)."""
    def value(dataset, D, column):
        """One value of the forward design."""
        rows = table[(table.dataset == dataset) & (table.design == "forward") & (table.D == D)]
        return rows[column].iloc[0]

    return {("ohio", 0): f"Ohio: 14 days in a row still leave {value('ohio', 14, 'U_total'):.0f} mg/dL of\n"
                         "profile uncertainty (12 people; 11 from D = 10)",
            ("cgmacros", 0): f"CGMacros: one day gives {value('cgmacros', 1, 'U_total'):.0f} mg/dL, "
                             f"four days {value('cgmacros', 4, 'U_total'):.0f} mg/dL\n(42 people)",
            ("ohio", 1): f"Ohio: level reliability is {value('ohio', 14, 'R_level'):.2f} at 14 days,\n"
                         f"shape {value('ohio', 14, 'R_shape'):.2f}",
            ("cgmacros", 1): f"CGMacros: level reliability {value('cgmacros', 1, 'R_level'):.2f} at 1 day, "
                             f"spread {value('cgmacros', 2, 'R_spread'):.2f} at 2;\n"
                             f"shape {value('cgmacros', 4, 'R_shape'):.2f} at 4 days"}


def make_figure(table):
    """Draw U(D) with its parts (top) and the reliabilities (bottom) for OhioT1DM and CGMacros."""
    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.6), constrained_layout=True)
    title = titles(table)
    for j, dataset in enumerate(("ohio", "cgmacros")):
        forward = table[(table.dataset == dataset) & (table.design == "forward")]
        independent = table[(table.dataset == dataset) & (table.design == "random")]
        last_D = forward.D.max()
        extra = (last_D - 1) * .45
        for i, (columns, labels, ylabel, ylim) in enumerate(ROWS):
            ax = axes[i, j]
            items = []
            for column, label in zip(columns, labels):
                part = column.split("_")[1]
                ax.plot(forward.D, forward[column], color=COLOUR[part], lw=1.8 if part == "total" else 1.2,
                        marker="o", ms=2.5)
                ax.fill_between(forward.D, forward[column + "_lo"], forward[column + "_hi"],
                                color=COLOUR[part], alpha=.13, lw=0)
                items.append((label, COLOUR[part], forward[column].iloc[-1]))
            level_column = columns[1 if i == 0 else 0]
            ax.plot(independent.D, independent[level_column], color=COLOUR["level"], lw=1, ls=":")
            items.append(("level, independent days", COLOUR["level"], independent[level_column].iloc[-1]))
            if i == 1:
                for threshold in (.8, .9):
                    ax.hlines(threshold, 1, last_D, color="grey", lw=.6, ls="--")
            end_labels(ax, items, last_D, (ylim[1] - ylim[0]) * .06)
            ax.set_xlim(1, last_D + extra)
            ax.set_ylim(*ylim)
            ax.set_xticks(sorted(set(forward.D)))
            ax.set_xlabel("days D in a row (block of D valid days)")
            ax.set_ylabel(ylabel)
            ax.set_title(title[(dataset, i)], loc="left", fontsize=7)
    return fig


def main():
    """Read the block table and save the figure."""
    fig = make_figure(pd.read_csv(RESULTS / "s4_blocks.csv"))
    fig.savefig(RESULTS / "s4_figure.png", dpi=300)


if __name__ == "__main__":
    main()
