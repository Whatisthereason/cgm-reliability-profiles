"""Which paired differences between methods stay significant after a Holm correction for several tests?

The p value of each paired difference comes from its t interval in results/s6_paired.csv (difference, lower
and upper limit, number of people). The Holm correction is applied in three families:
  primary      the six differences "adjusted profile minus raw record" (squared distance) at D = 1, 2, 3,
               in both data sets;
  one_day      the five differences "number read from the adjusted profile minus number adjusted alone" at
               D = 1 (time in range and time above 250 in both data sets, time below 70 in OhioT1DM);
  all_lengths  the same kind of difference at every record length, 29 in all.

Reads: results/s6_paired.csv. Writes: results/b3_holm.csv. Run time: seconds. No randomness, no seed.
"""
import numpy as np
import pandas as pd
from scipy import stats

from cgm_reliability.paths import RESULTS

# p values after Holm from an earlier calculation, used for a printed comparison (tolerance 0.001)
ALL_LENGTHS = {("cgmacros", "tar250", 1): 0.0001, ("cgmacros", "tar250", 2): 0.021,
               ("cgmacros", "tar250", 3): 0.022, ("ohio", "tir", 1): 0.033, ("cgmacros", "tir", 1): 0.070,
               ("ohio", "tar250", 1): 0.356}
PRIMARY = {("ohio", 1): 0.0000, ("ohio", 2): 0.0005, ("ohio", 3): 0.0073, ("cgmacros", 1): 0.0622,
           ("cgmacros", 2): 0.6728, ("cgmacros", 3): 0.8800}


def holm(p):
    """Return the Holm-adjusted p values of the Series p."""
    order = np.argsort(p.to_numpy())
    adjusted = np.empty(len(p))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p.iloc[i])
        adjusted[i] = min(running, 1.0)
    return adjusted


def add_p(table):
    """Add the t statistic and the two-sided p value, recovered from the t interval, to a paired table."""
    se = (table["hi"] - table["lo"]) / 2 / stats.t.ppf(0.975, table["k"] - 1)
    table["t"] = table["diff"] / se
    table["p"] = 2 * stats.t.sf(table["t"].abs(), table["k"] - 1)
    return table


def print_comparison(label, family, expected, key_columns):
    """Print PASS or FAIL for the Holm values of a family against the earlier calculation."""
    found = family.set_index(key_columns)["p_holm"]
    off = [(key, round(float(found.loc[key]), 4), value) for key, value in expected.items()
           if abs(found.loc[key] - value) > 0.001]
    print("PASS" if not off else "FAIL", label, "against the earlier calculation; out of tolerance:", off)


def main():
    """Correct the paired differences in three families, write the table and print the checks."""
    paired = pd.read_csv(RESULTS / "s6_paired.csv")
    adjusted_alone = paired[(paired["first"] == "q3") & (paired["second"] == "sep")]
    dataset, metric = adjusted_alone["dataset"], adjusted_alone["metric"]
    wanted = (((dataset == "ohio") & metric.isin(["tir", "tar250", "tbr70"]))
              | ((dataset == "cgmacros") & metric.isin(["tir", "tar250"])))
    profile = add_p(adjusted_alone[wanted].copy())
    assert len(profile) == 29, len(profile)
    all_lengths = profile.assign(family="all_lengths", p_holm=holm(profile["p"]))
    one_day = profile[profile["D"] == 1]
    assert len(one_day) == 5, len(one_day)
    one_day = one_day.assign(family="one_day", p_holm=holm(one_day["p"]))

    against_raw = paired[(paired["first"] == "q3") & (paired["second"] == "raw")
                         & (paired["metric"] == "w2sq") & (paired["D"] <= 3)].copy()
    assert len(against_raw) == 6, len(against_raw)
    against_raw = add_p(against_raw)
    primary = against_raw.assign(family="primary", p_holm=holm(against_raw["p"]))

    table = pd.concat([one_day, all_lengths, primary], ignore_index=True)
    table["reject_at_0.05"] = table["p_holm"] < 0.05
    columns = ["family", "dataset", "metric", "D", "k", "diff", "lo", "hi", "t", "p", "p_holm",
               "reject_at_0.05"]
    RESULTS.mkdir(parents=True, exist_ok=True)
    table[columns].to_csv(RESULTS / "b3_holm.csv", index=False)

    print_comparison("all-lengths Holm values", all_lengths, ALL_LENGTHS, ["dataset", "metric", "D"])
    print_comparison("primary family (six differences)", primary, PRIMARY, ["dataset", "D"])
    short = all_lengths[all_lengths["D"] <= 3].sort_values(["dataset", "metric", "D"])
    print(short[["dataset", "metric", "D", "p", "p_holm"]].round(4).head(10).to_string(index=False))
    print("one_day rejected:", int(one_day["p_holm"].lt(0.05).sum()), "of 5; all_lengths rejected:",
          int(all_lengths["p_holm"].lt(0.05).sum()), "of 29")


if __name__ == "__main__":
    main()
