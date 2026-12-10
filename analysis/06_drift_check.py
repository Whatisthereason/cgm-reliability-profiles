"""Is the level ratio D V(D) / V(1) above 1 because of a slow drift of glucose over the days of a record?

Question: V(D) is the uncertainty variance of the level for blocks of D successive days. If days were
independent, D V(D) / V(1) would be about 1. Does removing a slow drift lower the ratio, and by how much more
than it lowers the ratio for days in random order? The valid days of each person are numbered k = 0, 1, ... in
time order.
Variants of the data:
  none        the days as they are;
  A           the shift common to all people at day position k removed (positions with at least 6 people: the
              mean of that position, minus the mean over positions, is subtracted from the values of the day);
  B           the person's own linear trend of the daily means removed;
  AB          A, then B;
  null_none   permutation null: the days of each person in random order, no change otherwise;
  null_B      permutation null with the person's linear trend removed in the new order, which is the order the
              blocks are built in. Days in random order carry no drift, so this shows how much fitting a line
              lowers the ratio for noise alone. 50 permutations; the table row is their mean, and the 2.5% and
              97.5% quantiles of the 50 ratios are its limits.
The blocks are the exact blocks of core.blocks_exact on the changed days. Ratio 1 (ratio_level): D V(D) / V(1)
with V(1) of two adjacent days of the changed days. Ratio 2 (ratio_level_random): V(1) of random single days
of the original data. In the variants A, B and AB ratio 2 divides the changed V(D) by V(1) of the unchanged
data, so it mixes two versions of the data; use ratio_level for those variants. Bootstrap over people
(2000 resamples; the same people in numerator and denominator, and the same as in 05_blocks.py).

Reads: the raw CGMacros and OhioT1DM files (through cgm_reliability.core.load_days) and results/s4_blocks.csv
(written by 05_blocks.py).
Writes: results/s4_drift.csv. Prints the outcome of two checks and the ratios at D = 4 and D = 14.
Run time: about 2 minutes on 11 processes (12 cores). Seed: 20261208.
"""
import functools
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from cgm_reliability import core
from cgm_reliability.paths import RESULTS

CONFIG = {"ohio": dict(Ds=[1, 2, 3, 5, 7, 10, 14], min_ref=15), "cgmacros": dict(Ds=[1, 2, 3, 4], min_ref=4)}
REPEATS, RESAMPLES, SEED, PERMUTATIONS = 200, 2000, 20261208, 50
# reference mean level ratios of the permutation null, computed with 20 permutations (Monte Carlo standard
# error up to about 0.09); tolerance 0.15, about two standard errors of the difference
REFERENCE_NULL = [("cgmacros", 4, "null_B", .58), ("ohio", 14, "null_B", .70),
                  ("cgmacros", 4, "null_none", .93), ("ohio", 14, "null_none", 1.08)]

load_days = functools.cache(core.load_days)  # each worker process loads a data set once


@functools.cache
def random_day_variance(dataset):
    """Return {person: V(1) of the level} for random single days of the unchanged data."""
    res = core.run(load_days(dataset), 1, CONFIG[dataset]["min_ref"], False, REPEATS, SEED, design="random")
    return dict(zip(res["P"], res["VL"].mean(0)))


def shift(days, kind, rng):
    """Return a copy of days changed as the variant `kind` says; the null variants first permute the days."""
    out = {p: dict(v, days=[x.copy() for x in v["days"]]) for p, v in days.items()}
    if kind.startswith("null"):
        for v in out.values():
            v["days"] = [v["days"][i] for i in rng.permutation(len(v["days"]))]
    if "A" in kind:
        by_position = {}
        for v in out.values():
            for k, x in enumerate(v["days"]):
                by_position.setdefault(k, []).append(x.mean())
        position_mean = {k: np.mean(a) for k, a in by_position.items() if len(a) >= 6}
        overall = np.mean(list(position_mean.values()))
        for v in out.values():
            for k, x in enumerate(v["days"]):
                if k in position_mean:
                    x -= position_mean[k] - overall
    if kind.endswith("B"):
        for v in out.values():
            k = np.arange(len(v["days"]))
            slope = np.polyfit(k, [x.mean() for x in v["days"]], 1)[0]
            for x, position in zip(v["days"], k):
                x -= slope * (position - k.mean())
    return out


def level_ratio(D, people, numerator, denominator):
    """Return D times the mean of numerator over the people divided by the mean of denominator."""
    return D * numerator[people].mean() / denominator[people].mean()


def task(job):
    """Return the table rows (one per D) of one (data set, variant, permutation number)."""
    dataset, kind, j = job
    cfg = CONFIG[dataset]
    random_one_day = random_day_variance(dataset)
    days = shift(load_days(dataset), kind, np.random.default_rng((SEED, j, dataset == "cgmacros")))
    exact1 = core.blocks_exact(days, 1, cfg["min_ref"])
    rows = []
    for D in cfg["Ds"]:
        exact = core.blocks_exact(days, D, cfg["min_ref"])
        k = len(exact["P"])
        adjacent = exact1["E_VL"][[exact1["P"].index(p) for p in exact["P"]]]
        random_days = np.array([random_one_day[p] for p in exact["P"]])
        everyone = np.arange(k)
        u_level = core.blocks_summary(exact).iloc[0]["U_level"]
        row = dict(dataset=dataset, variant=kind, D=D, k=k, U_level=u_level,
                   ratio_level=level_ratio(D, everyone, exact["E_VL"], adjacent),
                   ratio_level_random=level_ratio(D, everyone, exact["E_VL"], random_days))
        if not kind.startswith("null"):
            rng = np.random.default_rng((SEED, D, 7, dataset == "cgmacros"))
            resamples = rng.integers(0, k, (RESAMPLES, k))
            for name, denominator in (("ratio_level", adjacent), ("ratio_level_random", random_days)):
                values = [level_ratio(D, i, exact["E_VL"], denominator) for i in resamples]
                row[name + "_lo"], row[name + "_hi"] = np.percentile(values, [2.5, 97.5])
        rows.append(row)
    return rows


def average_permutations(permuted):
    """Return one row per data set, variant and D: the mean over the permutations and the quantile limits."""
    return pd.DataFrame([
        dict(dataset=ds, variant=v, D=D, k=g.k.iloc[0], U_level=g.U_level.mean(),
             ratio_level=g.ratio_level.mean(), ratio_level_random=g.ratio_level_random.mean(),
             ratio_level_lo=g.ratio_level.quantile(.025), ratio_level_hi=g.ratio_level.quantile(.975),
             ratio_level_random_lo=g.ratio_level_random.quantile(.025),
             ratio_level_random_hi=g.ratio_level_random.quantile(.975))
        for (ds, v, D), g in permuted.groupby(["dataset", "variant", "D"])])


def run_checks(table):
    """Print checks 1 and 2 and the level ratio of every variant at D = 4 and D = 14."""
    blocks = pd.read_csv(RESULTS / "s4_blocks.csv")
    blocks = blocks[blocks.design == "forward"].merge(table[table.variant == "none"], on=["dataset", "D"],
                                                      suffixes=("", "_n"))
    columns = ("ratio_level", "ratio_level_lo", "ratio_level_hi", "ratio_level_random",
               "ratio_level_random_lo", "ratio_level_random_hi")
    largest = max((blocks[c] - blocks[c + "_n"]).abs().max() for c in columns)
    print("check 1:", "PASS" if largest < 1e-9 else "FAIL",
          "variant none equals results/s4_blocks.csv (ratios and their bootstrap limits), "
          "largest absolute difference", largest)

    def level(dataset, D, variant):
        """Level ratio of one data set, D and variant."""
        row = table[(table.dataset == dataset) & (table.D == D) & (table.variant == variant)].iloc[0]
        return row.ratio_level

    outside = [(ds, D, v, round(level(ds, D, v), 2), expected) for ds, D, v, expected in REFERENCE_NULL
               if abs(level(ds, D, v) - expected) > .15]
    print("check 2:", "PASS" if not outside else "FAIL",
          "permutation null against the reference values (tolerance 0.15); out:", outside)
    print(table[table.D.isin([4, 14])].pivot_table(index=["dataset", "D"], columns="variant",
                                                   values="ratio_level").round(2).to_string())


def main():
    """Run all variants and permutations in parallel, write the drift table and run the checks."""
    print("seed", SEED)
    jobs = ([(ds, kind, 0) for ds in CONFIG for kind in ("none", "A", "B", "AB")]
            + [(ds, kind, j) for ds in CONFIG for kind in ("null_none", "null_B")
               for j in range(PERMUTATIONS)])
    with Pool(min(11, os.cpu_count() or 1)) as pool:
        # ordered results, so that the means over the permutations are summed in a fixed order
        out = [row for rows in pool.imap(task, jobs) for row in rows]
    table = pd.DataFrame(out)
    is_null = table.variant.str.startswith("null")
    table = pd.concat([table[~is_null], average_permutations(table[is_null])], ignore_index=True)
    table = table.sort_values(["dataset", "variant", "D"])
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / "s4_drift.csv", index=False)
    run_checks(table)


if __name__ == "__main__":
    main()
