"""Uncertainty of the habitual glucose distribution from two adjacent blocks of D successive valid days.

Question: how large is the uncertainty U(D) of the habitual glucose distribution when it is estimated from a
record of D successive valid days, how does it split into level, spread and shape, and how reliable are those
parts? Two designs are run for each data set. Design "forward" takes two adjacent blocks of D successive valid
days; its block quantities are the exact expectation over all start positions (core.blocks_exact), and the
values from 200 random start positions stay in the columns ending in _mc200. Design "random" takes two
disjoint random sets of D days (days treated as independent). Confidence limits are percentile bootstrap
limits over people (2000 resamples) for every column. Block quantities are also given within each HbA1c group
of CGMacros.

Reads: the raw CGMacros and OhioT1DM files (through cgm_reliability.core.load_days) and, for the checks,
the reference table tests/reference/random_blocks.csv.
Writes: results/s4_blocks.csv, results/s4_blocks_by_group.csv and results/s4_min_days.csv.
Prints the outcome of four checks.
With --check-only nothing is computed: the checks are run on the saved results/s4_blocks.csv (and
results/s4_min_days.csv is written again from it).
Run time: about 7 minutes on 11 processes (12 cores). Seed: 20261208.
"""
import argparse
import functools
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from cgm_reliability import core
from cgm_reliability.paths import RESULTS, ROOT

CONFIG = {"ohio": dict(Ds=[1, 2, 3, 5, 7, 10, 14], min_ref=15, grouped=False),
          "cgmacros": dict(Ds=[1, 2, 3, 4], min_ref=4, grouped=True)}
REPEATS, RESAMPLES, SEED = 200, 2000, 20261208
COLS = ["U_total", "U_level", "U_spread", "U_shape", "R_level", "R_spread", "R_shape", "sd_ref_minus_record",
        "gap_share"]
REFERENCE = ROOT / "tests" / "reference" / "random_blocks.csv"
# reference values of the independent-days ratio of the level (tolerance 0.05); at 10 and 14 days in Ohio
# the numerator has 11 people, so the denominator V(1) uses the same 11 people (all 12 would give 1.80, 2.31)
REFERENCE_RATIO_RANDOM = {("ohio", 1): .82, ("ohio", 2): .97, ("ohio", 3): 1.02, ("ohio", 5): 1.05,
                          ("ohio", 7): 1.17, ("ohio", 10): 1.72, ("ohio", 14): 2.21, ("cgmacros", 1): .70,
                          ("cgmacros", 2): .93, ("cgmacros", 3): 1.46, ("cgmacros", 4): 1.66}

load_days = functools.cache(core.load_days)  # each worker process loads a data set once


def percentile_limits(values):
    """Return the 2.5 and 97.5 percentiles of the values."""
    return np.percentile(values, [2.5, 97.5])


def task(job):
    """Return the row of the block table for one (data set, design, D): point values and bootstrap limits."""
    dataset, design, D = job
    cfg = CONFIG[dataset]
    days = load_days(dataset)
    res = {d: core.run(days, d, cfg["min_ref"], cfg["grouped"], REPEATS, SEED, design=design)
           for d in sorted({1, D})}
    r, r1 = res[D], res[1]
    position = {p: i for i, p in enumerate(r1["P"])}
    to_one_day = np.array([position[p] for p in r["P"]])
    k = len(r["P"])
    point = core.summarise(r)[2].iloc[0]
    rng = np.random.default_rng((SEED, D, design == "random", dataset == "cgmacros"))
    resamples = rng.integers(0, k, (RESAMPLES, k))
    boot = np.array([core.summarise(r, i)[2].iloc[0][COLS].to_numpy(float) for i in resamples])

    def ratio(i):
        """V(D) D / V(1) of the level for the people i; V(1) from two adjacent days of the same people."""
        return D * r["VL"][:, i].mean() / r1["VL"][:, to_one_day[i]].mean()

    ratio_boot = np.array([ratio(i) for i in resamples])
    row = dict(dataset=dataset, design=design, D=D, k=k,
               **{x: point[x] for x in COLS + ["identity_gap", "w_level", "w_spread", "w_shape"]},
               ratio_level=ratio(np.arange(k)))
    for j, x in enumerate(COLS):
        row[x + "_lo"], row[x + "_hi"] = np.nanpercentile(boot[:, j], [2.5, 97.5])
    row["ratio_level_lo"], row["ratio_level_hi"] = percentile_limits(ratio_boot)
    if design == "forward":
        add_exact_blocks(row, dataset, D, r["P"])
    return row


def add_exact_blocks(row, dataset, D, people):
    """Replace the 200-start values of a forward row by the exact expectation over all start positions."""
    # The 200-start values stay in the columns ending in _mc200. ratio_level_random is added: the ratio of the
    # level to V(1) of random single days. All ratios of the row use the same resampled people.
    cfg = CONFIG[dataset]
    days = load_days(dataset)
    exact, exact1 = core.blocks_exact(days, D, cfg["min_ref"]), core.blocks_exact(days, 1, cfg["min_ref"])
    to_one_day = np.array([exact1["P"].index(p) for p in exact["P"]])
    assert exact["P"] == people
    k = len(people)
    point = core.blocks_summary(exact).iloc[0]
    resamples = np.random.default_rng((SEED, D, 7, dataset == "cgmacros")).integers(0, k, (RESAMPLES, k))
    boot = np.array([core.blocks_summary(exact, i).iloc[0].to_numpy(float) for i in resamples])

    def ratio(i):
        """V(D) D / V(1) of the level for the people i, exact over start positions."""
        return D * exact["E_VL"][i].mean() / exact1["E_VL"][to_one_day[i]].mean()

    ratio_boot = np.array([ratio(i) for i in resamples])
    for j, x in enumerate(point.index):
        row[x + "_mc200"] = row[x]
        row[x] = point[x]
        row[x + "_lo"], row[x + "_hi"] = percentile_limits(boot[:, j])
    # V(1) of random single days is the denominator of the independent-days ratio
    random1 = core.run(days, 1, cfg["min_ref"], cfg["grouped"], REPEATS, SEED, design="random")
    to_random1 = np.array([random1["P"].index(p) for p in exact["P"]])

    def ratio_random(i):
        """V(D) D / V(1) of the level, with V(1) of random single days, for the people i."""
        return D * exact["E_VL"][i].mean() / random1["VL"][:, to_random1[i]].mean()

    ratio_random_boot = np.array([ratio_random(i) for i in resamples])
    row["ratio_level_random"] = ratio_random(np.arange(k))
    row["ratio_level_random_lo"], row["ratio_level_random_hi"] = percentile_limits(ratio_random_boot)
    row["ratio_level_mc200"] = row["ratio_level"]
    row["ratio_level"] = ratio(np.arange(k))
    row["ratio_level_lo"], row["ratio_level_hi"] = percentile_limits(ratio_boot)


def by_group():
    """Return the CGMacros block quantities within each HbA1c group (bootstrap inside the group)."""
    # The cohort-wide values include differences between the groups; these do not.
    cfg = CONFIG["cgmacros"]
    days = load_days("cgmacros")
    rows = []
    for D in cfg["Ds"]:
        exact = core.blocks_exact(days, D, cfg["min_ref"])
        group = np.array([days[p]["group"] for p in exact["P"]])
        for g in sorted(set(group)):
            members = np.where(group == g)[0]
            k = len(members)
            point = core.blocks_summary(exact, members).iloc[0]
            rng = np.random.default_rng((SEED, D, 11, k))
            boot = np.array([
                core.blocks_summary(exact, members[rng.integers(0, k, k)]).iloc[0].to_numpy(float)
                for _ in range(RESAMPLES)])
            rows.append(dict(dataset="cgmacros", D=D, group=g, k=k, **point,
                             **{x + suffix: np.percentile(boot[:, j], q) for j, x in enumerate(point.index)
                                for suffix, q in (("_lo", 2.5), ("_hi", 97.5))}))
    return pd.DataFrame(rows)


def min_days(table):
    """Return the smallest D reaching reliability 0.8 and 0.9 of level, spread, shape per set and design."""
    rows = []
    for (dataset, design), g in table.groupby(["dataset", "design"]):
        for component in ("level", "spread", "shape"):
            for threshold in (.8, .9):
                reached = g["R_" + component] >= threshold
                rows.append(dict(dataset=dataset, design=design, component=component, threshold=threshold,
                                 min_D=int(g[reached].D.min()) if reached.any() else np.nan,
                                 max_D_tried=int(g.D.max())))
    return pd.DataFrame(rows)


def within_tolerance(column, value, expected):
    """Tolerance of the comparison with the reference table: 6% for U, 0.6 mg/dL for sd, 0.08 otherwise."""
    if column.startswith("U_"):
        return abs(value - expected) <= .06 * expected
    return abs(value - expected) <= (.6 if column.startswith("sd") else .08)


def run_checks(table):
    """Print checks 1 to 4 on the block table."""
    forward = table[table.design == "forward"]
    columns = COLS + ["w_level", "w_spread", "w_shape"]
    merged = forward.iloc[:0]
    if REFERENCE.exists():
        merged = forward.merge(pd.read_csv(REFERENCE), on=["dataset", "grouped", "D"], suffixes=("", "_e"))
    if merged.empty:
        print("check 1: reference tables not found, comparison skipped")
    else:
        outside = [(r.dataset, r.D, x, round(r[x], 3), round(r[x + "_e"], 3)) for _, r in merged.iterrows()
                   for x in columns if not within_tolerance(x, r[x], r[x + "_e"])]
        print("check 1:", "PASS" if not outside else "FAIL",
              f"{len(merged)} forward rows against tests/reference/random_blocks.csv; "
              f"out of tolerance: {outside[:6]}")
    gap = table.identity_gap.abs().max()
    print("check 2:", "PASS" if gap < 1e-9 else "FAIL", "largest |U_total^2 - sum of the parts|", gap)
    independent = table[table.design == "random"]
    without_one = independent[(independent.ratio_level_lo > 1) | (independent.ratio_level_hi < 1)]
    print("check 3:", "PASS" if without_one.empty else "CHECK",
          "random design, V(D) D / V(1) of the level: intervals without 1:",
          without_one[["dataset", "D", "ratio_level", "ratio_level_lo", "ratio_level_hi"]]
          .round(2).to_dict("records"))
    outside = [(ds, D, round(v, 2), expected) for (ds, D), expected in REFERENCE_RATIO_RANDOM.items()
               for v in forward[(forward.dataset == ds) & (forward.D == D)].ratio_level_random
               if abs(v - expected) > .05]
    print("check 4:", "PASS" if not outside else "FAIL",
          "ratio_level_random against the reference values (tolerance 0.05); out:", outside)
    print("forward ratio_level_random (lo, hi):",
          {f"{r.dataset[:2]}{r.D}": (round(r.ratio_level_random, 2), round(r.ratio_level_random_lo, 2),
                                     round(r.ratio_level_random_hi, 2)) for _, r in forward.iterrows()})
    print("forward ratio_level (lo, hi):",
          {f"{r.dataset[:2]}{r.D}": (round(r.ratio_level, 2), round(r.ratio_level_lo, 2),
                                     round(r.ratio_level_hi, 2)) for _, r in forward.iterrows()})


def main():
    """Compute the block tables (or read the saved one with --check-only), run the checks, write min days."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check-only", action="store_true",
                        help="run the checks on the saved results/s4_blocks.csv")
    args = parser.parse_args()
    start = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.check_only:
        table = pd.read_csv(RESULTS / "s4_blocks.csv")
    else:
        print("seed", SEED)
        jobs = [(ds, design, D) for ds, cfg in CONFIG.items() for design in ("forward", "random")
                for D in cfg["Ds"]]
        with Pool(min(11, os.cpu_count() or 1)) as pool:
            rows = list(pool.imap_unordered(task, jobs))
        table = pd.DataFrame(rows).sort_values(["dataset", "design", "D"]).reset_index(drop=True)
        table["grouped"] = table.dataset == "cgmacros"
        table.to_csv(RESULTS / "s4_blocks.csv", index=False)
        by_group().to_csv(RESULTS / "s4_blocks_by_group.csv", index=False)
    min_days(table).to_csv(RESULTS / "s4_min_days.csv", index=False)
    run_checks(table)
    print("seconds", round(time.time() - start))


if __name__ == "__main__":
    main()
