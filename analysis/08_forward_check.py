"""Does the adjustment of a short record predict the person's later days better than the raw record?

For every person, the record is D successive valid days at a random starting position (200 repeats) and the
reference is all later valid days. The adjustment uses the other people only (OhioT1DM: all others; CGMacros:
the others of the same HbA1c group). Errors, coverage of the intervals and paired differences between methods
come with a t interval over people and a percentile bootstrap over people (2000 resamples; the parameters are
not refitted on a resample).

Reads: the raw data (folder DATA_RAW) and, for a printed comparison, tests/reference/random_*.csv.
Writes: results/s6_errors.csv, s6_paired.csv, s6_coverage.csv, s6_coverage_profile.csv, s6_halfwidth_days.csv
and, as a local file (person-level, not published), results/local/s6_person_w2.csv.
Run time: about 3 minutes. Seed: 20261208 (the settings are in cgm_reliability.forward_check).
"""
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from cgm_reliability import forward_check as fc
from cgm_reliability.paths import LOCAL, RESULTS, ROOT

TABLES = ["errors", "paired", "coverage", "person_w2", "coverage_profile"]  # order of fc.task output
REFERENCE = ROOT / "tests" / "reference"


def halfwidth_days(coverage):
    """Return the smallest D with a time-in-range half-width of at most 5 points, per data set and group."""
    tir = coverage[coverage["metric"] == "tir"]
    smallest = tir.groupby(["dataset", "group"]).apply(
        lambda g: g[g["half_width"] <= 5]["D"].min(), include_groups=False)
    return smallest.rename("min_D_half_width_5").reset_index()


def compare_with_reference(tables):
    """Print how many errors, coverages and paired differences agree with the stored reference tables."""
    names = ["random_forward.csv", "random_coverage.csv", "random_paired.csv"]
    if not all((REFERENCE / name).exists() for name in names):
        print("reference tables not found, comparison skipped")
        return
    keys = ["dataset", "grouped", "D"]
    e = tables["errors"].merge(pd.read_csv(REFERENCE / names[0]), on=keys + ["method", "metric"],
                               suffixes=("", "_e"))
    tolerance = np.where(e["metric"] == "w2sq", 0.06 * e["error_e"], np.maximum(0.1 * abs(e["error_e"]), 0.3))
    ok_error = (abs(e["error"] - e["error_e"]) <= tolerance) | (e["error"].isna() & e["error_e"].isna())
    c = tables["coverage"].merge(pd.read_csv(REFERENCE / names[1]), on=keys + ["group", "metric"],
                                 suffixes=("", "_e"))
    ok_coverage = ((abs(c["coverage"] - c["coverage_e"]) <= 0.05)
                   & (abs(c["half_width"] - c["half_width_e"]) <= np.maximum(0.2 * c["half_width_e"], 1.5)))
    q = tables["paired"].merge(pd.read_csv(REFERENCE / names[2]), on=keys + ["first", "second", "metric"],
                               suffixes=("", "_e"))
    holds_zero = (q["lo"] <= 0) & (q["hi"] >= 0)
    holds_zero_ref = (q["lo_e"] <= 0) & (q["hi_e"] >= 0)
    changed = (np.sign(q["diff"]) != np.sign(q["diff_e"])) | (holds_zero != holds_zero_ref)
    passed = ok_error.all() and ok_coverage.all()
    print("PASS" if passed else "FAIL",
          f"errors {int(ok_error.sum())}/{len(e)} cells, coverage {int(ok_coverage.sum())}/{len(c)} cells "
          f"within tolerance; paired differences with another sign or another zero-containing status: "
          f"{int(changed.sum())}/{len(q)}")
    cols = keys + ["method", "metric", "error", "error_e"]
    cols_c = keys + ["group", "metric", "coverage", "coverage_e", "half_width", "half_width_e"]
    print("    out of tolerance:", e[~ok_error][cols].round(2).head(5).to_dict("records"),
          c[~ok_coverage][cols_c].round(2).head(5).to_dict("records"))


def main():
    """Run all configurations, write the tables and print the comparison with the reference tables."""
    start = time.time()
    with Pool(min(11, os.cpu_count() or 1)) as pool:
        out = pool.map(fc.task, fc.JOBS)
    tables = {name: pd.concat([o[i] for o in out], ignore_index=True) for i, name in enumerate(TABLES)}
    RESULTS.mkdir(parents=True, exist_ok=True)
    LOCAL.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table["grouped"] = table["dataset"] == "cgmacros"
        table.to_csv((LOCAL if name == "person_w2" else RESULTS) / f"s6_{name}.csv", index=False)
    halfwidth_days(tables["coverage"]).to_csv(RESULTS / "s6_halfwidth_days.csv", index=False)
    compare_with_reference(tables)
    print("seconds", round(time.time() - start))


if __name__ == "__main__":
    main()
