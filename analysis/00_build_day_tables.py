"""Build the day-level tables from the raw CGMacros and OhioT1DM files.

Reads the 70 raw files listed in the manifest of the package (the folder DATA_RAW of cgm_reliability.paths, or
the folder named by the variable CGM_DATA_ROOT). First it checks the sha256 of every input file and stops with
the list of differing files; the option --no-hash-check prints a warning instead and goes on.
Writes six tables into data/derived/: person_audit.csv, day_table_calendar.csv, day_table_block24.csv,
day_quantiles_calendar.csv, day_quantiles_block24.csv and record_quantiles.csv.
The run takes less than 1 minute.
Nothing here is random, so there is no seed.
"""
import argparse
import sys

import numpy as np
import pandas as pd

from cgm_reliability import data, paths


def main():
    """Check the inputs, build the six tables, write them to data/derived and print control totals."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-hash-check", action="store_true",
                        help="do not stop when the sha256 of an input file differs from the manifest")
    args = parser.parse_args()
    print(f"python {sys.version.split()[0]}, numpy {np.__version__}, pandas {pd.__version__}; "
          "no randomness, no seed")
    if args.no_hash_check:
        print("WARNING: sha256 check of the input files skipped (--no-hash-check)")
    else:
        try:
            print("input files verified (sha256):", data.verify_inputs())
        except ValueError as error:
            sys.exit(f"input check failed: {error}")
    out = paths.DATA_DERIVED
    out.mkdir(parents=True, exist_ok=True)
    cg, oh = data.load_cgmacros(), data.load_ohio()
    parts = [(cg, "dexcom"), (cg, "libre_raw"), (cg, "libre_clean"), (oh, "ohio")]

    per_person = pd.concat([data.audit_table(cg, {"dexcom": "dexcom", "libre": "libre_raw"}),
                            data.audit_table(oh, {"ohio": "ohio"})], ignore_index=True)
    per_person.to_csv(out / "person_audit.csv", index=False)
    for day_def in ("calendar", "block24"):
        pd.concat([data.day_table(d, s, day_def) for d, s in parts], ignore_index=True).to_csv(
            out / f"day_table_{day_def}.csv", index=False)
        pd.concat([data.quantile_table(d, s, day_def) for d, s in parts], ignore_index=True).to_csv(
            out / f"day_quantiles_{day_def}.csv", index=False)
    pd.concat([data.quantile_table(d, s, "record") for d, s in parts], ignore_index=True).to_csv(
        out / "record_quantiles.csv", index=False)

    ing = pd.concat([cg.attrs["ingest"], oh.attrs["ingest"]])
    print("control totals: file rows", int(ing["n_rows"].sum()), "| bad timestamps",
          int(ing["n_bad_ts"].sum()), "| duplicate timestamps", int(ing["n_dup_ts"].sum()),
          "| kept rows", len(cg) + len(oh))
    print("valid minutes per sensor:", per_person.groupby("sensor")["n_valid_minutes"].sum().to_dict())
    print("libre minutes masked by the floor-run rule:", int(per_person["n_masked"].sum()),
          "| per-person rows:", len(per_person))


if __name__ == "__main__":
    main()
