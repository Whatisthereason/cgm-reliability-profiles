"""Share of 24-hour blocks that fail the 90% coverage rule, and share of valid days with a zero time share.

Question: how much of the record is lost to the coverage rule in each analysed set, and can log-ratio
compositions of the five time-in-range shares be used (that needs no zero share on a valid day)? The sets are
CGMacros (42 people, Dexcom sensor; people 7, 18 and 34 left out) and OhioT1DM (12 people). Blocks with no
valid reading at all are not in the day table, so the shares are among blocks with at least one reading.

Reads: day_table_block24.csv in data/derived (written by 00_build_day_tables.py).
Writes: results/missingness.csv (one row per set).
Run time: seconds. No random numbers.
"""
import pandas as pd

from cgm_reliability.core import EXCLUDED_CGMACROS
from cgm_reliability.paths import DATA_DERIVED, RESULTS

MIN_COVERAGE = 0.9


def analysed_sets(day_table):
    """Return the day tables of the two analysed sets by name."""
    cgmacros = day_table[(day_table.dataset == "cgmacros") & (day_table.sensor == "dexcom")
                         & ~day_table.person.isin(EXCLUDED_CGMACROS)]
    ohio = day_table[day_table.dataset == "ohio"]
    return {"CGMacros (42 people, Dexcom)": cgmacros, "OhioT1DM (12 people)": ohio}


def summarise_set(name, days):
    """Return one table row: blocks failing the coverage rule and valid days with a zero time share."""
    last_block = days.groupby("person").day.transform("max") == days.day
    invalid = days.coverage < MIN_COVERAGE
    row = dict(set=name, people=days.person.nunique(), blocks_with_data=len(days),
               valid=int((~invalid).sum()), invalid=int(invalid.sum()), invalid_share=invalid.mean(),
               invalid_last_block=int((invalid & last_block).sum()),
               median_coverage_invalid=days[invalid].coverage.median(),
               share_below_0_5=float((days[invalid].coverage < .5).mean()))
    valid = days[~invalid]
    # the five time shares: below 54, 54 to 70, 70 to 180, 180 to 250, above 250 mg/dL
    shares = pd.concat([valid.tbr_lt54, valid.tbr_lt70 - valid.tbr_lt54, valid.tir_70_180,
                        valid.tar_gt180 - valid.tar_gt250, valid.tar_gt250], axis=1)
    has_zero = (shares.abs() < 1e-9).any(axis=1)
    row.update(valid_days_with_a_zero_time_share=int(has_zero.sum()),
               share_of_valid_days_with_a_zero_time_share=has_zero.mean())
    return row


def main():
    """Write the missingness table and print it."""
    day_table = pd.read_csv(DATA_DERIVED / "day_table_block24.csv")
    table = pd.DataFrame([summarise_set(name, days) for name, days in analysed_sets(day_table).items()])
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / "missingness.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
