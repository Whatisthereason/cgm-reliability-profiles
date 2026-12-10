"""Describe the analysed CGMacros people by HbA1c group.

Question: how many people, how many women, and what age, body mass index and HbA1c do the 42 analysed
CGMacros people have, by group (normal, prediabetes, type 2 diabetes) and all together? People 7, 18 and 34
are left out as in the other analyses.

Reads: bio.csv of CGMacros in the raw data folder.
Writes: results/cohort_table.csv (one row per group and one row for all people).
Run time: seconds. No random numbers.
"""
import numpy as np
import pandas as pd

from cgm_reliability import data
from cgm_reliability.core import EXCLUDED_CGMACROS
from cgm_reliability.paths import DATA_RAW, RESULTS


def load_people():
    """Return the bio table of the analysed people with their HbA1c and HbA1c group."""
    data.require_raw_data()
    bio = pd.read_csv(DATA_RAW / "cgmacros" / "CGMacros" / "bio.csv").set_index("subject")
    bio = bio[~bio.index.isin(EXCLUDED_CGMACROS)]
    hba1c = bio["A1c PDL (Lab)"]
    bio["group"] = np.select([hba1c < 5.7, hba1c < 6.5], ["normal", "prediabetes"], "type2")
    bio["hba1c"] = hba1c
    return bio


def describe(group, people):
    """Return one table row: counts, age, body mass index and HbA1c of the people of a group."""
    return dict(group=group, people=len(people), women=int((people.Gender == "F").sum()),
                age_mean=people.Age.mean(), age_sd=people.Age.std(), age_min=people.Age.min(),
                age_max=people.Age.max(), bmi_mean=people.BMI.mean(), bmi_sd=people.BMI.std(),
                hba1c_mean=people.hba1c.mean(), hba1c_sd=people.hba1c.std())


def main():
    """Write the cohort table and print it."""
    bio = load_people()
    table = pd.DataFrame([describe(g, d) for g, d in [*bio.groupby("group"), ("all", bio)]])
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / "cohort_table.csv", index=False)
    print(table.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
