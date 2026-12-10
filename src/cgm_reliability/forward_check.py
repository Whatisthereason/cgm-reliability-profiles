"""Settings and functions shared by the later-days check, the shuffle check and the Monte Carlo error.

The later-days check gives each person a record of D successive valid days (REP random starting positions),
takes all later valid days as the reference, and estimates the adjustment from the other people. CFG holds the
record lengths and the settings of each data set; JOBS lists the configurations (data set, D) to run.
"""
import warnings

import numpy as np
import pandas as pd

from cgm_reliability import core

CFG = {"ohio": dict(Ds=[1, 2, 3, 5, 7, 10, 14], min_ref=15, grouped=False),
       "cgmacros": dict(Ds=[1, 2, 3, 4], min_ref=4, grouped=True)}
JOBS = [(dataset, D) for dataset, c in CFG.items() for D in c["Ds"]]
REP = 200  # random starting positions per configuration
B = 2000  # bootstrap resamples of the people
SEED = 20261208
DAYS = {}  # valid days per data set, loaded once per process


def days_of(dataset):
    """Return the valid days of a data set, loading them on first use."""
    if dataset not in DAYS:
        DAYS[dataset] = core.load_days(dataset)
    return DAYS[dataset]


def run_config(dataset, D):
    """Run the forward design for one data set and record length D with the settings of CFG."""
    c = CFG[dataset]
    return core.run(days_of(dataset), D, c["min_ref"], c["grouped"], REP, SEED)


def task(job):
    """Return the tables of one configuration (dataset, D): errors, paired, coverage, per person, profile."""
    dataset, D = job
    res = run_config(dataset, D)
    forward, paired, _, coverage = core.summarise(res)
    k = len(res["P"])
    rng = np.random.default_rng((SEED, D, dataset == "cgmacros", 6))
    errors, differences = [], []
    for _ in range(B):  # bootstrap over people; the adjustment is not refitted on a resample
        forward_b, paired_b, _, _ = core.summarise(res, rng.integers(0, k, k))
        errors.append(forward_b["error"].to_numpy())
        differences.append(paired_b["diff"].to_numpy())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # methods without a distance give all-NaN columns
        forward["lo"], forward["hi"] = np.nanpercentile(errors, [2.5, 97.5], axis=0)
        paired["blo"], paired["bhi"] = np.nanpercentile(differences, [2.5, 97.5], axis=0)
        distance = np.sqrt(res["E"].mean(0)[:, :, 0])
        per_person = pd.DataFrame([
            dict(dataset=dataset, D=D, method=method, people=k, median_w2=np.nanmedian(distance[a]),
                 max_w2=np.nanmax(distance[a])) for a, method in enumerate(core.METHODS)])
    return [x.assign(dataset=dataset) for x in (forward, paired, coverage)] + [
        per_person, core.coverage_profile(res).assign(dataset=dataset)]


def shuffle(dataset, deal):
    """Deal the days to pseudo-people (D = 1, 5 repeats); return the mean level weight and the q3 gap."""
    days = days_of(dataset)
    pooled = [x for v in days.values() for x in v["days"]]
    order = np.random.default_rng((SEED, deal)).permutation(len(pooled))
    dealt, start = {}, 0
    for person, v in days.items():
        n = len(v["days"])
        dealt[person] = dict(days=[pooled[j] for j in order[start:start + n]], no=list(range(1, n + 1)),
                             group="x")
        start += n
    res = core.run(dealt, 1, CFG[dataset]["min_ref"], False, 5, deal)
    E = res["E"].mean(0)
    q3, cohort = (np.sqrt(E[core.METHODS.index(m), :, 0].mean()) for m in ("q3", "cohort"))
    return res["w"][:, :, 0].mean(), q3 - cohort
