"""Reliability of ordinary daily numbers (mean glucose, time in range, ...) from one-way random-person models.

Question: how much of the day-to-day variation of a daily number is variation between people, and how many
days D are needed for its D-day mean to be reliable? Daily values are treated as independent days of a
person (intraclass correlation ICC(1,1), F interval of Shrout and Fleiss). People 18 and 34 are left out
because of timestamp faults and person 7 has no valid Dexcom day; the table with people 18 and 34 put back
is s3_icc_with_18_34.csv.

Reads: day_table_block24.csv in data/derived (written by 00_build_day_tables.py) and, for the night-time
table, the raw CGMacros and OhioT1DM files.
Writes: results/s3_icc.csv, s3_rd.csv, s3_night.csv, s3_sim_coverage.csv and s3_icc_with_18_34.csv.
Prints the outcome of five checks (simulations and agreement with reference values).
Run time: about 1 minute (12 cores). Seed: 20261208.
"""
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from cgm_reliability import data
from cgm_reliability.core import EXCLUDED_CGMACROS
from cgm_reliability.paths import DATA_DERIVED, RESULTS

SEED = 20261208
MIN_COVERAGE = 0.9
METRICS = {"mean": "mean", "tir": "tir_70_180", "tar180": "tar_gt180", "tar250": "tar_gt250",
           "tbr70": "tbr_lt70"}
GROUPS = ("normal", "prediabetes", "type2")
# reference one-day reliabilities (tolerance 0.005); the three group values are compared after sorting
REFERENCE_ICC = {("CGMacros, all", "mean"): .865, ("CGMacros, all", "tir"): .855,
                 ("CGMacros, all", "tar250"): .604, ("Ohio", "mean"): .343}
REFERENCE_GROUP_ICC = [.747, .787, .803]


def anova(y, person):
    """Return (between variance, within variance, n0, F, people, values) from values and person codes."""
    k = person.max() + 1
    n = np.bincount(person)
    total = len(y)
    mean_person = np.bincount(person, y) / n
    msb = (n * (mean_person - y.mean()) ** 2).sum() / (k - 1)
    msw = ((y - mean_person[person]) ** 2).sum() / (total - k)
    n0 = (total - (n ** 2).sum() / total) / (k - 1)
    return max((msb - msw) / n0, 0.), msw, n0, (msb / msw if msw > 1e-12 else np.nan), k, total


def icc_ci(s, alpha=.05):
    """Return ICC(1,1) with the F interval of Shrout and Fleiss; n0 replaces the common number of days."""
    between, within, n0, f_value, k, total = s
    f_low = f_value / stats.f.ppf(1 - alpha / 2, k - 1, total - k)
    f_high = f_value * stats.f.ppf(1 - alpha / 2, total - k, k - 1)
    return between / (between + within), (f_low - 1) / (f_low + n0 - 1), (f_high - 1) / (f_high + n0 - 1)


def mixed(d, formula):
    """Return the ICC from a random-intercept model of the formula, fitted by REML."""
    fit = smf.mixedlm(formula, d, groups=d["person"]).fit(reml=True)
    return fit.cov_re.iloc[0, 0] / (fit.cov_re.iloc[0, 0] + fit.scale)


def pick(table, population, metric):
    """Return the row of the ICC table for a population and a metric."""
    return table[(table["pop"] == population) & (table.metric == metric)].iloc[0]


def populations(valid_days):
    """Return the valid days of CGMacros (all and by HbA1c group) and of OhioT1DM by population name."""
    cgmacros = valid_days[valid_days.dataset == "cgmacros"]
    return {"CGMacros, all": cgmacros,
            **{f"CGMacros, {g}": cgmacros[cgmacros.group == g] for g in GROUPS},
            "Ohio": valid_days[valid_days.dataset == "ohio"]}


def reliability_tables(pops):
    """Return the ICC table and the reliability by number of days D (1 to 14) per population and metric."""
    icc_rows, rd_rows = [], []
    for pop, days in pops.items():
        for metric, column in METRICS.items():
            if metric == "tbr70" and pop != "Ohio":
                continue
            d = days.assign(y=days[column])
            s = anova(d.y.to_numpy(float), pd.factorize(d.person)[0])
            if np.isnan(s[3]):
                continue
            icc, low, high = icc_ci(s)
            row = dict(pop=pop, metric=metric, people=s[4], days=s[5], n0=s[2], var_between=s[0],
                       var_within=s[1], icc=icc, lo=low, hi=high, icc_mixed=mixed(d, "y ~ 1"))
            if pop.startswith("CGMacros"):
                row["icc_mixed_day"] = mixed(d, "y ~ C(day)")
            icc_rows.append(row)
            for D in range(1, 15):
                rd_rows.append(dict(pop=pop, metric=metric, D=D, R=s[0] / (s[0] + s[1] / D),
                                    sem=np.sqrt(s[1] / D),
                                    half95=stats.t.ppf(.975, s[5] - s[4]) * np.sqrt(s[1] / D)))
    return pd.DataFrame(icc_rows), pd.DataFrame(rd_rows)


def night_table(icc):
    """Return the ICC of night-time (before 06:00) mean and time in range next to the full-day ICC."""
    rows = []
    for dataset, sensor, excluded, pop in (("cgmacros", "dexcom", EXCLUDED_CGMACROS, "CGMacros, all"),
                                           ("ohio", "ohio", (), "Ohio")):
        readings = data.load_cgmacros() if dataset == "cgmacros" else data.load_ohio()
        x, _ = data.valid_rows(readings, sensor, "calendar")
        x = x[(x.timestamp.dt.hour < 6) & ~x.person.isin(excluded)]
        nights = x.assign(tir=100. * ((x.g >= 70) & (x.g <= 180))).groupby(["person", "day"]).agg(
            n=("g", "size"), mean=("g", "mean"), tir=("tir", "mean")).reset_index()
        nights = nights[nights.n * data.minutes_per_row(sensor) >= MIN_COVERAGE * 360]
        for metric in ("mean", "tir"):
            s = anova(nights[metric].to_numpy(float), pd.factorize(nights.person)[0])
            rows.append(dict(pop=pop, metric=metric, people=s[4], nights=s[5], icc_night=icc_ci(s)[0],
                             icc_full_day=pick(icc, pop, metric).icc))
    return pd.DataFrame(rows)


def simulate(rng, k, n, rho, skew=False):
    """Simulate k people with n days each and between-person share rho (normal or skewed values)."""
    var_between = rho / (1 - rho)
    person = rng.standard_normal(k) * np.sqrt(var_between)
    noise = rng.standard_normal((k, n))
    if skew:  # the normal draws above are made in both cases so that the random stream stays the same
        person = (rng.exponential(size=k) - 1) * np.sqrt(var_between)
        noise = rng.exponential(size=(k, n)) - 1
    return person[:, None] + noise


def estimate(y):
    """Return the variance components of a (people, days) array."""
    return anova(y.ravel(), np.repeat(np.arange(len(y)), y.shape[1]))


def simulation_checks(rng, icc):
    """Run checks 1 to 4 (reference values and simulations); return the table of interval coverages."""
    one_day = {key: pick(icc, *key).icc for key in REFERENCE_ICC}
    group_icc = [pick(icc, f"CGMacros, {g}", "mean").icc for g in GROUPS]
    agree = (all(abs(one_day[key] - v) <= .005 for key, v in REFERENCE_ICC.items())
             and all(abs(a - b) <= .005 for a, b in zip(sorted(group_icc), REFERENCE_GROUP_ICC)))
    print("check 1 (one-day reliabilities agree with the reference values):", "PASS" if agree else "FAIL",
          {f"{pop} {metric}": round(float(v), 3) for (pop, metric), v in one_day.items()}, "groups",
          np.round(group_icc, 3))
    close = sum(abs(icc_ci(estimate(simulate(rng, 400, 10, .6)))[0] - .6) <= .08 for _ in range(100))
    print("check 2 (ICC of 100 simulated data sets, 400 people x 10 days, true 0.6; "
          "within 0.08 in at least 99):", "PASS" if close >= 99 else "FAIL", close, "of 100")
    normal_covers = []
    for _ in range(2000):
        _, low, high = icc_ci(estimate(simulate(rng, 12, 30, .343)))
        normal_covers.append(low <= .343 <= high)
    normal_coverage = np.mean(normal_covers)
    print("check 3 (coverage of the F interval, normal data, 12 people x 30 days, true 0.343; "
          "between 0.93 and 0.97):", "PASS" if .93 <= normal_coverage <= .97 else "FAIL",
          round(normal_coverage, 3))
    f_covers, bootstrap_covers = [], []
    for _ in range(300):
        y = simulate(rng, 12, 30, .6, True)
        _, low, high = icc_ci(estimate(y))
        f_covers.append(low <= .6 <= high)
        boot = [icc_ci(estimate(y[rng.integers(0, 12, 12)]))[0] for _ in range(500)]
        bootstrap_covers.append(np.quantile(boot, .025) <= .6 <= np.quantile(boot, .975))
    print("check 4 (information only; skewed data, 12 people x 30 days, true ICC 0.6): "
          "coverage of the F interval", round(np.mean(f_covers), 3), "percentile bootstrap",
          round(np.mean(bootstrap_covers), 3))
    return pd.DataFrame([
        dict(setting="normal daily values, 12 people x 30 days, true ICC 0.343", data_sets=2000,
             bootstrap_resamples=0, coverage_F_interval=normal_coverage,
             coverage_percentile_bootstrap=np.nan),
        dict(setting="skewed daily values, 12 people x 30 days, true ICC 0.6", data_sets=300,
             bootstrap_resamples=500, coverage_F_interval=np.mean(f_covers),
             coverage_percentile_bootstrap=np.mean(bootstrap_covers))])


def mixed_model_check(icc):
    """Check 5: the random-intercept model gives the same ICC as the one-way analysis of variance."""
    largest = (icc.icc_mixed - icc.icc).abs().max()
    print("check 5 (mixed model against analysis of variance, largest difference at most 0.02):",
          "PASS" if largest <= .02 else "FAIL", round(largest, 4),
          "| with a study-day factor (CGMacros):", round((icc.icc_mixed_day - icc.icc).abs().max(), 4))


def table_with_18_34(day_table, icc):
    """Return the ICC of CGMacros with people 18 and 34 put back (person 7 has no valid Dexcom day)."""
    dexcom = day_table[(day_table.dataset == "cgmacros") & (day_table.sensor == "dexcom")
                       & (day_table.coverage >= MIN_COVERAGE)]
    pops = {"CGMacros, all": dexcom, **{f"CGMacros, {g}": dexcom[dexcom.group == g] for g in GROUPS}}
    rows = []
    for pop, days in pops.items():
        for metric in ("mean", "tir", "tar250"):
            d = days.assign(y=days[METRICS[metric]])
            s = anova(d.y.to_numpy(float), pd.factorize(d.person)[0])
            value, low, high = icc_ci(s)
            main = pick(icc, pop, metric)
            rows.append(dict(pop=pop, metric=metric, people=s[4], days=s[5], icc_with_18_34=value, lo=low,
                             hi=high, icc_main=main.icc, people_main=main.people))
    return pd.DataFrame(rows)


def valid_days(day_table):
    """Return the valid days (coverage 0.9 or more) of the analysed CGMacros people and of OhioT1DM."""
    cgmacros = ((day_table.dataset == "cgmacros") & (day_table.sensor == "dexcom")
                & ~day_table.person.isin(EXCLUDED_CGMACROS))
    return day_table[(day_table.coverage >= MIN_COVERAGE) & (cgmacros | (day_table.dataset == "ohio"))]


def main():
    """Write the five tables of this analysis and print the checks."""
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(SEED)
    print("seed", SEED)
    RESULTS.mkdir(parents=True, exist_ok=True)
    day_table = pd.read_csv(DATA_DERIVED / "day_table_block24.csv")
    icc, rd = reliability_tables(populations(valid_days(day_table)))
    icc.to_csv(RESULTS / "s3_icc.csv", index=False)
    rd.to_csv(RESULTS / "s3_rd.csv", index=False)
    night = night_table(icc)
    night.to_csv(RESULTS / "s3_night.csv", index=False)
    simulation_checks(rng, icc).to_csv(RESULTS / "s3_sim_coverage.csv", index=False)
    mixed_model_check(icc)
    print(night.round(3).to_string(index=False))
    with_18_34 = table_with_18_34(day_table, icc)
    with_18_34.to_csv(RESULTS / "s3_icc_with_18_34.csv", index=False)
    mean_rows = with_18_34[with_18_34.metric == "mean"]
    print("people 18 and 34 put back, ICC of the mean (with, without):",
          {r["pop"][10:]: (round(r["icc_with_18_34"], 3), round(r["icc_main"], 3))
           for _, r in mean_rows.iterrows()})


if __name__ == "__main__":
    main()
