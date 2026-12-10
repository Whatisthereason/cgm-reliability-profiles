"""Day-level data layer for two continuous glucose monitoring (CGM) data sets.

Data sets: CGMacros (45 people; Libre Pro and Dexcom G6 Pro, one row per minute) and OhioT1DM (12 people
with type 1 diabetes; 5-minute readings with gaps). This module only loads, cleans by fixed rules, and
tabulates. It does not analyse or interpret anything.

CGMacros glucose is NOT one reading per minute. Between native sensor readings (Libre Pro every 15 min,
Dexcom G6 Pro every 5 min) the file holds linearly interpolated values, so minute rows are not independent
readings, and every time-weighted measure on this grid (time in range, mean, quantiles) is a time-weighted
measure of a piecewise-linear curve. Time of day is real; dates are shifted per person. OhioT1DM readings
are native, not interpolated; each reading counts as 5 valid minutes in valid_minutes and coverage, while
quantiles use one value per reading.

Cleaning rules, in the order they are applied:
  Unparseable timestamps: a row with a timestamp that cannot be parsed is dropped and counted.
  Order and duplicates: rows are sorted by timestamp (stable); for a duplicate (person, timestamp) the first
     row is kept and the others are counted.
  No repair: timestamps are not repaired, values are not resampled and not interpolated beyond the file.
  Libre floor runs: libre_floor = value <= 40; libre_floor_run_min = length in rows of the run of
     consecutive floor rows whose timestamps differ by exactly 1 minute (0 where not floor); libre_clean =
     libre_raw with NaN where libre_floor_run_min >= MIN_FLOOR_RUN.
  Sensor limits: Dexcom (and Ohio) values <= 40 or >= 400 are kept and flagged (limit_flag).
  Day definitions: "calendar" (day = date, day_index = days since the person's first date over all kept
     rows, first date = 1) and "block24" (day = floor((timestamp - first valid timestamp of that person and
     sensor) / 24 h) + 1).
  Groups: from HbA1c (bio.csv): normal < 5.7 <= prediabetes < 6.5 <= type2; Ohio people are type1.

Loaders return a DataFrame sorted by (person, timestamp). Their per-person ingest counts (rows in file, bad
and duplicate timestamps, HbA1c, fasting glucose, non-NaN counts in the file before the timestamp rules) are
in df.attrs["ingest"]. Sensor columns: dexcom, libre_raw, libre_clean (CGMacros), ohio (OhioT1DM). In
CGMacros, limit_flag refers to Dexcom.

The raw files are not part of the repository; the folder is DATA_ROOT (see paths.py and data/README.md).
"""
import glob
import hashlib
import json
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

from cgm_reliability import paths

DATA_ROOT = paths.DATA_RAW
MANIFEST = Path(__file__).with_name("data_manifest.json")
MIN_FLOOR_RUN = 30
FLOOR = 40.0
LIMIT_HIGH = 400.0
QCOLS = [f"q{i:03d}" for i in range(101)]
TAUS = np.arange(101) / 100
MINUTE = pd.Timedelta(minutes=1)


def require_raw_data(root=DATA_ROOT):
    """Raise FileNotFoundError, naming the missing folder, if the raw CGMacros or OhioT1DM data are absent."""
    for folder in (Path(root) / "cgmacros" / "CGMacros", Path(root) / "OhioT1DM"):
        if not folder.is_dir():
            raise FileNotFoundError(
                f"raw data folder not found: {folder}. Put the raw data there as described in data/README.md "
                f"or set the environment variable CGM_DATA_ROOT to the folder that holds them.")


def _cgmacros_files(root=DATA_ROOT):
    """Sorted paths of the CGMacros person files."""
    return sorted(glob.glob(f"{root}/cgmacros/CGMacros/CGMacros-*/CGMacros-*.csv"))


def _ohio_files(root=DATA_ROOT):
    """Paths of the OhioT1DM files, training files first, each part sorted."""
    # training before testing, so "first" in the duplicate rule follows time order
    return (sorted(glob.glob(f"{root}/OhioT1DM/*/train/*.xml"))
            + sorted(glob.glob(f"{root}/OhioT1DM/*/test/*.xml")))


def verify_inputs(manifest=MANIFEST, root=DATA_ROOT):
    """Check the sha256 of every manifest file and that the loaders read no other file; return the count."""
    require_raw_data(root)
    files = json.loads(Path(manifest).read_text())["files"]
    differing = []
    for f in files:
        digest = hashlib.sha256((Path(root) / f["path"]).read_bytes()).hexdigest()
        if digest != f["sha256"]:
            differing.append(f["path"])
    if differing:
        raise ValueError(f"sha256 differs for {len(differing)} file(s): {differing}")
    used = {os.path.relpath(p, root) for p in _cgmacros_files(root) + _ohio_files(root)}
    used.add("cgmacros/CGMacros/bio.csv")
    listed = {f["path"] for f in files}
    if used != listed:
        raise ValueError(f"loader files differ from manifest: {sorted(used ^ listed)}")
    return len(files)


def _apply_ts_policy(df, fmt):
    """Apply the timestamp rules to a frame whose `timestamp` column holds raw strings.

    Returns the kept frame (sorted, parsed), the number of unparseable timestamps and of duplicates.
    """
    ts = pd.to_datetime(df["timestamp"], format=fmt, errors="coerce")
    n_bad = int(ts.isna().sum())
    df = df.assign(timestamp=ts)[ts.notna()].sort_values("timestamp", kind="stable")
    dup = df["timestamp"].duplicated(keep="first")
    return df[~dup].reset_index(drop=True), n_bad, int(dup.sum())


def add_libre_flags(df):
    """Add the Libre floor columns to ONE person's rows sorted by timestamp (columns timestamp, libre_raw)."""
    f = df["libre_raw"] <= FLOOR  # NaN -> False
    consecutive = df["timestamp"].diff() == MINUTE
    start = f & ~(f.shift(fill_value=False) & consecutive)
    run = f.astype(int).groupby(start.cumsum()).transform("sum").where(f, 0)
    return df.assign(libre_floor=f, libre_floor_run_min=run,
                     libre_clean=df["libre_raw"].mask(run >= MIN_FLOOR_RUN))


def _as_float(df, cols, name):
    """Fail loudly on text in a glucose column (astype raises) or on values <= 0."""
    df = df.astype({c: float for c in cols})
    for c in cols:
        assert (df[c].dropna() > 0).all(), f"{name}: column {c} has non-positive values"
    return df


def _read_cgmacros_csv(path):
    """Read one CGMacros csv; return the tidy frame without person fields and the ingest counts."""
    raw = pd.read_csv(path, usecols=["Timestamp", "Libre GL", "Dexcom GL"]).rename(
        columns={"Timestamp": "timestamp", "Libre GL": "libre_raw", "Dexcom GL": "dexcom"})
    raw = _as_float(raw, ["libre_raw", "dexcom"], path)
    df, n_bad, n_dup = _apply_ts_policy(raw, "%Y-%m-%d %H:%M:%S")
    assert len(raw) == len(df) + n_bad + n_dup, path
    df = add_libre_flags(df)
    df["limit_flag"] = (df["dexcom"] <= FLOOR) | (df["dexcom"] >= LIMIT_HIGH)
    info = dict(n_rows=len(raw), n_bad_ts=n_bad, n_dup_ts=n_dup,
                file_nonnan_libre=int(raw["libre_raw"].notna().sum()),
                file_nonnan_dexcom=int(raw["dexcom"].notna().sum()))
    return df, info


def load_cgmacros(root=DATA_ROOT):
    """Load all CGMacros people into one frame sorted by (person, timestamp); ingest counts in attrs."""
    require_raw_data(root)
    bio = pd.read_csv(f"{root}/cgmacros/CGMacros/bio.csv")
    assert len(bio) == 45 and bio["subject"].is_unique
    bio = bio.set_index("subject")
    a1c = bio["A1c PDL (Lab)"]
    assert a1c.notna().all()
    group = pd.Series(np.select([a1c < 5.7, a1c < 6.5], ["normal", "prediabetes"], "type2"), index=a1c.index)
    frames, ingest = [], []
    for path in _cgmacros_files(root):
        pid = int(re.fullmatch(r"CGMacros-(\d{3})\.csv", os.path.basename(path)).group(1))
        df, info = _read_cgmacros_csv(path)
        frames.append(df.assign(person=pid, dataset="cgmacros", group=group[pid]))
        ingest.append(dict(person=pid, hba1c=a1c[pid], fasting_glucose=bio.at[pid, "Fasting GLU - PDL (Lab)"],
                           **info))
    people = sorted(f["person"].iloc[0] for f in frames)
    assert people == sorted(bio.index), "people in folders and bio.csv differ"
    out = pd.concat(frames, ignore_index=True)[
        ["person", "dataset", "group", "timestamp", "libre_raw", "libre_floor",
         "libre_floor_run_min", "libre_clean", "dexcom", "limit_flag"]]
    out.attrs["ingest"] = pd.DataFrame(ingest)
    return out


def load_ohio(root=DATA_ROOT):
    """Load all OhioT1DM people into one frame sorted by (person, timestamp); ingest counts in attrs."""
    require_raw_data(root)
    ts, val = {}, {}
    for path in _ohio_files(root):
        top = ET.parse(path).getroot()
        assert top.tag == "patient", path
        pid = int(top.get("id"))
        assert os.path.basename(path).startswith(str(pid)), path
        gl = top.findall("glucose_level")
        assert len(gl) == 1, path
        for e in gl[0].findall("event"):
            ts.setdefault(pid, []).append(e.get("ts"))
            val.setdefault(pid, []).append(float(e.get("value")))
    assert len(ts) == 12, sorted(ts)
    frames, ingest = [], []
    for pid in sorted(ts):
        raw = _as_float(pd.DataFrame({"timestamp": ts[pid], "ohio": val[pid]}), ["ohio"], pid)
        df, n_bad, n_dup = _apply_ts_policy(raw, "%d-%m-%Y %H:%M:%S")
        assert len(raw) == len(df) + n_bad + n_dup, pid
        df["limit_flag"] = (df["ohio"] <= FLOOR) | (df["ohio"] >= LIMIT_HIGH)
        frames.append(df.assign(person=pid, dataset="ohio", group="type1"))
        ingest.append(dict(person=pid, n_rows=len(raw), n_bad_ts=n_bad, n_dup_ts=n_dup,
                           hba1c=np.nan, fasting_glucose=np.nan,
                           file_nonnan_libre=np.nan, file_nonnan_dexcom=np.nan))
    out = pd.concat(frames, ignore_index=True)[
        ["person", "dataset", "group", "timestamp", "ohio", "limit_flag"]]
    out.attrs["ingest"] = pd.DataFrame(ingest)
    return out


def minutes_per_row(sensor):
    """Minutes of valid time that one row of the sensor stands for."""
    # shortcut: Ohio is the only 5-minute sensor; a new sensor with another step needs its own entry
    return 5 if sensor == "ohio" else 1


def valid_rows(df, sensor, day_def):
    """Return the rows with a valid value of `sensor` (value in column g) and the keys of the day definition.

    day_def "calendar" and "block24" add `day` (and `day_index` for "calendar"); day_def "record" adds no day
    column (whole record per person).
    """
    x = df.loc[df[sensor].notna(), ["person", "dataset", "group", "timestamp", sensor]].rename(
        columns={sensor: "g"})
    if day_def == "calendar":
        x["day"] = x["timestamp"].dt.normalize()
        first = df.groupby("person")["timestamp"].min().dt.normalize()
        x["day_index"] = (x["day"] - x["person"].map(first)).dt.days + 1
    elif day_def == "block24":
        origin = x.groupby("person")["timestamp"].transform("min")
        x["day"] = (x["timestamp"] - origin) // pd.Timedelta(hours=24) + 1
    elif day_def != "record":
        raise ValueError(day_def)
    keys = ["dataset", "person", "group"] + [c for c in ("day", "day_index") if c in x]
    return x, keys


def day_table(df, sensor, day_def):
    """One row per person and day with at least one valid minute: coverage, mean, sd, extremes, shares."""
    x, keys = valid_rows(df, sensor, day_def)
    g = x["g"]
    x = x.assign(tir_70_180=100.0 * ((g >= 70) & (g <= 180)), tar_gt180=100.0 * (g > 180),
                 tar_gt250=100.0 * (g > 250), tbr_lt70=100.0 * (g < 70), tbr_lt54=100.0 * (g < 54))
    gb = x.groupby(keys)
    out = gb.agg(n=("g", "size"), mean=("g", "mean"), min=("g", "min"), max=("g", "max"),
                 tir_70_180=("tir_70_180", "mean"), tar_gt180=("tar_gt180", "mean"),
                 tar_gt250=("tar_gt250", "mean"), tbr_lt70=("tbr_lt70", "mean"),
                 tbr_lt54=("tbr_lt54", "mean"))
    out["sd"] = gb["g"].std(ddof=0)
    out["valid_minutes"] = out.pop("n") * minutes_per_row(sensor)
    out["coverage"] = out["valid_minutes"] / 1440
    out["cv_pct"] = 100 * out["sd"] / out["mean"]
    out = out.reset_index()
    out.insert(len(keys), "sensor", sensor)
    return out[keys + ["sensor", "valid_minutes", "coverage", "mean", "sd", "cv_pct", "min", "max",
                       "tir_70_180", "tar_gt180", "tar_gt250", "tbr_lt70", "tbr_lt54"]]


def quantile_table(df, sensor, day_def):
    """101 quantiles (tau 0, 0.01, ..., 1; numpy default) per person and day, or per person for "record"."""
    x, keys = valid_rows(df, sensor, day_def)
    rows = [(*k, len(s) * minutes_per_row(sensor), *np.quantile(s.to_numpy(), TAUS))
            for k, s in x.groupby(keys)["g"]]
    out = pd.DataFrame(rows, columns=keys + ["valid_minutes"] + QCOLS)
    out.insert(len(keys), "sensor", sensor)
    return out


def _step_min(t):
    """Steps in minutes between consecutive timestamps of a sorted Series."""
    return t.diff().dropna().dt.total_seconds() / 60


def audit_table(df, sensors):
    """One row per person and sensor. `sensors` maps the sensor name of the table to the frame column.

    Time-grid columns (first_ts ... longest_gap_h) describe the rows with a valid value of that sensor; steps
    are between consecutive such rows, in minutes. A step is nominal (1 min CGMacros, 5 min Ohio) if it is
    within 0.5 min of it. The file_* columns use all kept rows of the person's file (after the timestamp
    rules), so they are the same for both sensors of a person.
    n_limit_low counts valid values <= 40 and n_limit_high valid values >= 400 of that sensor (Libre:
    libre_raw, so n_limit_low = n_floor_minutes). Both count rows: valid minutes for CGMacros, readings for
    Ohio. Floor columns and n_masked apply to Libre only (NaN otherwise).
    """
    ingest = df.attrs["ingest"].set_index("person")
    nominal = 5 if "ohio" in sensors else 1
    rows = []
    for pid, d in df.groupby("person"):
        info = ingest.loc[pid]
        file_step = _step_min(d["timestamp"])
        for name, col in sensors.items():
            v = d[d[col].notna()]
            t = v["timestamp"]
            step = _step_min(t)
            r = dict(dataset=d["dataset"].iloc[0], person=pid, sensor=name, group=d["group"].iloc[0],
                     hba1c=info["hba1c"], fasting_glucose=info["fasting_glucose"],
                     n_rows=info["n_rows"], n_bad_ts=info["n_bad_ts"], n_dup_ts=info["n_dup_ts"],
                     n_valid_minutes=len(v) * minutes_per_row(col))
            r["valid_days_equiv"] = r["n_valid_minutes"] / 1440
            r.update(first_ts=t.min(), last_ts=t.max(), span_days=(t.max() - t.min()) / pd.Timedelta(days=1),
                     step_median_min=step.median(),
                     step_share_not_nominal=((step - nominal).abs() > 0.5).mean(),
                     n_jumps_gt_10min=int((step > 10).sum()), longest_gap_h=step.max() / 60,
                     file_n_jumps_gt_10min=int((file_step > 10).sum()),
                     file_longest_gap_h=file_step.max() / 60)
            r.update(n_floor_minutes=np.nan, floor_minutes_run_ge15=np.nan, floor_minutes_run_ge30=np.nan,
                     floor_minutes_run_ge60=np.nan, longest_floor_run_min=np.nan,
                     n_limit_low=int((v[col] <= FLOOR).sum()), n_limit_high=int((v[col] >= LIMIT_HIGH).sum()),
                     n_masked=np.nan)
            if name == "libre":
                run = d["libre_floor_run_min"]
                r.update({f"floor_minutes_run_ge{k}": int((run >= k).sum()) for k in (15, 30, 60)},
                         n_floor_minutes=int(d["libre_floor"].sum()), longest_floor_run_min=int(run.max()),
                         n_masked=int((d["libre_raw"].notna() & d["libre_clean"].isna()).sum()))
            rows.append(r)
    return pd.DataFrame(rows)
