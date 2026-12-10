"""Tests of cgm_reliability.core on the real data (the folder DATA_ROOT of cgm_reliability.data, read only).

The whole module is skipped when the raw data are not found. Failure messages print table keys and group-level
numbers only, never values of single people.
"""
import functools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cgm_reliability import core, data


def raw_data_missing():
    """True if the raw data folders are not there."""
    try:
        data.require_raw_data()
    except FileNotFoundError:
        return True
    return False


pytestmark = pytest.mark.skipif(raw_data_missing(), reason="raw data not found; see data/README.md")

REFERENCE = Path(__file__).parent / "reference"
SEED = 20261208
OHIO_D = (1, 2, 3, 5, 7, 10, 14)
CFG = [('ohio', D, 15, False) for D in OHIO_D]
CFG += [('cgmacros', D, 4, g) for g in (True, False) for D in (1, 2, 3, 4)]
KEYS = {'forward': ['dataset', 'grouped', 'D', 'method', 'metric'], 'blocks': ['dataset', 'grouped', 'D'],
        'coverage': ['dataset', 'grouped', 'D', 'group', 'metric']}
PKEYS = ['dataset', 'grouped', 'D', 'group', 'metric']
TOL = (1e-9, 1e-9)


@functools.lru_cache(maxsize=None)
def days_of(dataset, min_coverage=0.90):
    """load_days, one load per (dataset, min_coverage) for the whole module."""
    return core.load_days(dataset, min_coverage)


def count(dataset, min_coverage=0.90):
    """Return (number of valid days, number of people) of load_days."""
    d = days_of(dataset, min_coverage)
    return sum(len(v['days']) for v in d.values()), len(d)


@pytest.fixture(scope='module')
def profile_table():
    """coverage_profile of the fixed configurations in fixed_profile_coverage.csv, compared with that file."""
    t = pd.concat([core.coverage_profile(core.run(days_of(ds), D, mr, g, 1, 0, fixed=True)).assign(dataset=ds)
                   for ds, D, mr, g in CFG if ds == 'ohio' or g], ignore_index=True)
    path = REFERENCE / 'fixed_profile_coverage.csv'
    return t, core.compare(t, path, PKEYS, TOL), len(pd.read_csv(path))


def differ(out, cols):
    """Count the rows of a compare result that differ in cols or exist on one side only; keys printed."""
    bad = (out['_merge'] != 'both').to_numpy()
    for c in cols:
        bad |= ~np.isclose(out[c], out[c + '_exp'], rtol=TOL[0], atol=TOL[1], equal_nan=True)
    shown = out[bad][PKEYS + ['_merge']].head().to_string() if bad.any() else ''
    return int(bad.sum()), shown


def reference_values_off(t, want):
    """Count the reference values (dataset, D, group, metric, column, value) that t does not match to 1e-6."""
    off = 0
    for ds, D, g, m, c, v in want:
        row = t[(t.dataset == ds) & (t.D == D) & (t.group == g) & (t.metric == m)]
        off += abs(float(row[c].iloc[0]) - v) > 1e-6
    return int(off)


def test_fixed_runs_reproduce_reference_tables():
    """The deterministic runs (first D days, one repeat) reproduce the three fixed_*.csv reference tables."""
    parts = {'forward': [], 'blocks': [], 'coverage': []}
    ks = {}
    for ds, D, mr, g in CFG:
        f, _, b, c = core.summarise(core.run(days_of(ds), D, mr, g, 1, 0, fixed=True))
        for name, t in (('forward', f), ('blocks', b), ('coverage', c)):
            parts[name].append(t.assign(dataset=ds))
        ks[ds, D] = int(b['k'].iloc[0])
    # self-test on the reference file itself: compare must flag the changed row and the omitted row
    blocks_file = REFERENCE / 'fixed_blocks.csv'
    e = pd.read_csv(blocks_file)
    e.loc[0, 'U_total'] *= 1 + 1e-7
    flagged = len(core.compare(e.drop(index=1), blocks_file, KEYS['blocks'], TOL))
    rows = {}
    bad = 0
    for name, tabs in parts.items():
        t = pd.concat(tabs, ignore_index=True)
        out = core.compare(t, REFERENCE / f'fixed_{name}.csv', KEYS[name], TOL)
        rows[name] = len(t)
        bad += len(out)
        if len(out):
            print(out[KEYS[name] + ['_merge']].head().to_string())  # keys only: no OhioT1DM values
    ohio_k = [ks['ohio', D] for D in OHIO_D]
    k_ok = all(ks['ohio', D] == (12 if D <= 7 else 11) for D in OHIO_D) and all(
        ks['cgmacros', D] == 42 for D in (1, 2, 3, 4))
    detail = (f"compare self-test flagged {flagged} of 2 planted differences; {len(CFG)} configurations, "
              f"rows compared {rows}, out of tolerance {bad}; eligible people as required: {k_ok} "
              f"(ohio {ohio_k}, cgmacros 42)")
    assert flagged == 2, detail
    assert bad == 0, detail
    assert k_ok, detail


def test_load_days_counts():
    """Valid days and people: CGMacros 409 and 42, Ohio 454 and 12 at coverage 0.90, 572 Ohio days at 0.70."""
    got = {'cgmacros 0.90': count('cgmacros'), 'ohio 0.90': count('ohio'), 'ohio 0.70': count('ohio', 0.70)}
    assert got['cgmacros 0.90'] == (409, 42), f'(days, people) {got}'
    assert got['ohio 0.90'] == (454, 12), f'(days, people) {got}'
    assert got['ohio 0.70'][0] == 572, f'(days, people) {got}'


def test_exact_block_term_equals_mean_of_random_starts():
    """Ohio, D 1: the exact U_total is within 0.2 of the mean over 20 runs with 200 random starts each."""
    d = days_of('ohio')
    seeds = range(20)
    exact = core.blocks_summary(core.blocks_exact(d, 1, 15)).iloc[0]['U_total']
    mc = np.array([core.summarise(core.run(d, 1, 15, False, 200, s))[2]['U_total'].iloc[0] for s in seeds])
    assert abs(exact - mc.mean()) <= .2, (
        f'ohio D 1, min_ref 15: exact U_total {exact:.3f}; mean of {len(mc)} runs '
        f'(seeds {seeds[0]}..{seeds[-1]}, R 200) {mc.mean():.3f}, run to run sd {mc.std(ddof=1):.3f}, '
        f'range {mc.min():.2f}..{mc.max():.2f}')


def test_exact_block_values_on_ohio_match_reference_values():
    """Ohio exact block quantities: U_total and U_level at D 1, and the level ratio at D 5, 7 and 14."""
    d = days_of('ohio')
    ex = {D: core.blocks_exact(d, D, 15) for D in (1, 5, 7, 14)}
    s1 = core.blocks_summary(ex[1]).iloc[0]

    def level_variance(D, idx=None):
        """V_level of the exact blocks at D for the people idx."""
        return core.blocks_summary(ex[D], idx).iloc[0]['U_level'] ** 2

    # V_level(1) over the people eligible at D
    ratio = {D: D * level_variance(D) / level_variance(1, [ex[1]['P'].index(p) for p in ex[D]['P']])
             for D in (5, 7, 14)}
    want = {5: 1.280, 7: 1.421, 14: 2.721}
    detail = (f"ohio D 1: U_total {s1['U_total']:.3f} (27.10), U_level {s1['U_level']:.3f} (20.95); "
              f"people eligible at D 1, 5, 7, 14: {[len(ex[D]['P']) for D in ex]}; "
              f"level ratio at D 5, 7, 14: {', '.join(f'{ratio[D]:.3f} ({want[D]})' for D in want)}")
    assert abs(s1['U_total'] - 27.10) <= .01, detail
    assert abs(s1['U_level'] - 20.95) <= .01, detail
    assert all(abs(ratio[D] - want[D]) <= .005 for D in want), detail


def test_profile_coverage_equals_reference_tables(profile_table):
    """coverage_sep and coverage_profile equal the reference table; spot values; 16 tir rows move."""
    t, out, n_exp = profile_table
    bad, shown = differ(out, ['coverage_sep', 'coverage_profile'])
    moved = t[(t.coverage_sep - t.coverage_profile).abs() > 1e-12]
    off = reference_values_off(t, [
        ('cgmacros', 1, 'normal', 'mean', 'coverage_profile', .769231),
        ('cgmacros', 1, 'normal', 'tir', 'coverage_profile', .923077),
        ('cgmacros', 1, 'normal', 'mean', 'coverage_sep', .769231),
        ('cgmacros', 1, 'normal', 'tir', 'coverage_sep', .846154),
        ('ohio', 3, 'all', 'mean', 'coverage_profile', .75),
        ('ohio', 3, 'all', 'tir', 'coverage_profile', .75),
        ('ohio', 3, 'all', 'mean', 'coverage_sep', .75),
        ('ohio', 3, 'all', 'tir', 'coverage_sep', .833333)])
    detail = (f"{len(t)} rows compared (reference file {n_exp}), differing in coverage_sep or "
              f"coverage_profile {bad}; reference values off {off} of 8; profile coverage differs from "
              f"sep coverage in {len(moved)} rows, metrics {sorted(set(moved.metric))}\n{shown}")
    assert len(t) == n_exp == 60, detail
    assert bad == 0, detail
    assert off == 0, detail
    assert len(moved) == 16 and set(moved.metric) == {'tir'}, detail


def test_centre_difference_and_half_width_equal_reference_tables(profile_table):
    """mean_abs_centre_diff and half_width equal the reference table; two spot values."""
    t, out, n_exp = profile_table
    bad, shown = differ(out, ['mean_abs_centre_diff', 'half_width'])
    off = reference_values_off(t, [('cgmacros', 1, 'normal', 'mean', 'mean_abs_centre_diff', .013933),
                                   ('cgmacros', 1, 'normal', 'tir', 'mean_abs_centre_diff', 1.184836)])
    detail = (f"{len(t)} rows compared, differing in mean_abs_centre_diff or half_width {bad}; "
              f"reference values off {off} of 2\n{shown}")
    assert len(t) == n_exp == 60, detail
    assert bad == 0, detail
    assert off == 0, detail


# Sums over all rows of a column of the tables for run(days, D, min_ref, grouped, 5, SEED).
RUN_REFERENCE = {
    ('ohio', 3, 15, False): dict(people=12, days=454, k=12, forward_rows=42, error=361.950673883,
                                 diff=-283.700626423, U_total=18.530129749, coverage=3.500000000,
                                 coverage_profile=3.533333333),
    ('cgmacros', 2, 4, True): dict(people=42, days=409, k=42, forward_rows=42, error=244.905629491,
                                   diff=-511.116589613, U_total=10.219470024, coverage=7.019633700,
                                   coverage_profile=7.059926740),
}


def test_run_reproduces_reference_values():
    """Random-start runs with 5 repeats on both data sets give the reference counts and sums to 1e-6."""
    for config, reference in RUN_REFERENCE.items():
        ds, D, min_ref, grouped = config
        days = days_of(ds)
        res = core.run(days, D, min_ref, grouped, 5, SEED)
        forward, paired, blocks, coverage = core.summarise(res)
        got = dict(people=len(days), days=sum(len(v['days']) for v in days.values()), k=len(res['P']),
                   forward_rows=len(forward), error=forward['error'].sum(), diff=paired['diff'].sum(),
                   U_total=blocks['U_total'].iloc[0], coverage=coverage['coverage'].sum(),
                   coverage_profile=core.coverage_profile(res)['coverage_profile'].sum())
        for name, want in reference.items():
            assert abs(got[name] - want) <= 1e-6, f'{config} {name}: got {got[name]!r}, reference {want!r}'


def test_verify_inputs_detects_a_changed_file(tmp_path):
    """The real manifest verifies 70 files; one changed sha256 raises ValueError naming the file."""
    assert data.verify_inputs() == 70
    manifest = json.loads(Path(data.MANIFEST).read_text())
    last = manifest['files'][-1]
    last['sha256'] = ('0' if last['sha256'][0] != '0' else '1') + last['sha256'][1:]
    changed = tmp_path / 'manifest.json'
    changed.write_text(json.dumps(manifest))
    with pytest.raises(ValueError) as info:
        data.verify_inputs(manifest=changed)
    assert last['path'] in str(info.value), str(info.value)
