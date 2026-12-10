"""Tests of cgm_reliability.core and of forward_check.shuffle on synthetic data (no raw data files needed)."""
import itertools

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from cgm_reliability import core, data, forward_check

SEED = 20261208


def grid(rng, n=None):
    """Sorted glucose-like grid(s), shape (K,) or (n, K)."""
    return np.sort(rng.lognormal(4.9, .3, core.K if n is None else (n, core.K)), axis=-1)


def planted(between_sd, rng, n=5000):
    """Two blocks of n people: a person value (sd between_sd) plus independent noise of sd 10 per block."""
    person = rng.normal(0, between_sd, n)
    return person + rng.normal(0, 10, n), person + rng.normal(0, 10, n)


def synthetic_days(rng, people=8, n=14):
    """People 1..people with n valid days of 30 values each; two groups."""
    out = {}
    for p in range(1, people + 1):
        out[p] = {'days': [rng.lognormal(4.9 + .2 * p % 3, .3, 30) for _ in range(n)],
                  'no': list(range(1, n + 1)), 'group': 'ab'[p > people // 2]}
    return out


def ragged(rng, ns, size=30):
    """People 1..len(ns) with ns[i] valid days of `size` values; level, spread and skew differ by person."""
    out = {}
    for p, n in enumerate(ns, 1):
        out[p] = {'days': [rng.lognormal(4.5 + .3 * p, .15 + .1 * p, size) for _ in range(n)],
                  'no': list(range(1, n + 1)), 'group': 'a'}
    return out


def small_fixed_run(seed=SEED):
    """6 people, D 2, min_ref 4, deterministic windows, 1 repeat, not grouped."""
    d = ragged(np.random.default_rng(seed), (8, 9, 10, 11, 12, 12))
    return d, core.run(d, 2, 4, False, 1, 0, fixed=True)


def rederive(d, D, min_ref):
    """Recompute, in a plain loop that does not use run, the numbers (mean, time in range) of each person.

    Returns the numbers read from the adjusted profile (prof), from the number adjusted alone (sep), of the
    later days (sref) and the half-width h.
    """
    P = sorted(d)
    k = len(P)
    W = {c: [] for c in 'TRAB'}
    L = []
    for p in P:
        ix = core.windows(len(d[p]['days']), D, min_ref, None, 'forward', True)
        L.append(len(ix[1]))
        for c, a in zip('TRAB', ix):
            W[c].append(np.concatenate([d[p]['days'][i] for i in a]))
    S = {c: np.array([[v.mean(), 100 * np.mean((v >= 70) & (v <= 180))] for v in W[c]]) for c in W}
    C = {c: core.split(np.array([core.qgrid(v) for v in W[c]])) for c in W}
    out = {c: [] for c in ('prof', 'sep', 'sref', 'h')}
    for i in range(k):
        o = [j for j in range(k) if j != i]
        par = [core.vc(S['A'][o][:, a], S['B'][o][:, a]) for a in range(2)]
        muD = tuple(x[o].mean(0) for x in C['T'])
        muL = tuple(x[o].mean(0) for x in C['R'])
        weights = [core.vc(a[o], b[o])[2] for a, b in zip(C['A'], C['B'])]
        q = core.q3(tuple(x[i] for x in C['T']), weights, muD, muL)
        sep = S['R'][o].mean(0) + np.array([x[2] for x in par]) * (S['T'][i] - S['T'][o].mean(0))
        sep[1] = np.clip(sep[1], 0, 100)
        tq = stats.t.ppf(.975, len(o) - 1)
        out['prof'].append(core.scal_q(q)[[0, 2]])
        out['sep'].append(sep)
        out['sref'].append(S['R'][i])
        out['h'].append([tq * np.sqrt(x[2] * x[1] + x[1] * D / L[i]) for x in par])
    return {c: np.array(v) for c, v in out.items()}


def test_variance_divides_by_n_minus_1():
    """The between-person variance equals the sample covariance (divisor n - 1) for shapes (n,) and (n, 1)."""
    rng = np.random.default_rng(SEED)
    err = []
    for _ in range(11):
        n = int(rng.integers(5, 60))
        a = rng.normal(100, 20, n)
        b = a + rng.normal(0, 10, n)  # positive covariance, so the floor at 0 does not act
        want = np.cov(a, b, ddof=1)[0, 1]
        assert want > 0
        err += [abs(core.vc(a, b)[0] - want), abs(core.vc(a[:, None], b[:, None])[0] - want)]
    assert max(err) <= 1e-12, (f'11 pairs, shapes (n,) and (n,1), '
                               f'max abs diff to np.cov(ddof=1) {max(err):.2e}')


def test_planted_between_person_and_error_variance_are_recovered():
    """5000 people with between-person variance 100 and error variance 100: both estimates within 100 +-10."""
    rng = np.random.default_rng(SEED)
    r = np.array([core.vc(*planted(10, rng))[:2] for _ in range(100)])
    ok = (np.abs(r - 100) <= 10).all(1)
    assert ok.sum() >= 99, (f'{ok.sum()} of 100 datasets with both estimates within 100 +-10; '
                            f'between {r[:, 0].min():.1f}..{r[:, 0].max():.1f}, '
                            f'v {r[:, 1].min():.1f}..{r[:, 1].max():.1f}')


def test_weight_is_near_zero_without_between_person_differences():
    """With two independent blocks and no person effect the weight is at most 0.05 in 99 of 100 datasets."""
    rng = np.random.default_rng(SEED)
    w = np.array([core.vc(*planted(0, rng))[2] for _ in range(100)])
    assert (w <= .05).sum() >= 99, f'{(w <= .05).sum()} of 100 datasets with w <= 0.05; max w {w.max():.4f}'


def test_squared_distance_splits_into_level_spread_and_shape_terms():
    """Mean squared grid difference = (m - m')^2 + (s - s')^2 + s s' mean((z - z')^2) on 100 random pairs."""
    rng = np.random.default_rng(SEED)
    d = []
    for _ in range(100):
        q, p = grid(rng), grid(rng)
        (m, s, z), (m2, s2, z2) = core.split(q), core.split(p)
        by_parts = (m - m2) ** 2 + (s - s2) ** 2 + s * s2 * ((z - z2) ** 2).mean()
        d.append(abs(((q - p) ** 2).mean() - by_parts))
    assert max(d) <= 1e-9, f'100 pairs, max abs diff {max(d):.2e}'


def test_adjusted_profile_is_monotone_with_adjusted_level_and_spread_and_exact_limits():
    """Method q3 on 100 random inputs: non-decreasing, adjusted mean and sd, weights 1 and 0, spread floor."""
    rng = np.random.default_rng(SEED)
    err = dict(mono=0, mean=0., sd=0., ones=0., zeros=0.)
    for _ in range(100):
        rec = core.split(grid(rng))
        muD, muL = [tuple(x.mean(0) for x in core.split(grid(rng, 5))) for _ in range(2)]
        w = rng.uniform(0, 1, 3)
        q = core.q3(rec, w, muD, muL)
        err['mono'] += (np.diff(q) < 0).sum()
        err['mean'] = max(err['mean'], abs(q.mean() - (muL[0] + w[0] * (rec[0] - muD[0]))))
        err['sd'] = max(err['sd'], abs(q.std() - (muL[1] + w[1] * (rec[1] - muD[1]))))
        ones = core.q3(rec, [1, 1, 1], muD, muD) - rec[0] - rec[1] * rec[2]
        err['ones'] = max(err['ones'], abs(ones).max())
        zc = muL[2] - muL[2].mean()
        limit = muL[0] + muL[1] * zc / np.sqrt((zc ** 2).mean())
        err['zeros'] = max(err['zeros'], abs(core.q3(rec, [0, 0, 0], muD, muL) - limit).max())
    # adjusted s = 5 + 0.1 - 50 < 0, so the floor 1e-6 acts
    shape = core.split(grid(rng))[2]
    floor = core.q3((100., .1, shape), [0, 1, 0], (100., 50., muD[2]), (100., 5., muL[2])).std()
    worst = max(err['mean'], err['sd'], err['ones'], err['zeros'])
    detail = (f"100 inputs, decreasing steps {err['mono']}, max abs diff: mean {err['mean']:.1e}, "
              f"sd {err['sd']:.1e}, weights 1 {err['ones']:.1e}, weights 0 {err['zeros']:.1e}; "
              f"s floor {floor:.2e}")
    assert err['mono'] == 0, detail
    assert worst <= 1e-9, detail
    assert abs(floor - 1e-6) <= 1e-9, detail


def test_windows_of_both_designs_and_fixed_mode():
    """100 draws for a person with 30 days: reference after the record, blocks adjacent or disjoint."""
    rng = np.random.default_rng(SEED)
    n = 30
    bad = {}
    for _ in range(100):
        D = int(rng.integers(1, 11))
        T, R, A, B = core.windows(n, D, 5, rng, 'forward', False)
        ok = (R.min() == T.max() + 1 and R.max() == n - 1 and not set(T) & set(R) and A.max() + 1 == B.min()
              and not set(A) & set(B) and len(T) == len(A) == len(B) == D and len(R) >= 5)
        T, R, A, B = core.windows(n, D, 5, rng, 'random', False)
        ok2 = (not set(T) & set(R) and set(T) | set(R) == set(range(n)) and not set(A) & set(B)
               and len(T) == len(A) == len(B) == D and len(set(A) | set(B)) == 2 * D)
        bad['forward'] = bad.get('forward', 0) + (not ok)
        bad['random'] = bad.get('random', 0) + (not ok2)
    fixed = core.windows(n, 3, 5, rng, 'forward', True)
    starts_ok = all(a[0] == s for a, s in zip(fixed, (0, 3, 0, 3)))
    assert not any(bad.values()), f'100 draws for 30 days, violations {bad}'
    assert starts_ok, f'fixed mode starts {[a[0] for a in fixed]}, expected 0, 3, 0, 3'
    with pytest.raises(AssertionError):
        core.run({}, 3, 5, False, 1, 0, fixed=True, design='random')


def test_summarise_with_person_index():
    """summarise with idx = arange(k) equals no idx; a bootstrap index gives the block summary by hand."""
    rng = np.random.default_rng(SEED)
    out = []
    for design in ('forward', 'random'):
        res = core.run(synthetic_days(rng), 2, 4, True, 3, SEED, design=design)
        k = len(res['P'])
        for x, y in zip(core.summarise(res, np.arange(k)), core.summarise(res)):
            pd.testing.assert_frame_equal(x, y)
        idx = rng.integers(0, k, k)
        assert len(set(idx)) < k, 'bootstrap index has no repeated person'
        got = core.summarise(res, idx)[2].iloc[0]
        X = {c: res[c][:, idx] for c in core.PER_PERSON}
        rl = []
        for r in range(res['R']):
            w = []
            for u, v in (('mA', 'mB'), ('sA', 'sB')):
                sb = max(np.cov(X[u][r], X[v][r], ddof=1)[0, 1], 0)
                w.append(sb / (sb + ((X[u][r] - X[v][r]) ** 2).mean() / 2))
            cov_z = [np.cov(X['zA'][r][:, g], X['zB'][r][:, g], ddof=1)[0, 1] for g in range(core.K)]
            sb = max(np.mean(cov_z), 0)
            w.append(sb / (sb + ((X['zA'][r] - X['zB'][r]) ** 2).mean() / 2))
            rl.append(w)
        want = dict(U_total=np.sqrt(X['VQ'].mean()), U_level=np.sqrt(X['VL'].mean()),
                    U_spread=np.sqrt(X['VS'].mean()), U_shape=np.sqrt(X['VZ'].mean()),
                    R_level=np.mean(rl, 0)[0], R_spread=np.mean(rl, 0)[1], R_shape=np.mean(rl, 0)[2],
                    w_level=X['w'][..., 0].mean(), w_spread=X['w'][..., 1].mean(),
                    w_shape=X['w'][..., 2].mean(), sd_ref_minus_record=X['dsd'].mean(),
                    gap_share=X['gap'].mean())
        out.append(max(abs(got[c] - v) for c, v in want.items()))
    assert max(out) <= 1e-9, (f'designs forward and random, k {k}, 3 repeats; idx = arange(k) equals no idx '
                              f'(4 tables); bootstrap block summary, max abs diff {max(out):.2e}')


def test_exact_blocks_equal_brute_force_over_all_start_positions():
    """blocks_exact and blocks_summary equal the average over every combination of start positions."""
    rng = np.random.default_rng(SEED)
    d = ragged(rng, (5, 6, 7, 5))
    D = 2
    ex = core.blocks_exact(d, D, 1)
    out = []
    assert ex['P'] == [1, 2, 3, 4] and list(ex['n_starts']) == [2, 3, 4, 2]
    for idx in (None, [0, 2, 2, 3]):  # all people; a resample with person 3 twice and person 2 not at all
        X = [d[p]['days'] for p in ex['P']]
        X = X if idx is None else [X[i] for i in idx]
        acc = []
        for us in itertools.product(*[range(len(x) - 2 * D + 1) for x in X]):  # every start combination
            QA, QB = (np.array([core.qgrid(np.concatenate(x[u + o:u + o + D])) for x, u in zip(X, us)])
                      for o in (0, D))
            (mA, sA, zA), (mB, sB, zB) = core.split(QA), core.split(QB)
            row = []
            for a, b in ((mA, mB), (sA, sB), (zA, zB)):
                columns = zip(np.atleast_2d(a.T), np.atleast_2d(b.T))
                free = np.mean([np.cov(x, y, ddof=1)[0, 1] for x, y in columns])
                sb, v, _ = core.vc(a, b)  # not floored; one row per grid point
                assert np.isclose(sb, max(free, 0), rtol=1e-12, atol=1e-12)
                row += [free, v]
            acc.append([.5 * ((QA - QB) ** 2).mean(), .5 * ((mA - mB) ** 2).mean(),
                        .5 * ((sA - sB) ** 2).mean(), .5 * (sA * sB * ((zA - zB) ** 2).mean(1)).mean()] + row)
        m = np.mean(acc, 0)
        want = dict(U_total=np.sqrt(m[0]), U_level=np.sqrt(m[1]), U_spread=np.sqrt(m[2]),
                    U_shape=np.sqrt(m[3]), identity_gap=m[0] - m[1] - m[2] - m[3])
        for name, j in (('R_level', 4), ('R_spread', 6), ('R_shape', 8)):
            want[name] = max(m[j], 0) / (max(m[j], 0) + m[j + 1])
        got = core.blocks_summary(ex, idx).iloc[0]
        assert all(0 < want[c] < 1 for c in want if c.startswith('R_')), (
            'a reliability is at its bound, the cross term would not be tested')
        out.append((len(acc), max(abs(got[c] - v) for c, v in want.items()), want['R_level']))
    assert max(o[1] for o in out) <= 1e-10, (
        f"4 people, 5-7 days, D 2; {out[0][0]} and {out[1][0]} combinations of start positions (all people; "
        f"resample with a repeated person); max abs diff {max(o[1] for o in out):.2e}; "
        f"R_level {out[0][2]:.3f}, {out[1][2]:.3f}")


def test_exact_block_terms_add_up():
    """E_VQ = E_VL + E_VS + E_VZ per person, and U_total^2 = sum of the parts, for D 1, 2 and 3."""
    rng = np.random.default_rng(SEED)
    gap = []
    for D in (1, 2, 3):
        ex = core.blocks_exact(ragged(rng, (8, 9, 10, 11, 12, 12)), D, 4)
        s = core.blocks_summary(ex).iloc[0]
        gap += [abs(ex['E_VQ'] - ex['E_VL'] - ex['E_VS'] - ex['E_VZ']).max(),
                abs(s['U_total'] ** 2 - s['U_level'] ** 2 - s['U_spread'] ** 2 - s['U_shape'] ** 2),
                abs(s['identity_gap'])]
    assert max(gap) <= 1e-9, (f'D 1, 2, 3, 6 people; per person E_VQ - (E_VL + E_VS + E_VZ), '
                              f'U_total^2 - sum of the parts, identity_gap: max abs {max(gap):.2e}')


def test_exact_block_summary_with_person_index():
    """blocks_summary with idx = arange(k) equals no idx; one row with the eight columns."""
    ex = core.blocks_exact(ragged(np.random.default_rng(SEED), (8, 9, 10, 11, 12, 12)), 2, 4)
    k = len(ex['P'])
    a = core.blocks_summary(ex, np.arange(k))
    b = core.blocks_summary(ex)
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 1, f'{len(a)} rows'
    assert list(a.columns) == ['U_total', 'U_level', 'U_spread', 'U_shape', 'identity_gap',
                               'R_level', 'R_spread', 'R_shape'], list(a.columns)


def test_profile_interval_centre_comes_from_adjusted_profile():
    """The number read from the adjusted profile, its covered flag and its distance to the sep number."""
    d, res = small_fixed_run()
    ref = rederive(d, 2, 4)
    cp = res['cov_profile'][0]
    diff = np.abs(ref['prof'] - ref['sep'])
    flag = np.abs(ref['prof'] - ref['sref']) <= ref['h']
    err = np.abs(diff - cp[:, :, 2]).max()
    wrong = int((flag != cp[:, :, 0].astype(bool)).sum())
    lo = diff.min()
    n_sep = int((flag != (np.abs(ref['sep'] - ref['sref']) <= ref['h'])).sum())
    detail = (f'6 people, D 2, 2 numbers: max abs diff of |profile - sep| to run {err:.2e}, '
              f'covered flags that differ {wrong} of 12 ({int(flag.sum())} covered; '
              f'{n_sep} differ from the sep route); smallest |profile - sep| {lo:.3e}')
    assert err <= 1e-9, detail
    assert wrong == 0, detail
    assert lo > 1e-6, detail


def test_interval_half_width_and_sep_coverage():
    """The half-width equals t * sqrt(w v + v D / L), and the sep covered flags use it."""
    d, res = small_fixed_run()
    ref = rederive(d, 2, 4)
    cp = res['cov_profile'][0]
    err = np.abs(ref['h'] - cp[:, :, 1]).max()
    wrong = int((res['cov'][0] != (np.abs(ref['sep'] - ref['sref']) <= ref['h'])).sum())
    detail = (f'6 people, D 2, 2 numbers: max abs diff of h to run {err:.2e} '
              f'(h {ref["h"].min():.2f}..{ref["h"].max():.2f}); '
              f'sep covered flags that differ from |sep - later days| <= h: {wrong} of 12')
    assert err <= 1e-12, detail
    assert wrong == 0, detail


def test_coverage_profile_with_person_index():
    """coverage_profile with idx = arange(k) equals no idx; for idx [0, 1, 2, 3] it equals a hand average."""
    rng = np.random.default_rng(SEED)
    d = synthetic_days(rng)
    for p in d:
        d[p]['group'] = 'ab'[p % 2]  # people 1, 2, 3, 4 (indices 0..3) fall into both groups
    res = core.run(d, 2, 4, True, 3, SEED)
    k = len(res['P'])
    pd.testing.assert_frame_equal(core.coverage_profile(res, np.arange(k)), core.coverage_profile(res))
    idx = [0, 1, 2, 3]
    got = core.coverage_profile(res, idx)
    grp = res['grp']
    want = []
    for g in [*dict.fromkeys(grp[idx]), 'all']:
        m = [i for i in idx if g == 'all' or grp[i] == g]
        for a, met in enumerate(('mean', 'tir')):
            hand = [np.mean([np.mean([res[c][r][(i, *extra)] for r in range(3)]) for i in m])
                    for c, extra in (('cov', (a,)), ('cov_profile', (a, 0)), ('cov_profile', (a, 1)),
                                     ('cov_profile', (a, 2)))]
            want.append([str(g), len(m), met] + hand)
    names = ['group', 'n', 'metric', 'coverage_sep', 'coverage_profile', 'half_width', 'mean_abs_centre_diff']
    err = max(abs(got[c][i] - w[j]) for i, w in enumerate(want) for j, c in enumerate(names) if j > 2)
    assert len(got) == len(want), f'{len(got)} rows, expected {len(want)}'
    for j, c in enumerate(names[:3]):
        assert got[c].tolist() == [w[j] for w in want], c
    assert list(got.columns) == ['grouped', 'D'] + names, list(got.columns)
    assert err <= 1e-12, (f'k {k}, 3 repeats, 2 groups; idx = arange(k) equals no idx; idx [0, 1, 2, 3]: '
                          f'{len(got)} rows (groups {list(dict.fromkeys(got.group))}), '
                          f'max abs diff to the hand average {err:.2e}')


def test_shuffle_keeps_day_counts_per_person(monkeypatch):
    """shuffle keeps the number of days of each person and the multiset of all days, and moves days."""
    days = ragged(np.random.default_rng(SEED), (5, 6, 7, 8, 9, 10))
    seen = []

    def spy(people, *args):
        """Remember the people that shuffle deals and stop before the calculation."""
        seen.append(people)
        raise RuntimeError('dealt')

    monkeypatch.setitem(forward_check.DAYS, 'cgmacros', days)  # undone after the test
    monkeypatch.setattr(core, 'run', spy)
    with pytest.raises(RuntimeError, match='dealt'):
        forward_check.shuffle('cgmacros', 0)
    before = {p: len(v['days']) for p, v in days.items()}
    after = {p: len(v['days']) for p, v in seen[0].items()}
    assert after == before, f'days per person before {before}, after {after}'
    kept = [all(np.array_equal(a, b) for a, b in zip(days[p]['days'], seen[0][p]['days'])) for p in days]
    assert not all(kept), 'the deal is the identity: every person kept the same days in the same order'
    pooled = [sorted(tuple(x) for v in people.values() for x in v['days']) for people in (days, seen[0])]
    assert pooled[0] == pooled[1], f'{len(pooled[0])} days before, {len(pooled[1])} after; the days differ'


def test_missing_raw_data_message(tmp_path):
    """An empty data folder raises FileNotFoundError naming the folder, data/README.md and CGM_DATA_ROOT."""
    for load in (data.load_cgmacros, data.load_ohio, data.verify_inputs):
        with pytest.raises(FileNotFoundError) as info:
            load(root=tmp_path)
        message = str(info.value)
        assert 'data/README.md' in message, message
        assert 'CGM_DATA_ROOT' in message, message
        assert str(tmp_path) in message, message
