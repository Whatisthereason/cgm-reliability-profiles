"""How well do D successive valid days describe a person's habitual glucose distribution?

For each person, a record of D successive valid days of continuous glucose monitoring is turned into an
estimate of the habitual glucose distribution. Estimates that are adjusted for reliability use the other
people only, and every estimate is scored against the person's later days. The module builds the windows of
days, computes the estimates of the methods in METHODS, their errors, the interval for the habitual value
with its coverage, and the quantities that describe how much two adjacent blocks of D days differ. run()
keeps its results per person, so summarise() can be repeated for a resample of people without recomputing
the windows.

Definitions
-----------
Valid day: a 24-hour block ("block24" of cgm_reliability.data) in which at least min_coverage (default 0.90)
  of the 1440 minutes hold a valid value. CGMacros uses the Dexcom sensor and leaves out people 7, 18 and
  34; OhioT1DM uses its own sensor. The days of a person are kept in time order.
Window and grid: a window is the pooled valid values of a set of days. Its quantile grid has K = 200 points,
  np.quantile(values, (arange(200) + 0.5) / 200).
Level, spread, shape: the level m of a grid is its mean, the spread s its population standard deviation, the
  shape z = (q - m) / s. The squared Wasserstein distance of two grids is the mean squared difference; it
  equals (m - m')^2 + (s - s')^2 + s s' mean((z - z')^2).
Exact scalars: computed from the values of a window: mean, standard deviation (divisor n), percent of values
  in 70..180 (inclusive), percent above 250 and percent below 70. The same five numbers are read from a grid
  as its mean and standard deviation and, for the shares, by np.interp of the grid levels against the grid
  values plus JIT (a tiny ramp that breaks ties).
Design "forward": a person with n valid days is eligible if n >= max(D + min_ref, 2 D). The record T is D
  successive valid days starting at index t, the reference R is all valid days after the record, and the
  blocks A and B are two adjacent runs of D successive valid days starting at index u. For each repeat and
  each person (sorted by id) t is drawn uniformly from 0..n-D-min_ref and then u from 0..n-2D; with
  fixed=True t = u = 0.
Design "random": T is D days drawn without replacement, R is all other days of the person, A and B are two
  disjoint random sets of D days. There is no fixed mode.
Variance components (vc): two blocks a and b over people (arrays people x 1 or people x 200). The between-
  person variance is the sample covariance of the two blocks (divisor n - 1), averaged over the grid and
  floored at 0. The error variance v is the mean over people and grid of (a - b)^2 / 2. The reliability
  weight is w = between / (between + v), or 0 when the denominator is 0.
Other people only: everything applied to person i is estimated from the other people only (in grouped mode:
  the other people of the same HbA1c group). Their blocks A and B give the weights; the mean of their record
  components is muD and the mean of their reference components is muL.
Methods: "cohort" is the mean of the others' reference grids (scalars: mean of their exact reference
  scalars). "raw" is the record itself. "sep" adjusts each exact scalar alone as muL + w (x - muD); the
  standard deviation is floored at 0 and the shares are clipped to 0..100. "q3" adjusts level, spread and
  shape with their own weights, re-sorts the shape, centres it and scales it to unit mean square, floors the
  spread at 1e-6 and returns m + s z. "q3naive" is q3 with muL = muD. "q3log" is q3 on the logarithm of the
  grid, mapped back with exp. "q1" uses one weight for the whole grid, taken from the A and B grids, and re-
  sorts the result.
Errors: for person i against the reference, the squared Wasserstein distance for the methods that give a
  grid, and the absolute error of the five scalars (for grid methods the scalars read from the adjusted
  grid; for "raw", "cohort" and "sep" as above), averaged over repeats. The summary is the root mean square
  over people for the distance and the mean over people for the scalars. The paired difference of two
  methods has a t interval over people.
Block summary: averaged over repeats, V_Q is the mean of the squared distance between A and B divided by 2;
  V_level and V_spread are the same from m and s; the shape term is the mean of s_A s_B mean((z_A - z_B)^2)
  divided by 2; U is the square root of each. The reliabilities of level, spread and shape are the weights
  of vc over all eligible people. sd_ref_minus_record is the mean over people of the exact standard
  deviation of the reference minus that of the record; gap_share is the share of records whose last and
  first day numbers differ by more than D - 1.
Interval (method "sep", mean and time in range): the half-width for the habitual value is t(0.975, number of
  others - 1) * sqrt(w v). For coverage against the reference days, v D / L is added under the root (L =
  number of reference days). The profile route uses the same half-width around the number read from the
  adjusted profile q3.
Exact blocks: blocks_exact replaces the random start of A and B by all start positions u = 0..n-2D of each
  person and averages the block quantities over them; blocks_summary turns these into the block table.
"""
import numpy as np
import pandas as pd
from scipy import stats

from cgm_reliability import data

K = 200
U = (np.arange(K) + .5) / K
JIT = 1e-9 * np.arange(K)
SC = ['mean', 'sd', 'tir', 'tar250', 'tbr70']
MET = ['w2sq'] + SC
METHODS = ['cohort', 'raw', 'sep', 'q3', 'q3naive', 'q3log', 'q1']
PAIRS = [('q3', 'raw', 'w2sq'), ('q3', 'cohort', 'w2sq'), ('q3', 'q3naive', 'w2sq'), ('q1', 'q3', 'w2sq'),
         ('q3log', 'q3', 'w2sq'), ('q3', 'sep', 'tir'), ('q3', 'sep', 'tar250'), ('q3', 'sep', 'tbr70'),
         ('q3log', 'q3', 'tbr70'), ('q3log', 'sep', 'tbr70'), ('sep', 'raw', 'mean'), ('sep', 'raw', 'tir')]
# arrays of run() that summarise() re-reads for a resample of people
PER_PERSON = 'VQ VL VS VZ mA mB sA sB zA zB dsd gap w'.split()
EXCLUDED_CGMACROS = (7, 18, 34)  # CGMacros people left out because of timestamp faults


def load_days(dataset, min_coverage=0.90):
    """Return {person: {'days': [value arrays, time order], 'no': [day numbers], 'group': label}}."""
    assert dataset in ('cgmacros', 'ohio') and 0 < min_coverage <= 1, (dataset, min_coverage)
    if dataset == 'cgmacros':
        df, sensor, excluded = data.load_cgmacros(), 'dexcom', EXCLUDED_CGMACROS
    else:
        df, sensor, excluded = data.load_ohio(), 'ohio', ()
    rows, _ = data.valid_rows(df, sensor, 'block24')
    minutes_per_row = data.minutes_per_row(sensor)
    out = {}
    for (person, day), g in rows.groupby(['person', 'day']):
        if person in excluded or len(g) * minutes_per_row / 1440 < min_coverage:
            continue
        entry = out.setdefault(person, {'days': [], 'no': [], 'group': g['group'].iloc[0]})
        entry['days'].append(g['g'].to_numpy(float))
        entry['no'].append(int(day))
    assert out, 'no valid days'
    return out


def qgrid(v):
    """Quantiles of the values v at the K grid levels U."""
    return np.quantile(v, U)


def split(Q):
    """Split grids Q of shape (..., K) into level (...), spread (...) and shape (..., K)."""
    m = Q.mean(-1)
    s = Q.std(-1)
    assert (s > 0).all(), 'constant window'
    return m, s, (Q - m[..., None]) / s[..., None]


def scal(v):
    """Exact scalars of the values v, in the order of SC."""
    return np.array([v.mean(), v.std(), 100 * ((v >= 70) & (v <= 180)).mean(),
                     100 * (v > 250).mean(), 100 * (v < 70).mean()])


def scal_q(q):
    """The five scalars of SC read from the grid q."""
    F = np.interp([70, 180, 250], q + JIT, U, left=0., right=1.)
    return np.array([q.mean(), q.std(), 100 * (F[1] - F[0]), 100 * (1 - F[2]), 100 * F[0]])


def vc(a, b):
    """Return (between-person variance, error variance, weight) of two blocks a, b of shape (n,) or (n, G)."""
    n = len(a)
    between = max(np.mean(((a - a.mean(0)) * (b - b.mean(0))).sum(0) / (n - 1)), 0.)
    v = np.mean(.5 * ((a - b) ** 2).mean(0))
    return between, v, (between / (between + v) if between + v > 0 else 0.)


def q3(rec, w, muD, muL):
    """Adjusted grid from the record rec = (m, s, z), the three weights w and the cohort means muD and muL."""
    m = muL[0] + w[0] * (rec[0] - muD[0])
    s = max(muL[1] + w[1] * (rec[1] - muD[1]), 1e-6)
    z = np.sort(muL[2] + w[2] * (rec[2] - muD[2]))
    z = z - z.mean()
    z = z / np.sqrt((z ** 2).mean())
    return m + s * z


def windows(n, D, min_ref, rng, design, fixed):
    """Return the index arrays (record T, reference R, blocks A and B) of one person with n valid days."""
    if design == 'forward':
        t = 0 if fixed else rng.integers(0, n - D - min_ref + 1)
        u = 0 if fixed else rng.integers(0, n - 2 * D + 1)
        return np.arange(t, t + D), np.arange(t + D, n), np.arange(u, u + D), np.arange(u + D, u + 2 * D)
    T = rng.choice(n, D, replace=False)
    ab = rng.choice(n, 2 * D, replace=False)  # A and B are drawn independently of T, as u is of t
    return T, np.setdiff1d(np.arange(n), T), ab[:D], ab[D:]


def run(days, D, min_ref, grouped, R, seed, fixed=False, design="forward"):
    """Run R repeats of the design and keep the results per person.

    res['E'] (R, method, person, metric) holds the errors. The PER_PERSON arrays (R, person[, ...]) hold
    the block terms VQ VL VS VZ, the block components mA mB sA sB zA zB, sd_ref - sd_record (dsd), the gap
    flag and the q3 weights w. res['cov'] and res['hw'] (R, person, 2) hold coverage and half-width of the
    interval for mean and time in range, res['L'] the number of reference days, and res['cov_profile']
    (R, person, 2, 3) holds: covered (1/0) by the interval centred on the number read from the adjusted
    profile q3 with the same half-width, that half-width, and |profile centre - sep centre|.
    """
    assert design in ('forward', 'random') and not (fixed and design == 'random'), (
        'design random has no fixed mode')
    assert R >= 1 and D >= 1 and min_ref >= 1 and all(len(v['days']) == len(v['no']) for v in days.values())
    rng = np.random.default_rng(seed)
    P = [p for p in sorted(days) if len(days[p]['days']) >= max(D + min_ref, 2 * D)]
    k = len(P)
    grp = np.array([days[p]['group'] for p in P])
    assert k >= 3, f'{k} eligible people'
    res = {c: np.zeros((R, k)) for c in 'VQ VL VS VZ mA mB sA sB dsd gap L'.split()}
    res.update(zA=np.zeros((R, k, K)), zB=np.zeros((R, k, K)), w=np.zeros((R, k, 3)), cov=np.zeros((R, k, 2)),
               hw=np.zeros((R, k, 2)), E=np.zeros((R, len(METHODS), k, 6)))
    res['cov_profile'] = np.zeros((R, k, 2, 3))
    for r in range(R):
        # Q: grids, S: exact scalars, C and Cl: (level, spread, shape) of the grids and of the log grids;
        # keys T, R, A, B: record, reference and the two blocks
        Q = {c: np.empty((k, K)) for c in 'TRAB'}
        S = {c: np.empty((k, 5)) for c in 'TRAB'}
        for j, p in enumerate(P):
            X = days[p]['days']
            no = np.array(days[p]['no'])
            ix = windows(len(X), D, min_ref, rng, design, fixed)
            for c, a in zip('TRAB', ix):
                v = np.concatenate([X[i] for i in a])
                Q[c][j] = qgrid(v)
                S[c][j] = scal(v)
            res['L'][r, j] = len(ix[1])
            res['gap'][r, j] = np.ptp(no[ix[0]]) > D - 1
        C = {c: split(Q[c]) for c in 'TRAB'}
        Cl = {c: split(np.log(Q[c])) for c in 'TRAB'}
        adjusted = (('q3', C, 0, None), ('q3naive', C, 1, None), ('q3log', Cl, 0, np.exp))
        (mA, sA, zA), (mB, sB, zB) = C['A'], C['B']
        terms = (('VQ', .5 * ((Q['A'] - Q['B']) ** 2).mean(1)), ('VL', .5 * (mA - mB) ** 2),
                 ('VS', .5 * (sA - sB) ** 2), ('VZ', .5 * sA * sB * ((zA - zB) ** 2).mean(1)),
                 ('mA', mA), ('mB', mB), ('sA', sA), ('sB', sB), ('zA', zA), ('zB', zB),
                 ('dsd', S['R'][:, 1] - S['T'][:, 1]))
        for c, v in terms:
            res[c][r] = v
        for i in range(k):
            o = (np.arange(k) != i) & ((grp == grp[i]) if grouped else True)  # mask of the other people
            assert o.sum() >= 2, 'fewer than 2 other people'
            est = {}
            est['cohort'] = (Q['R'][o].mean(0), S['R'][o].mean(0))
            est['raw'] = (Q['T'][i], S['T'][i])
            par = [vc(S['A'][o][:, j], S['B'][o][:, j]) for j in range(5)]
            ws = np.array([x[2] for x in par])
            sep = S['R'][o].mean(0) + ws * (S['T'][i] - S['T'][o].mean(0))
            sep[1] = max(sep[1], 0.)
            sep[2:] = np.clip(sep[2:], 0, 100)
            est['sep'] = (None, sep)
            for name, CC, naive, back in adjusted:
                muD = tuple(x[o].mean(0) for x in CC['T'])
                muL = muD if naive else tuple(x[o].mean(0) for x in CC['R'])
                w = [vc(a[o], b[o])[2] for a, b in zip(CC['A'], CC['B'])]
                q = q3(tuple(x[i] for x in CC['T']), w, muD, muL)
                est[name] = (back(q) if back else q, None)
                if name == 'q3':
                    res['w'][r, i] = w
            q1 = Q['R'][o].mean(0) + vc(Q['A'][o], Q['B'][o])[2] * (Q['T'][i] - Q['T'][o].mean(0))
            est['q1'] = (np.sort(q1), None)
            for a, name in enumerate(METHODS):
                q, s = est[name]
                s = scal_q(q) if s is None else s
                grid_error = ((q - Q['R'][i]) ** 2).mean() if q is not None else np.nan
                res['E'][r, a, i] = np.r_[grid_error, np.abs(s - S['R'][i])]
            tq = stats.t.ppf(.975, o.sum() - 1)
            sp = scal_q(est['q3'][0])  # numbers read from the adjusted profile
            for a, j in enumerate((0, 2)):  # intervals for mean and time in range, number adjusted alone
                _, error_var, weight = par[j]
                half = tq * np.sqrt(weight * error_var + error_var * D / res['L'][r, i])
                res['cov'][r, i, a] = abs(sep[j] - S['R'][i, j]) <= half
                res['hw'][r, i, a] = tq * np.sqrt(weight * error_var)
                # the profile route uses the same half-width as the number adjusted alone
                res['cov_profile'][r, i, a] = (abs(sp[j] - S['R'][i, j]) <= half, half, abs(sp[j] - sep[j]))
    return dict(res, P=P, grp=grp, D=D, grouped=grouped, design=design, R=R, seed=seed)


def summarise(res, idx=None):
    """Return the (forward, paired, blocks, coverage) tables for the people idx (default all; may repeat).

    No window is recomputed, so a bootstrap resample of people costs only the averaging.
    """
    k = len(res['P'])
    idx = np.arange(k) if idx is None else np.asarray(idx)
    kk = len(idx)
    assert idx.ndim == 1 and kk > 1 and 0 <= idx.min() and idx.max() < k, 'idx must index the eligible people'
    tag = dict(grouped=res['grouped'], D=res['D'])
    E = res['E'][:, :, idx, :].mean(0)  # (method, person, metric), repeats averaged
    forward = []
    for a, m in enumerate(METHODS):
        for j, met in enumerate(MET):
            err = E[a][:, j].mean()
            error = np.sqrt(err) if met == 'w2sq' else err
            forward.append(dict(tag, k=kk, method=m, metric=met, error=error))
    paired = []
    for m1, m2, met in PAIRS:
        d = E[METHODS.index(m1)][:, MET.index(met)] - E[METHODS.index(m2)][:, MET.index(met)]
        h = stats.t.ppf(.975, kk - 1) * d.std(ddof=1) / np.sqrt(kk)
        paired.append(dict(tag, k=kk, first=m1, second=m2, metric=met, diff=d.mean(), lo=d.mean() - h,
                           hi=d.mean() + h))
    X = {c: res[c][:, idx] for c in PER_PERSON}
    VQ, VL, VS, VZ = (X[c].mean() for c in ('VQ', 'VL', 'VS', 'VZ'))
    Rl = np.mean([[vc(X[a][r], X[b][r])[2] for r in range(res['R'])]
                  for a, b in (('mA', 'mB'), ('sA', 'sB'), ('zA', 'zB'))], axis=1)
    w = X['w'].mean((0, 1))
    blocks = dict(tag, k=kk, U_total=np.sqrt(VQ), U_level=np.sqrt(VL), U_spread=np.sqrt(VS),
                  U_shape=np.sqrt(VZ), identity_gap=VQ - (VL + VS + VZ), R_level=Rl[0], R_spread=Rl[1],
                  R_shape=Rl[2], w_level=w[0], w_spread=w[1], w_shape=w[2],
                  sd_ref_minus_record=X['dsd'].mean(), gap_share=X['gap'].mean())
    coverage = []
    covm = res['cov'].mean(0)[idx]
    hwm = res['hw'].mean(0)[idx]
    grp = res['grp'][idx]
    for g in [*dict.fromkeys(grp), 'all']:
        s = np.ones(kk, bool) if g == 'all' else grp == g
        for a, met in enumerate(('mean', 'tir')):
            coverage.append(dict(tag, group=str(g), n=int(s.sum()), metric=met, coverage=covm[s, a].mean(),
                                 half_width=hwm[s, a].mean()))
    return tuple(pd.DataFrame(x) for x in (forward, paired, [blocks], coverage))


def coverage_profile(res, idx=None):
    """Return the coverage table of the interval centred on the number read from the adjusted profile (q3).

    The half-width is that of the number adjusted alone, for the people idx (default all; repeated people
    count as separate people). Rows are as in the coverage table of summarise; half_width is the mean of the
    half-width used in the coverage check.
    """
    k = len(res['P'])
    idx = np.arange(k) if idx is None else np.asarray(idx)
    kk = len(idx)
    assert idx.ndim == 1 and kk > 1 and 0 <= idx.min() and idx.max() < k, 'idx must index the eligible people'
    cs = res['cov'].mean(0)[idx]  # repeats averaged first, then people
    cp = res['cov_profile'].mean(0)[idx]
    grp = res['grp'][idx]
    rows = []
    for g in [*dict.fromkeys(grp), 'all']:
        s = np.ones(kk, bool) if g == 'all' else grp == g
        for a, met in enumerate(('mean', 'tir')):
            rows.append(dict(grouped=res['grouped'], D=res['D'], group=str(g), n=int(s.sum()), metric=met,
                             coverage_sep=cs[s, a].mean(), coverage_profile=cp[s, a, 0].mean(),
                             half_width=cp[s, a, 1].mean(), mean_abs_centre_diff=cp[s, a, 2].mean()))
    return pd.DataFrame(rows)


def compare(table, expected_csv, keys, tolerances):
    """Return the rows (merged on keys; columns x and x_exp) where table differs from expected_csv.

    A difference is more than tolerances = (relative, absolute), or a row on one side only. NaN equals NaN.
    """
    rel, ab = tolerances
    e = pd.read_csv(expected_csv)
    assert (set(e.columns) == set(table.columns) and not table.duplicated(keys).any()
            and not e.duplicated(keys).any()), 'columns or keys differ'
    m = table.merge(e, on=keys, how='outer', suffixes=('', '_exp'), indicator=True)
    bad = (m['_merge'] != 'both').to_numpy()
    for c in e.columns.drop(keys):
        if pd.api.types.is_numeric_dtype(e[c]):
            same = np.isclose(m[c], m[c + '_exp'], rtol=rel, atol=ab, equal_nan=True)
        else:
            same = m[c] == m[c + '_exp']
        bad |= ~np.asarray(same)
    return m[bad]


def blocks_exact(days, D, min_ref):
    """Return the block quantities of the forward design averaged over all start positions of A and B.

    Per eligible person (as in run) the mean E_x over all start positions u = 0..n-2D (A = days u..u+D-1, B =
    the next D days). Keys: E_VQ E_VL E_VS E_VZ (block terms), E_mA E_mB E_mAB E_sA E_sB E_sAB (means of a, b,
    a*b), E_zA E_zB E_zAB (same, grid-wise: (person, K)), n_starts, P.
    """
    assert D >= 1 and min_ref >= 1 and all(len(v['days']) == len(v['no']) for v in days.values())
    P = [p for p in sorted(days) if len(days[p]['days']) >= max(D + min_ref, 2 * D)]
    assert len(P) >= 3, f'{len(P)} eligible people'
    rows = []
    for p in P:
        X = days[p]['days']
        starts = range(len(X) - 2 * D + 1)
        # Q has shape (start, A or B, K)
        Q = np.array([[qgrid(np.concatenate(X[u + o:u + o + D])) for o in (0, D)] for u in starts])
        (mA, sA, zA), (mB, sB, zB) = split(Q[:, 0]), split(Q[:, 1])
        e = dict(VQ=.5 * ((Q[:, 0] - Q[:, 1]) ** 2).mean(1), VL=.5 * (mA - mB) ** 2, VS=.5 * (sA - sB) ** 2,
                 VZ=.5 * sA * sB * ((zA - zB) ** 2).mean(1), mA=mA, mB=mB, mAB=mA * mB,
                 sA=sA, sB=sB, sAB=sA * sB, zA=zA, zB=zB, zAB=zA * zB)
        rows.append({'E_' + c: v.mean(0) for c, v in e.items()} | {'n_starts': len(Q)})
    return dict({c: np.array([r[c] for r in rows]) for c in rows[0]}, P=P)


def blocks_summary(res, idx=None):
    """Return a one-row table (U_total, U_level, U_spread, U_shape, identity_gap, R_level, R_spread, R_shape).

    The people idx are those of res from blocks_exact (default all; repeated people count as separate people).
    R = between / (between + V) is a ratio of expectations: between is the exact expectation of the vc
    estimator (not floored inside) when each person's start is uniform and independent.
    """
    k = len(res['P'])
    idx = np.arange(k) if idx is None else np.asarray(idx)
    n = len(idx)
    assert idx.ndim == 1 and n > 1 and 0 <= idx.min() and idx.max() < k, 'idx must index the eligible people'
    E = {c: res[c][idx] for c in res if c.startswith('E_')}
    V = {c: E['E_V' + c].mean() for c in 'QLSZ'}

    def rel(c, v):
        """Reliability of level (c 'm'), spread ('s') or shape ('z') with error variance v."""
        # sum over i != j of E_i[a] E_j[b] = (sum a)(sum b) - sum a_i b_i; z: mean over the grid
        a, b, ab = (E[f'E_{c}{x}'] for x in ('A', 'B', 'AB'))
        cross = ab.sum(0) + a.sum(0) * b.sum(0) - (a * b).sum(0)
        between = max(np.mean((ab.sum(0) - cross / n) / (n - 1)), 0.)
        return between / (between + v) if between + v > 0 else 0.

    # shape V = mean .5 (zA - zB)^2 = 1 - mean zA zB, as mean z^2 = 1
    return pd.DataFrame([dict(U_total=np.sqrt(V['Q']), U_level=np.sqrt(V['L']), U_spread=np.sqrt(V['S']),
                              U_shape=np.sqrt(V['Z']), identity_gap=V['Q'] - (V['L'] + V['S'] + V['Z']),
                              R_level=rel('m', V['L']), R_spread=rel('s', V['S']),
                              R_shape=rel('z', 1 - E['E_zAB'].mean()))])
