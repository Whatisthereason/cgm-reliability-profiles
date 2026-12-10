"""Write the two *_profile_coverage.csv tables of this folder.

Interval for the value read from the adjusted profile (method q3; mean and time in range): the centre is the
number read from the adjusted grid q3, the half-width is that of the number adjusted alone,
t(0.975; others - 1) * sqrt(w V + V D / L), and coverage is against the later days. The windows, random
numbers and parameters are those of core.run, so the coverage of the number adjusted alone equals that of
core.run. Writes fixed_profile_coverage.csv (first D days, one repeat) and random_profile_coverage.csv (200
random starts, seed 20261208) into this folder. Group-level tables only.
"""
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from cgm_reliability import core

HERE = Path(__file__).parent
CFG = {'ohio': dict(Ds=[1, 2, 3, 5, 7, 10, 14], min_ref=15, grouped=False),
       'cgmacros': dict(Ds=[1, 2, 3, 4], min_ref=4, grouped=True)}
COLUMNS = ('coverage_sep', 'coverage_profile', 'half_width', 'mean_abs_centre_diff')


def one(job):
    """Return the group-level rows for one data set and one D; job = (dataset, D, repeats, fixed)."""
    ds, D, R, fixed = job
    c = CFG[ds]
    days = core.load_days(ds)
    rng = np.random.default_rng(20261208)
    P = [p for p in sorted(days) if len(days[p]['days']) >= max(D + c['min_ref'], 2 * D)]
    k = len(P)
    grp = np.array([days[p]['group'] for p in P])
    out = np.zeros((R, k, 2, 4))
    for r in range(R):
        Q = {x: np.empty((k, core.K)) for x in 'TRAB'}
        S = {x: np.empty((k, 5)) for x in 'TRAB'}
        L = np.zeros(k)
        for j, p in enumerate(P):
            X = days[p]['days']
            ix = core.windows(len(X), D, c['min_ref'], rng, 'forward', fixed)
            L[j] = len(ix[1])
            for x, i in zip('TRAB', ix):
                v = np.concatenate([X[t] for t in i])
                Q[x][j] = core.qgrid(v)
                S[x][j] = core.scal(v)
        C = {x: core.split(Q[x]) for x in 'TRAB'}
        for i in range(k):
            o = (np.arange(k) != i) & ((grp == grp[i]) if c['grouped'] else True)
            par = [core.vc(S['A'][o][:, j], S['B'][o][:, j]) for j in range(5)]
            sep = S['R'][o].mean(0) + np.array([x[2] for x in par]) * (S['T'][i] - S['T'][o].mean(0))
            sep[1] = max(sep[1], 0.)
            sep[2:] = np.clip(sep[2:], 0, 100)
            muD = tuple(y[o].mean(0) for y in C['T'])
            muL = tuple(y[o].mean(0) for y in C['R'])
            weights = [core.vc(a[o], b[o])[2] for a, b in zip(C['A'], C['B'])]
            centre = core.scal_q(core.q3(tuple(y[i] for y in C['T']), weights, muD, muL))
            tq = stats.t.ppf(.975, o.sum() - 1)
            for a, j in enumerate((0, 2)):
                _, v_, w_ = par[j]
                h = tq * np.sqrt(w_ * v_ + v_ * D / L[i])
                out[r, i, a] = [abs(sep[j] - S['R'][i, j]) <= h, abs(centre[j] - S['R'][i, j]) <= h, h,
                                abs(centre[j] - sep[j])]
    m = out.mean(0)
    rows = []
    for g in [*dict.fromkeys(grp), 'all']:
        s = np.ones(k, bool) if g == 'all' else grp == g
        for a, met in enumerate(('mean', 'tir')):
            rows.append(dict(dataset=ds, grouped=c['grouped'], D=D, group=str(g), n=int(s.sum()), metric=met,
                             **dict(zip(COLUMNS, m[s, a].mean(0)))))
    return rows


if __name__ == '__main__':
    for fixed, R, name in ((True, 1, 'fixed'), (False, 200, 'random')):
        with Pool(11) as pool:
            out = pool.map(one, [(ds, D, R, fixed) for ds, c in CFG.items() for D in c['Ds']])
        pd.DataFrame([r for o in out for r in o]).to_csv(HERE / f'{name}_profile_coverage.csv', index=False)
