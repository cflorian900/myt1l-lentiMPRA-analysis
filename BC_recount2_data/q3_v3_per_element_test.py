# -*- coding: utf-8 -*-
"""
Q3 v3: per-element direction calls from all replicates (no replicate split)
==========================================================================

v1 (rfp_step_responsive_vs_nonresponsive.py) and v2 (q3_vs_shuffled_test.py) call an element's
direction from the agreement of two replicate halves.  v3 drops the split: every element is
tested on all of its replicates, and its direction is the result of that test.

Per-element test
    The element's per-replicate steps (No MYT1L - MYT1L bin 1, paired within replicate, as in
    step_measures()) are compared with the per-replicate steps of ALL shuffled controls pooled
    (the shuffled distribution) by a two-sided Welch t-test.  BH-FDR across all tested elements
    of a genotype (responsive elements and shuffled controls together).
        Repressed      q < 0.05 and mean step above the shuffled mean
        Activated      q < 0.05 and mean step below the shuffled mean
        Not significant otherwise
    The direction call IS the test result, so no selection has to be corrected for.  Shuffled
    controls are put through the same test as a calibration (they should rarely be called).

Group comparisons (per genotype and block, RIS vs RLS; own seeded RNG, so the main script's
results are unchanged)
    share of elements called repressed / activated, family-label permutation (as Q3 v1).

Outputs (nonresponsive_step/results/)
    Q3v3_per_element_tests.csv   one row per element: n replicates, mean step, t, p, q, call,
                                 and the v1 replicate-split call for comparison
    Q3v3_group_summary.csv       per genotype x block x class (+ shuffled): counts and shares
    Q3v3_group_tests.csv         RIS vs RLS share tests
    Q3v3_vs_split_crosstab.csv   v3 call x replicate-split call, per genotype

Run:  "C:/Users/jdlab/AppData/Local/anaconda3/envs/TDM/python.exe" q3_v3_per_element_test.py
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'nonresponsive_step', 'results')
SEED = 20261021
N_PERM = 10000
Q = 0.05
CALLS = ['Repressed', 'Not significant', 'Activated']

sys.path.insert(0, HERE)
from q3_vs_shuffled_test import bh                        # noqa: E402


def replicate_steps(m, mat):
    """Per-replicate paired steps (RFP - bin1-1), rows = elements; as step_measures()."""
    rfp, b11 = m.rep_cols(mat, 'RFP'), m.rep_cols(mat, 'bin1-1')
    reps = sorted(set(rfp) & set(b11), key=int)
    return pd.DataFrame(np.column_stack([mat[rfp[r]] - mat[b11[r]] for r in reps]),
                        index=mat.index, columns=reps)


def perm_share(df, col, flag, rng, n_perm=N_PERM):
    """mean(col|flag) - mean(col|~flag), p from permuting flag across loci (= locus_perm_diff)."""
    d = df[[col, flag, 'locus']].dropna()
    agg = d.groupby('locus').agg(s=(col, 'sum'), n=(col, 'size'), f=(flag, 'first'))
    s, nn, f = agg['s'].to_numpy(), agg['n'].to_numpy(), agg['f'].to_numpy().astype(bool)
    obs = s[f].sum() / nn[f].sum() - s[~f].sum() / nn[~f].sum()
    M = np.argsort(rng.random((n_perm, len(f))), axis=1) < f.sum()
    sa, na = M @ s, M @ nn
    perm = sa / na - (s.sum() - sa) / (nn.sum() - na)
    return obs, (np.sum(np.abs(perm) >= abs(obs)) + 1) / (n_perm + 1)


def per_element(m, P):
    out = []
    for g in m.GENOTYPES:
        full, shuf = m.load_matrices(g)
        D_el, D_sh = replicate_steps(m, full), replicate_steps(m, shuf)
        ref = D_sh.to_numpy().ravel()
        ref = ref[np.isfinite(ref)]
        split = m.agreement(pd.concat([m.responsive(P['tabs'][g]), P['shufs'][g]],
                                      ignore_index=True))
        split = split.set_index('ID')['agree']
        el = m.responsive(P['tabs'][g])
        sh = P['shufs'][g].dropna(subset=['step'])
        for src, tab, D in (('element', el, D_el), ('shuffled', sh, D_sh)):
            for r in tab.itertuples():
                x = D.loc[r.ID].to_numpy(dtype=float)
                x = x[np.isfinite(x)]
                if len(x) < m.MIN_PAIRED:
                    continue
                t, p = stats.ttest_ind(x, ref, equal_var=False)
                out.append(dict(genotype=g, ID=r.ID, locus=r.locus, type=r.type,
                                cls=getattr(r, 'cls', None) if src == 'element' else 'Shuffled',
                                n_reps=len(x), step=x.mean(), shuffled_mean=ref.mean(),
                                t=t, p=p, split_call=split.get(r.ID, np.nan)))
    t = pd.DataFrame(out)
    t['q'] = np.nan
    for g in m.GENOTYPES:
        k = t.genotype == g
        t.loc[k, 'q'] = bh(t.loc[k, 'p'])
    up = t.step > t.shuffled_mean
    t['call'] = np.where(t.q < Q, np.where(up, 'Repressed', 'Activated'), 'Not significant')
    t['rep'] = (t.call == 'Repressed').astype(float)
    t['act'] = (t.call == 'Activated').astype(float)
    return t


def summarise(m, t, rng):
    rows, tests = [], []
    for g in m.GENOTYPES:
        tg = t[t.genotype == g]
        entries = [(blk, grp, tg[tg.type.isin(types) & (tg.cls == grp)])
                   for blk, types in m.Q3_BLOCKS for grp in m.RESP]
        entries += [('Shuffled (all; normaliser)', 'control', tg[tg.cls == 'Shuffled'])]
        for blk, grp, sub in entries:
            n = len(sub)
            c = {k: int((sub.call == k).sum()) for k in CALLS}
            nsig = c['Repressed'] + c['Activated']
            rows.append(dict(genotype=g, block=blk, group=grp, n=n,
                             n_families=sub.locus.nunique(),
                             n_repressed=c['Repressed'], n_activated=c['Activated'],
                             n_ns=c['Not significant'],
                             frac_repressed=c['Repressed'] / n if n else np.nan,
                             frac_activated=c['Activated'] / n if n else np.nan,
                             frac_ns=c['Not significant'] / n if n else np.nan,
                             frac_repressed_of_sig=c['Repressed'] / nsig if nsig else np.nan,
                             mean_step_repressed=sub.step[sub.call == 'Repressed'].mean(),
                             mean_step_activated=sub.step[sub.call == 'Activated'].mean()))
        for blk, types in m.Q3_BLOCKS:
            pair = tg[tg.type.isin(types) & tg.cls.isin(m.RESP)].assign(_ri=lambda x: x.cls == 'RIS')
            r = dict(genotype=g, block=blk)
            for col in ('rep', 'act'):
                if pair._ri.sum() >= m.MIN_DIR and (~pair._ri).sum() >= m.MIN_DIR:
                    r[f'{col}_share_diff_RIS_minus_RLS'], r[f'p_{col}_share'] = \
                        perm_share(pair, col, '_ri', rng)
                else:
                    r[f'{col}_share_diff_RIS_minus_RLS'], r[f'p_{col}_share'] = np.nan, np.nan
            tests.append(r)
    return pd.DataFrame(rows), pd.DataFrame(tests)


def run(m, P):
    rng = np.random.default_rng(SEED)
    t = per_element(m, P)
    rows, tests = summarise(m, t, rng)
    ct = (t.assign(split_call=t.split_call.fillna('no split call'))
           .groupby(['genotype', 'cls', 'call', 'split_call']).size().rename('n').reset_index())
    t.drop(columns=['rep', 'act']).to_csv(os.path.join(RES, 'Q3v3_per_element_tests.csv'), index=False)
    rows.to_csv(os.path.join(RES, 'Q3v3_group_summary.csv'), index=False)
    tests.to_csv(os.path.join(RES, 'Q3v3_group_tests.csv'), index=False)
    ct.to_csv(os.path.join(RES, 'Q3v3_vs_split_crosstab.csv'), index=False)
    return t, rows, tests, ct


def main():
    sys.path.insert(0, os.path.join(HERE, 'figure_panels'))
    import tempfile
    from make_step_panels import load_module
    m = load_module(tempfile.mkdtemp(prefix='q3v3_'))
    t, rows, tests, ct = run(m, m.prepare())
    pd.set_option('display.width', 220)
    cols = ['genotype', 'block', 'group', 'n', 'n_repressed', 'n_activated', 'n_ns',
            'frac_repressed', 'frac_activated', 'mean_step_repressed', 'mean_step_activated']
    print(rows[cols].round(3).to_string(index=False))
    print(tests.round(4).to_string(index=False))
    for g in m.GENOTYPES:
        x = t[(t.genotype == g)]
        print(f'\n{g}: v3 call (rows) x replicate-split call (cols)')
        print(pd.crosstab([x.cls == 'Shuffled', x.call], x.split_call.fillna('none')))
    print('reps per element:', t.groupby('genotype').n_reps.describe()[['min', '50%', 'max']].to_dict())


if __name__ == '__main__':
    main()
