# -*- coding: utf-8 -*-
"""
Q3 at MYT1L bin 5: per-element direction calls for the change No MYT1L -> MYT1L bin 5
=====================================================================================

An additional analysis next to Q3 (v1 / v2 / v3 and their outputs are unchanged).  It is
q3_v3_per_element_test.py with one difference: the per-element change is taken between No
MYT1L (RFP) and MYT1L bin 5 (condition 'bin2-2', the highest MYT1L level at which WT and
G527R MYT1L protein are still similar), instead of MYT1L bin 1.

Kept from Q3
    * the elements and their response classes (RIS / RLS) and element types: the same
      responsive elements as Q3 (classified from the bin-1 analysis), so groups are
      directly comparable;
    * the test: each element's per-replicate step (No MYT1L - MYT1L bin 5, paired within
      replicate) vs the pooled per-replicate steps of all shuffled controls, two-sided Welch
      t-test, BH-FDR within genotype, call at q < 0.05 (repressed: above the shuffled mean,
      activated: below);
    * group summaries and RIS vs RLS share tests (family-label permutation), via
      q3_v3_per_element_test.summarise().

Outputs (nonresponsive_step/results/)
    Q3bin5_per_element_tests.csv   per element, with the bin-1 (v3) call alongside
    Q3bin5_group_summary.csv
    Q3bin5_group_tests.csv
    Q3bin5_vs_bin1_crosstab.csv    bin-5 call x bin-1 call, per genotype and class

Run:  "C:/Users/jdlab/AppData/Local/anaconda3/envs/TDM/python.exe" q3_bin5_per_element_test.py
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'nonresponsive_step', 'results')
COND = 'bin2-2'                 # MYT1L bin 5
SEED = 20261022
Q = 0.05

sys.path.insert(0, HERE)
import q3_v3_per_element_test as v3                     # noqa: E402
from q3_vs_shuffled_test import bh                      # noqa: E402


def replicate_steps(m, mat, cond=COND):
    """Per-replicate paired change RFP - cond, rows = elements (as step_measures())."""
    rfp, b = m.rep_cols(mat, 'RFP'), m.rep_cols(mat, cond)
    reps = sorted(set(rfp) & set(b), key=int)
    return pd.DataFrame(np.column_stack([mat[rfp[r]] - mat[b[r]] for r in reps]),
                        index=mat.index, columns=reps)


def per_element(m, P, cond=COND):
    out = []
    for g in m.GENOTYPES:
        full, shuf = m.load_matrices(g)
        D_el, D_sh = replicate_steps(m, full, cond), replicate_steps(m, shuf, cond)
        ref = D_sh.to_numpy().ravel()
        ref = ref[np.isfinite(ref)]
        el = m.responsive(P['tabs'][g])                 # same RIS / RLS elements as Q3
        sh = P['shufs'][g].dropna(subset=['step'])
        for src, tab, D in (('element', el, D_el), ('shuffled', sh, D_sh)):
            for r in tab.itertuples():
                x = D.loc[r.ID].to_numpy(dtype=float)
                x = x[np.isfinite(x)]
                if len(x) < m.MIN_PAIRED:
                    continue
                t, p = stats.ttest_ind(x, ref, equal_var=False)
                out.append(dict(genotype=g, ID=r.ID, locus=r.locus, type=r.type,
                                cls=r.cls if src == 'element' else 'Shuffled',
                                n_reps=len(x), step=x.mean(), shuffled_mean=ref.mean(),
                                t=t, p=p))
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


def run(m, P):
    rng = np.random.default_rng(SEED)
    t = per_element(m, P)
    rows, tests = v3.summarise(m, t, rng)
    # the bin-1 (Q3 v3) call of the same element, for comparison
    t1 = v3.per_element(m, P)[['genotype', 'ID', 'call']].rename(columns={'call': 'bin1_call'})
    t = t.merge(t1, on=['genotype', 'ID'], how='left')
    ct = (t.groupby(['genotype', 'cls', 'bin1_call', 'call']).size().rename('n').reset_index())
    t.drop(columns=['rep', 'act']).to_csv(os.path.join(RES, 'Q3bin5_per_element_tests.csv'),
                                          index=False)
    rows.to_csv(os.path.join(RES, 'Q3bin5_group_summary.csv'), index=False)
    tests.to_csv(os.path.join(RES, 'Q3bin5_group_tests.csv'), index=False)
    ct.to_csv(os.path.join(RES, 'Q3bin5_vs_bin1_crosstab.csv'), index=False)
    return t, rows, tests, ct


def main():
    sys.path.insert(0, os.path.join(HERE, 'figure_panels'))
    import tempfile
    from make_step_panels import load_module
    m = load_module(tempfile.mkdtemp(prefix='q3bin5_'))
    t, rows, tests, ct = run(m, m.prepare())
    pd.set_option('display.width', 220)
    cols = ['genotype', 'block', 'group', 'n', 'n_repressed', 'n_activated', 'n_ns',
            'frac_repressed', 'frac_activated', 'mean_step_repressed', 'mean_step_activated']
    print(rows[cols].round(3).to_string(index=False))
    print(tests.round(4).to_string(index=False))
    for g in m.GENOTYPES:
        x = t[t.genotype == g]
        print(f'\n{g}: bin-5 call (cols) x bin-1 call (rows)')
        print(pd.crosstab([x.cls == 'Shuffled', x.bin1_call], x.call))


if __name__ == '__main__':
    main()
