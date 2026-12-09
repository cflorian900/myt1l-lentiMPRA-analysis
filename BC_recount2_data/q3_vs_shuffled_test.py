# -*- coding: utf-8 -*-
"""
Q3 v2: is the step of reproducibly repressed / activated elements larger than chance?
=====================================================================================

Adds a test to the Q3 analysis of rfp_step_responsive_vs_nonresponsive.py (left unchanged).

Which elements
    Only elements with a reproducible direction: both replicate halves (odd / even replicate
    numbers) give a step of the same sign (agreement(): Repressed = both > 0, Activated =
    both < 0).  Ambiguous elements are excluded, exactly as in Q3.

Why not a one-sample t-test against 0
    Selecting elements because both halves have the same sign guarantees that their
    all-replicate step has that sign, so a test against 0 is circular: pure noise passing the
    filter would come out "significant".  The shuffled controls show how large this is: shuffled
    controls average 0 by construction, yet those that pass the same filter have a mean step of
    about +0.13 (repressed) and -0.11 (activated) in WT.

Test used
    Each group (genotype x block x class x direction) is compared with the shuffled controls
    that pass the same filter in the same direction, so both sides carry the same selection
    bias.  Statistic: difference in mean step (group - shuffled); for repressed a positive
    difference means more repressed than chance, for activated a negative difference means
    more activated than chance.  p: two-sided permutation of the group / shuffled label across
    loci (families move as a unit; each shuffled control is its own locus), 10,000
    permutations, as locus_perm_diff() in the main script.  Groups with fewer than MIN_DIR (3)
    elements are not tested.  Benjamini-Hochberg FDR within each genotype.

    The permutations use their own seeded RNG, so the main script's RNG stream (and every
    figure and p-value it produces) is unaffected.

Output
    nonresponsive_step/results/Q3_vs_shuffled_tests.csv

Run:  "C:/Users/jdlab/AppData/Local/anaconda3/envs/TDM/python.exe" q3_vs_shuffled_test.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
N_PERM = 10000
SEED = 20261020
OUT = os.path.join(HERE, 'nonresponsive_step', 'results', 'Q3_vs_shuffled_tests.csv')


def perm_vs_shuffled(group, shuf, rng, col='step', n_perm=N_PERM):
    """mean(group) - mean(shuffled); two-sided p from permuting the label across loci."""
    d = pd.concat([group.assign(_g=True), shuf.assign(_g=False)])[[col, '_g', 'locus']].dropna()
    agg = d.groupby('locus').agg(s=(col, 'sum'), n=(col, 'size'), f=('_g', 'first'))
    s, nn, f = agg['s'].to_numpy(), agg['n'].to_numpy(), agg['f'].to_numpy().astype(bool)
    obs = s[f].sum() / nn[f].sum() - s[~f].sum() / nn[~f].sum()
    M = np.argsort(rng.random((n_perm, len(f))), axis=1) < f.sum()
    sa, na = M @ s, M @ nn
    perm = sa / na - (s.sum() - sa) / (nn.sum() - na)
    return obs, (np.sum(np.abs(perm) >= abs(obs)) + 1) / (n_perm + 1)


def bh(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        q = p[ok]
        o = np.argsort(q)
        adj = q[o] * len(q) / np.arange(1, len(q) + 1)
        adj = np.minimum.accumulate(adj[::-1])[::-1]
        r = np.empty_like(adj); r[o] = np.minimum(adj, 1)
        out[ok] = r
    return out


def q3_vs_shuffled(m, P, out=OUT):
    """m: the loaded main module; P: m.prepare()."""
    rng = np.random.default_rng(SEED)
    rows = []
    for g in m.GENOTYPES:
        d_all = m.agreement(pd.concat([m.responsive(P['tabs'][g]), P['shufs'][g]],
                                      ignore_index=True))
        shuf = d_all[d_all.type == 'Shuffled Control']
        for blk, types in m.Q3_BLOCKS:
            for grp in m.RESP:
                sub = d_all[d_all.type.isin(types) & (d_all.cls == grp)]
                for dname in ('Repressed', 'Activated'):
                    h, sh = sub[sub.agree == dname], shuf[shuf.agree == dname]
                    r = dict(genotype=g, block=blk, group=grp, direction=dname,
                             n=len(h), n_families=h.locus.nunique(), n_shuffled=len(sh),
                             mean_step=h.step.mean() if len(h) else np.nan,
                             mean_step_shuffled=sh.step.mean(),
                             diff_vs_shuffled=np.nan, p_perm=np.nan)
                    if len(h) >= m.MIN_DIR:
                        r['diff_vs_shuffled'], r['p_perm'] = perm_vs_shuffled(h, sh, rng)
                    rows.append(r)
    t = pd.DataFrame(rows)
    t['p_BH'] = np.nan
    for g in m.GENOTYPES:
        k = t.genotype == g
        t.loc[k, 'p_BH'] = bh(t.loc[k, 'p_perm'])
    # direction-consistent reading: beyond chance in the selected direction
    t['beyond_chance'] = np.where(t.direction == 'Repressed', t.diff_vs_shuffled > 0,
                                  t.diff_vs_shuffled < 0) & (t.p_BH < 0.05)
    t.to_csv(out, index=False)
    return t


def main():
    sys.path.insert(0, os.path.join(HERE, 'figure_panels'))
    import tempfile
    from make_step_panels import load_module
    m = load_module(tempfile.mkdtemp(prefix='q3_vs_shuf_'))
    t = q3_vs_shuffled(m, m.prepare())
    pd.set_option('display.width', 200)
    print(t.round(4).to_string(index=False))
    print('wrote', OUT)


if __name__ == '__main__':
    main()
