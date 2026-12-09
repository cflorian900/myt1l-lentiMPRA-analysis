# -*- coding: utf-8 -*-
"""
Step vs basal expression, later change, and bin range (RIS / RLS motif families, shuffled reference).
====================================================================================================

x-variables (per element, condition means over Lib2 replicates):
    basal          No MYT1L expression (RFP)
    later change   MYT1L bin 1 - mean(MYT1L bins 4-6)   (bin1-1 - mean(bin2-1, bin2-2, bin2-3))
                   > 0: expression keeps falling after the step ("repressed after step");
                   < 0: rises again ("activated after step")
    bin range      max - min of the six MYT1L-bin condition means

Outputs (nonresponsive_step/):
    figures/Q1D_step_vs_change.png              later change + range, WT / G527R; all-replicate fits only
    figures/FigS_step_vs_basal_and_range.png    supplementary: basal + range, WT / G527R (+ .pdf)
    figures/Q1D_step_vs_change_legacy_splithalf.png
                                                LEGACY (2026-10-10): the same later change / range panels with
                                                an extra split-replicate fit (step from one half of the
                                                replicates, x from the other).  Kept to document that shared
                                                measurement noise barely changes the pooled slopes.
                                                Regenerate with  --legacy
    results/Q1D_step_vs_change_slopes.csv       all-replicate slope per panel and group, plus a family-level
                                                test (OLS on family means; one point per family / shuffled
                                                control) and Spearman rho on family means

Statistics note.  The plotted lines pool elements.  Siblings within a family are near-identical sequences,
so their differences are mostly measurement noise; for the later change that noise is shared with the step
(bin 1 enters both with opposite signs), and within-family slopes are negative.  Inference therefore uses
family means, which carry the between-family relation that the pooled lines show.

`draw_panel()` is also used by figure_panels/make_step_panels_v2.py (Figure 5D / 5J).
Run:  "C:/Users/jdlab/AppData/Local/anaconda3/envs/TDM/python.exe" rfp_step_vs_change.py [--legacy]
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rfp_step_responsive_vs_nonresponsive as m            # noqa: E402

LATE = ['bin2-1', 'bin2-2', 'bin2-3']                       # MYT1L bins 4-6
SHUF_COL = '#9a9a9a'
SHUF_LAB = 'Shuffled'
XDEF = {   # key: (column in the step table, axis label)
    'basal': ('cm_RFP', 'Basal expression: No MYT1L (log2)'),
    'late': ('late_change', 'Later change = MYT1L bin 1 - mean(bins 4-6)\n'
                            '(> 0 repressed after step, < 0 activated after step)'),
    'range': ('bin_range', 'Bin range = max - min across MYT1L bins 1-6'),
    'plateau': ('plateau', 'Expression in MYT1L bins 1-6'),    # slope table only (Fig M/O test)
}


# ---------------------------------------------------------------------------- data
def load_change_data(g):
    """RIS / RLS motif-family elements and shuffled controls with the step and every x-variable."""
    full, shuf = m.load_matrices(g)
    ctab = m.classify_elements(g, full, shuf)
    tab = m.element_table(g, full, ctab)[0]
    fam = tab[tab.cls.isin(m.RESP) & tab.type.isin(m.MOTIF_TYPES)].dropna(subset=['step'])
    st = m.shuffled_table(g, shuf, ctab).dropna(subset=['step'])
    return dict(fam=fam, shuf=st, full=full, shuf_matrix=shuf)


def slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 5:
        return np.nan, np.nan
    b1, b0 = np.polyfit(x[ok], y[ok], 1)
    return b1, b0


def family_test(df, col):
    """OLS of the step on x using family means (one point per family; shuffled: one per control)."""
    fm = df.groupby('locus')[['step', col]].mean().dropna()
    r = stats.linregress(fm[col], fm['step'])
    rho = stats.spearmanr(fm[col], fm['step'])
    return dict(n_families=len(fm), family_slope=r.slope, family_p=r.pvalue,
                family_spearman=rho.correlation, family_spearman_p=rho.pvalue)


def _groups(D):
    return [('RLS', D['fam'][D['fam'].cls == 'RLS'], m.Q1_COL['RLS'], m.Q1_LAB['RLS']),
            ('RIS', D['fam'][D['fam'].cls == 'RIS'], m.Q1_COL['RIS'], m.Q1_LAB['RIS']),
            ('Shuffled', D['shuf'], SHUF_COL, SHUF_LAB)]


# ---------------------------------------------------------------------------- drawing
def draw_panel_fig5(ax, D, key, fit='element'):
    """Figure 5 style (matches the step-vs-expression panels E/K drawn by fig_q1b): RLS and RIS only,
    legend '<class> (n=..), slope ..' at upper right, dashed zero line.
    fit='element': least-squares line through all elements (pooled; the original display).
    fit='family':  least-squares line through family means, i.e. the line family_test() tests; the
                   element points are still drawn and n counts families.  Within-family slopes carry
                   the shared bin-1 noise (negative by construction), so this is the line to show.
    NOTE (2026-10-10): shuffled controls are left out to match E/K; we may later add them to all four
    Figure 5 panels (D, E, J, K) -- draw_panel() below already draws them."""
    col, xlab = XDEF[key]
    for grp, s, colr, lab in _groups(D)[:2]:
        ax.scatter(s[col], s['step'], s=8, color=colr, alpha=0.4, lw=0)
        if fit == 'family':
            fm = s.groupby('locus')[['step', col]].mean().dropna()
            b1, b0 = slope(fm[col], fm['step'])
            xx = np.linspace(fm[col].quantile(0.02), fm[col].quantile(0.98), 50)
            n_lab = f'n={len(fm)} families'
        else:
            b1, b0 = slope(s[col], s['step'])
            xx = np.linspace(s[col].quantile(0.02), s[col].quantile(0.98), 50)
            n_lab = f'n={len(s)}'
        ax.plot(xx, b0 + b1 * xx, color=colr, lw=2.2, label=f'{lab} ({n_lab}), slope {b1:+.2f}')
    ax.axhline(0, color='#999', lw=0.8, ls='--')
    if key == 'late':
        ax.axvline(0, color='#999', lw=0.8, ls=':')
    ax.set_xlabel(xlab)
    ax.set_ylabel(f'Step = No MYT1L - {m.BIN1} (log2)')
    ax.legend(fontsize=7.8, frameon=False, loc='upper right')


def draw_panel(ax, D, key, split=None, legend=True, fit='element'):
    """Step vs x for RLS, RIS and shuffled; all-replicate least-squares line per group.
    `split`: optional {group: (slope, intercept)} of split-replicate fits drawn dashed (legacy).
    `fit`: 'element' = line through all elements (pooled); 'family' = line through family means,
    the slope family_test() tests (each shuffled control is its own family, so its line is unchanged)."""
    col, xlab = XDEF[key]
    handles = []
    for grp, s, colr, lab in _groups(D):
        z = 1 if grp == 'Shuffled' else 2
        ax.scatter(s[col], s['step'], s=6 if grp == 'Shuffled' else 8, color=colr,
                   alpha=0.35 if grp == 'Shuffled' else 0.4, lw=0, zorder=z)
        f = s.groupby('locus')[['step', col]].mean().dropna() if fit == 'family' else s
        b1, b0 = slope(f[col], f['step'])
        xx = np.linspace(f[col].quantile(0.02), f[col].quantile(0.98), 50)
        ax.plot(xx, b0 + b1 * xx, color=colr, lw=2.2, zorder=3)
        txt = f'{lab}: slope {b1:+.2f}'
        if split is not None:
            bs, b0s = split[grp]
            ax.plot(xx, b0s + bs * xx, color=colr, lw=2.2, ls='--', zorder=3)
            txt += f' | split {bs:+.2f}'
        handles.append(plt.Line2D([], [], color=colr, lw=2.2, marker='o', ms=4, label=txt))
    if split is not None:
        handles += [plt.Line2D([], [], color='#444', lw=2, label='all replicates'),
                    plt.Line2D([], [], color='#444', lw=2, ls='--', label='split-replicate (no shared noise)')]
    ax.axhline(0, color='#999', lw=0.8, ls=':')
    if key == 'late':
        ax.axvline(0, color='#999', lw=0.8, ls=':')
    ax.set_xlabel(xlab)
    ax.set_ylabel(f'Step = No MYT1L - {m.BIN1} (log2)')
    if legend:
        ax.legend(handles=handles, fontsize=7.8, frameon=False, loc='upper left')


# ---------------------------------------------------------------------------- legacy split-replicate fits
def _half_measures(full, ids):
    F = full.loc[ids]
    rfp, b11 = m.rep_cols(F, 'RFP'), m.rep_cols(F, 'bin1-1')
    reps = sorted(set(rfp) & set(b11), key=int)
    out = {}
    for h, R in (('A', reps[0::2]), ('B', reps[1::2])):
        step = np.nanmean(np.column_stack([F[rfp[r]] - F[b11[r]] for r in R]), axis=1)
        cm = pd.DataFrame({c: F[[m.rep_cols(F, c)[r] for r in R if r in m.rep_cols(F, c)]].mean(axis=1)
                           for c in m.BINS})
        out[h] = pd.DataFrame({'step': step, 'late_change': (cm['bin1-1'] - cm[LATE].mean(axis=1)).to_numpy(),
                               'bin_range': (cm.max(axis=1) - cm.min(axis=1)).to_numpy()}, index=F.index)
    return out


def split_fits(D, key):
    col = XDEF[key][0]
    res = {}
    for grp, s, _, _ in _groups(D):
        H = _half_measures(D['shuf_matrix'] if grp == 'Shuffled' else D['full'], s['ID'])
        x = np.r_[H['A'][col], H['B'][col]]
        y = np.r_[H['B']['step'], H['A']['step']]
        res[grp] = slope(x, y)
    return res


# ---------------------------------------------------------------------------- figures
def figure(datas, keys, fname, title, split=False, pdf=False, letters=False):
    fig, axes = plt.subplots(2, len(keys), figsize=(7 * len(keys), 11))
    for r, g in enumerate(m.GENOTYPES):
        for c, key in enumerate(keys):
            ax = axes[r, c]
            draw_panel(ax, datas[g], key, split=split_fits(datas[g], key) if split else None)
            ax.set_title(g, loc='left', fontsize=11, fontweight='bold')
    if title:
        fig.suptitle(title, fontsize=10.5, x=0.01, ha='left')
    fig.tight_layout(rect=[0, 0, 1, 0.95 if title else 0.97])
    if letters:                                   # A, B = WT (row 1); C, D = G527R (row 2)
        for ax, letter in zip(axes.flat, 'ABCD'):
            pos = ax.get_position()
            fig.text(pos.x0 - 0.06, pos.y1 + 0.025, letter, fontsize=16, fontweight='bold', va='bottom')
    p = os.path.join(m.FIG, fname)
    fig.savefig(p, dpi=160)
    if pdf:
        fig.savefig(p.replace('.png', '.pdf'))
    plt.close(fig)
    return p


def slope_table(datas):
    rows = []
    for g, D in datas.items():
        for key, (col, _) in XDEF.items():
            for grp, s, _, _ in _groups(D):
                b1, _ = slope(s[col], s['step'])
                rows.append(dict(genotype=g, x=key, group=grp, n_elements=len(s), slope_all_reps=b1,
                                 **family_test(s, col)))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(m.RES, 'Q1D_step_vs_change_slopes.csv'), index=False)
    return t


def main():
    datas = {g: load_change_data(g) for g in m.GENOTYPES}
    if '--legacy' in sys.argv:
        print('wrote', figure(datas, ['late', 'range'], 'Q1D_step_vs_change_legacy_splithalf.png',
                              'LEGACY: step vs change, all-replicate (solid) and split-replicate (dashed) fits',
                              split=True))
        return
    print(slope_table(datas).round(3).to_string(index=False))
    print('wrote', figure(datas, ['late', 'range'], 'Q1D_step_vs_change.png',
                          'Step vs change across the MYT1L positive bins (RIS and RLS motif families; shuffled '
                          'controls in grey). Lines: least squares, all replicates.'))
    print('wrote', figure(datas, ['basal', 'range'], 'FigS_step_vs_basal_and_range.png', None, pdf=True,
                          letters=True))


if __name__ == '__main__':
    main()
