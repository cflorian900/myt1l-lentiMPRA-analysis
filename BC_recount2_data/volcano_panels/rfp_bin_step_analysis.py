# -*- coding: utf-8 -*-
"""
RFP -> bin1-1 "step" analysis, by sequence type.
=================================================

For every element (DNA sequence) we have a normalized reporter-expression value
(shuffled-mean log2) in seven conditions: a baseline with ~no MYT1L (RFP) and six
GFP-sorted bins of increasing MYT1L (bin1-1 .. bin2-3).  MYT1L generally represses,
so expression tends to drop as MYT1L rises.

We quantify the single largest change -- the "step":

        step_i = expression_i(RFP) - expression_i(bin1-1)

computed per element (replicates averaged to a condition mean first), then averaged
within five sequence types:

    Unperturbed             native sequences that contain a MYT1L motif (CUT&RUN bound)
    Fully Perturbed         the same sequences with the motif scrambled out (0-intact)
    MYT1L-bound, no motif    native CUT&RUN-bound sequences that lack a MYT1L motif
    Open Chromatin Control   random open-chromatin control sequences
    Shuffled Control         di-nucleotide-shuffled negative controls (the normalizer).
                             NOTE: expression is shuffled-MEAN normalized, so this group
                             sits at ~0 by construction -- it is the built-in reference.

Statistics.  Every group-comparison panel in this script uses the SAME test stack:
one-way ANOVA across all five groups, then Tukey HSD post-hoc on ALL 10 group pairs.
Every pair is bracketed on the panel -- significant pairs get stars, non-significant
pairs get a grey "ns" bracket -- so a missing bracket never has to be read as "not
tested".  The 10 pairs cover both kinds of comparison the design asks for: each
sequence type vs the Shuffled Control normalizer, and the type-vs-type (within-type)
contrasts.

Tukey HSD assumes roughly equal variances, which is shaky here (n ranges 28..261 and
the spreads differ), so the console report also prints Welch (unequal-variance)
t-tests with Holm-Bonferroni correction across the same 10 pairs, plus Hedges' g
effect sizes.  The two corrections agree on which pairs are significant.

Outputs (written next to this script):
    myt1l_step_panels_CD.png    panels C (per-element step distributions: violins +
                                ANOVA/Tukey brackets) + D (bar summary, same stats)
    myt1l_step_explainer.png    full 4-panel explainer (A build-up -> D summary)
    myt1l_expression_by_type_per_condition.png
                                one violin panel per sorted condition (RFP, bin1-1 ..
                                bin2-3) showing raw reporter expression for every
                                sequence type, with ANOVA + all-pairs Tukey brackets

Run:  python rfp_bin_step_analysis.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
if __name__ == '__main__':
    matplotlib.use('Agg')      # only when run as a script; volcano_panels imports this
import matplotlib.pyplot as plt
from scipy import stats

# --- paths: inputs live next to this script, or in the shared dose_response dir
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
print(SCRIPT_DIR)

import sys; sys.path.insert(0, r"C:\Users\jdlab\Desktop\myt1l\lentiMPRA\sortSeq_all\all_posthoc_and_plotting\update_naming")
from gene_labels import gene_label, condition_label, relabel_conditions

DATA_DIR   = SCRIPT_DIR
OUT_DIR    = SCRIPT_DIR
# fallback search path, so the script runs whether the CSVs were copied next to it
# or left in the project-level dose_response folder
_FALLBACK_DIRS = [os.path.abspath(os.path.join(SCRIPT_DIR, '..', 'dose_response'))]

CONDS = ['RFP', 'bin1-1', 'bin1-2', 'bin1-3', 'bin2-1', 'bin2-2', 'bin2-3']
XLAB  = relabel_conditions(CONDS)


# --- helpers -----------------------------------------------------------------
def data_path(name):
    """Resolve an input CSV: DATA_DIR first, then the shared dose_response dir."""
    for d in [DATA_DIR] + _FALLBACK_DIRS:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError('%s not found in %s' % (name, [DATA_DIR] + _FALLBACK_DIRS))


def nint(element_id):
    """Number of intact MYT1L motifs parsed from the ID suffix (';0' or ';(a_b_..)')."""
    s = str(element_id)
    suf = s.rsplit(';', 1)[1] if ';' in s else '<none>'
    if suf == '0':
        return 0
    if suf.startswith('('):
        return suf.strip('()').count('_') + 1
    return -1


def condition_means(csv_name):
    """Average replicate columns to one mean per condition; index by element ID."""
    df = pd.read_csv(data_path(csv_name))
    reps = [c for c in df.columns if '_rep' in c]
    groups = {}
    for c in reps:
        groups.setdefault(c.split('_rep')[0], []).append(c)
    out = pd.DataFrame({k: df[v].mean(axis=1, skipna=True) for k, v in groups.items()})
    out.index = df['Unnamed: 0'].astype(str)
    return out.reindex(columns=CONDS)


def stars(p):
    return '***' if p < 1e-3 else '**' if p < 1e-2 else '*' if p < 0.05 else 'ns'


def load():
    """Return a list of (label, condition-mean sub-matrix, color) - one per group."""
    cm = condition_means('WT_Lib2_v9_minCount25.csv')                 # test + open chromatin
    ids = cm.index.to_series()
    oc_ids   = set(pd.read_csv(data_path('openChrom_v9_minCount25_minimalHill_data.csv'))
                   ['Unnamed: 0'].astype(str))
    nomotif  = set(pd.read_csv(data_path('WT_Lib2_v9_unperturbedNoMotif_minCount25.csv'))
                   ['Unnamed: 0'].astype(str))
    withmotif = set(pd.read_csv(data_path('WT_Lib2_v9_unperturbed_minCount25.csv'))
                    ['Unnamed: 0'].astype(str))
    ni = ids.map(nint)
    oc = ids.isin(oc_ids)
    cm_shuf = condition_means('shuffled_v9_minCount25_minimalHill_data.csv')  # separate file

    return [
        ('Unperturbed',            cm.loc[ids.isin(withmotif).values],   '#E8703A'),
        ('Fully Perturbed',        cm.loc[((~oc) & (ni == 0)).values],   '#7B4FA3'),
        ('MYT1L-bound, no motif',  cm.loc[ids.isin(nomotif).values],     '#159B9B'),
        ('Open Chromatin Control', cm.loc[oc.values],                    '#5FA8DC'),
        ('Shuffled Control',       cm_shuf,                              '#8C8C8C'),
    ]


def step_series(cmsub):
    """Per-element step = expression(RFP) - expression(bin1-1)."""
    return (cmsub['RFP'] - cmsub['bin1-1']).dropna()


def step_values(groups):
    """One array of per-element steps per group."""
    return [step_series(c).values for _, c, _ in groups]


def condition_values(groups, cond):
    """One array of per-element expression values per group, for a single condition."""
    return [c[cond].dropna().values for _, c, _ in groups]


def group_stats(groups):
    rows = []
    for name, cmsub, _ in groups:
        s = step_series(cmsub)
        rows.append(dict(group=name, n=len(s), step=s.mean(), se=s.sem(),
                         p=stats.ttest_1samp(s, 0).pvalue))
    return pd.DataFrame(rows)


# region shading: first two groups = MYT1L-site regions, the rest = no MYT1L motif
def _region_shading(ax, groups):
    ax.axvspan(-0.5, 1.5, color='#E8703A', alpha=0.06)
    ax.axvspan(1.5, len(groups) - 0.5, color='#159B9B', alpha=0.06)


# --- statistics --------------------------------------------------------------
def anova_tukey_data(data):
    """One-way ANOVA + Tukey HSD p-value matrix for a list of per-group arrays."""
    F, p = stats.f_oneway(*data)
    pmat = stats.tukey_hsd(*data).pvalue
    return F, p, pmat


def anova_tukey(groups):
    """One-way ANOVA across all groups + Tukey HSD matrix, on the RFP->bin1-1 step."""
    return anova_tukey_data(step_values(groups))


def _hedges_g(a, b):
    """Standardized mean difference (a - b) with the small-sample correction."""
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    d = (a.mean() - b.mean()) / sp
    return d * (1 - 3 / (4 * (na + nb) - 9))          # Hedges correction


def _holm(pvals):
    """Holm-Bonferroni step-down adjusted p-values (monotone, capped at 1)."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(running, 1.0)
    return adj


def _pairwise_from_data(names, data):
    """Every group pair: Tukey HSD (primary) + Welch t-test w/ Holm correction
    (unequal-variance backup, since group n and spread differ a lot) + Hedges' g."""
    _, _, pmat = anova_tukey_data(data)
    rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = data[i], data[j]
            t, p_welch = stats.ttest_ind(a, b, equal_var=False)
            rows.append(dict(i=i, j=j, a=names[i], b=names[j], n_a=len(a), n_b=len(b),
                             diff=a.mean() - b.mean(), g=_hedges_g(a, b),
                             p_tukey=pmat[i, j], t=t, p_welch_raw=p_welch))
    tab = pd.DataFrame(rows)
    tab['p_welch_holm'] = _holm(tab['p_welch_raw'].values)
    tab['sig'] = tab['p_tukey'].map(stars)
    return tab


def pairwise_table(groups):
    """All-pairs comparison table for the RFP -> bin1-1 step."""
    return _pairwise_from_data([g[0] for g in groups], step_values(groups))


def condition_pairwise(groups, cond):
    """All-pairs comparison table for raw expression within one sorted condition."""
    return _pairwise_from_data([g[0] for g in groups], condition_values(groups, cond))


# --- annotation primitives ---------------------------------------------------
def _bracket(ax, x1, x2, y, label, tick=0.007, fs=10, color='k', text_pad=0.001, lw=1.2):
    ax.plot([x1, x1, x2, x2], [y - tick, y, y, y - tick], lw=lw, color=color)
    ax.text((x1 + x2) / 2, y + text_pad, label, ha='center', va='bottom',
            fontsize=fs, color=color)


def _pack_rows(pairs, pad=0.46):
    """Greedy row assignment so non-overlapping brackets share a level.
    `pairs` is a list of (i, j, ...); pad is the horizontal clearance in x-units
    reserved around each bracket for its label."""
    rows = []                                          # rows[k] = list of (lo, hi) spans
    levels = []
    for i, j, *_ in pairs:
        lo, hi = i - pad, j + pad
        for k, occupied in enumerate(rows):
            if all(hi <= o_lo or lo >= o_hi for o_lo, o_hi in occupied):
                occupied.append((lo, hi)); levels.append(k); break
        else:
            rows.append([(lo, hi)]); levels.append(len(rows) - 1)
    return levels


def _annotate_pairs(ax, data, y0, dy, pad=0.46, fs_sig=10, fs_ns=7.4,
                    ns_pvalue=True, tick=None, lw=1.2):
    """Bracket EVERY group pair with its Tukey HSD p-value, packed into rows.

    This is the one annotation routine shared by the bar panel and every violin
    panel, so bars and violins always carry identical statistics: significant pairs
    get black star brackets, non-significant pairs get a grey "ns" bracket, and a
    missing bracket never has to be read as "not tested".  The 10 pairs include both
    each sequence type vs the Shuffled Control normalizer and the within-type
    (type-vs-type) contrasts.

    Returns the y coordinate just above the highest bracket row."""
    _, _, pmat = anova_tukey_data(data)
    pairs = [(i, j, float(pmat[i, j]))
             for i in range(len(data)) for j in range(i + 1, len(data))]
    pairs.sort(key=lambda t: (t[1] - t[0], t[0]))      # shorter spans lower
    levels = _pack_rows(pairs, pad=pad)
    tick = 0.24 * dy if tick is None else tick
    for (i, j, pv), lev in zip(pairs, levels):
        is_sig = pv < 0.05
        if is_sig:
            lab = stars(pv)
        elif ns_pvalue:
            # 3 decimals near the threshold so p=0.054 does not read as an exact 0.05
            lab = 'ns  p=%.2f' % pv if pv >= 0.1 else 'ns  p=%.3f' % pv
        else:
            lab = 'ns'
        _bracket(ax, i, j, y0 + lev * dy, lab,
                 tick=tick, text_pad=0.04 * dy,
                 fs=fs_sig if is_sig else fs_ns,
                 color='k' if is_sig else '#9A9A9A', lw=lw)
    return y0 + (max(levels) + 1) * dy


def _violin_points(ax, data, cols, seed=3, jitter=0.08, s=6,
                   body_alpha=0.35, point_alpha=0.35, mean_lw=2.4):
    """Violin per group + jittered per-element dots + a black group-mean bar."""
    rng = np.random.RandomState(seed)
    parts = ax.violinplot(data, positions=range(len(data)), showextrema=False, widths=0.8)
    for pc, c in zip(parts['bodies'], cols):
        pc.set_facecolor(c); pc.set_alpha(body_alpha); pc.set_edgecolor(c)
    for i, (d, c) in enumerate(zip(data, cols)):
        ax.scatter(np.full(len(d), i) + rng.uniform(-jitter, jitter, len(d)), d,
                   s=s, color=c, alpha=point_alpha, zorder=2)
        ax.plot([i - 0.2, i + 0.2], [d.mean(), d.mean()], color='k', lw=mean_lw, zorder=4)


def _draw_A(axA, groups, show_title=True, seed=3, compact=False):
    """A: 25 example sequences from the first group + its average, with the step arrow.
    Annotation heights are placed relative to the data so any genotype fits.
    compact=True: print-size marks, and the step label sits above the dotted baseline."""
    x = np.arange(len(CONDS))
    rng = np.random.RandomState(seed)
    sub = groups[0][1].reindex(columns=CONDS).dropna()
    samp = sub.iloc[rng.choice(len(sub), min(25, len(sub)), replace=False)]
    for _, row in samp.iterrows():
        axA.plot(x, row.values, color='#E8703A', alpha=0.16, lw=0.6 if compact else 1)
    mu = sub.mean().values
    axA.plot(x, mu, color='#A4471A', lw=1.6 if compact else 3, marker='o',   # dark Unperturbed orange
             ms=3 if compact else 6, label='group average', zorder=5)
    axA.plot([0, 1], [mu[0], mu[0]], color='#222', lw=1, ls=':', zorder=4)
    axA.annotate('', xy=(1, mu[1]), xytext=(1, mu[0]),
                 arrowprops=dict(arrowstyle='->', color='#222', lw=1.0 if compact else 1.9),
                 zorder=6)
    # axA.text(1.2, (mu[0] + mu[1]) / 2, 'the "step"\n= RFP - bin1-1', va='center',
    if compact:
        axA.text(1.15, mu[0], 'step = no MYT1L − MYT1L bin 1', va='bottom',
                 ha='left', fontsize=9.5, color='#222')
    else:
        axA.text(1.2, (mu[0] + mu[1]) / 2, 'no MYT1L - MYT1L bin 1', va='center',
                 ha='left', fontsize=9.5, color='#222', fontweight='bold')
    axA.set_xticks(x); axA.set_xticklabels(XLAB, rotation=30, ha='right')
    axA.set_ylabel('Reporter expression (log2)')
    if show_title:
        axA.set_title('A.  Each sequence is measured in every condition\n'
                      '(25 example “Unperturbed” sequences)',
                      loc='left', fontweight='bold', fontsize=11.5)
    lo, hi = np.nanmin(samp.values), np.nanmax(samp.values)
    span = hi - lo
    y_note = hi + 0.12 * span
    axA.set_ylim(top=hi + 0.42 * span)
    axA.annotate('RFP =\nbaseline\n(no MYT1L)', xy=(0, mu[0]), xytext=(0.1, y_note),
                 ha='left', va='bottom', fontsize=8.6, color='#666',
                 arrowprops=dict(arrowstyle='->', color='#aaa', lw=1))
    axA.text(3.9, y_note + 0.04 * span, 'increasing MYT1L →', fontsize=10,
             color='#666', ha='center')
    axA.legend(loc='lower left', fontsize=9)


def _draw_B(axB, groups, show_title=True, legend_fs=8.5, legend_kw=None, compact=False):
    """B: mean +/- SEM across conditions for every sequence type."""
    x = np.arange(len(CONDS))
    for name, cmsub, col in groups:
        g = cmsub.reindex(columns=CONDS); gmu = g.mean().values; se = g.sem().values
        lw = 2.4 if name != 'Shuffled Control' else 2.0
        if compact:
            lw *= 0.5
        ls = '-' if name != 'Shuffled Control' else '--'
        axB.plot(x, gmu, color=col, lw=lw, ls=ls, marker='o', ms=2.5 if compact else 5,
                 label=name)
        axB.fill_between(x, gmu - se, gmu + se, color=col, alpha=0.13)
    axB.axvspan(-0.15, 1.15, color='#000', alpha=0.05)
    axB.set_xticks(x); axB.set_xticklabels(XLAB, rotation=30, ha='right')
    axB.set_ylabel('Reporter expression (log2)')
    if show_title:
        axB.set_title('B.  Average of each sequence type\n'
                      '(shaded band = the RFP->bin1-1 step region)',
                      loc='left', fontweight='bold', fontsize=11.5)
    axB.legend(fontsize=legend_fs, **(legend_kw or {'loc': 'lower left'}))


def _draw_C(axC, groups, label_fs=9.5, show_title=True, compact=False):
    """compact=True: print-size marks, 'ns' without its p-value, wrapped group names."""
    names = [g[0] for g in groups]; cols = [g[2] for g in groups]
    data = step_values(groups)
    if compact:
        _violin_points(axC, data, cols, s=1.5, mean_lw=1.3)
    else:
        _violin_points(axC, data, cols)
    axC.axhline(0, color='#888', lw=0.7 if compact else 1, ls='--')

    # same test stack as the bar panel: ANOVA + all-pairs Tukey HSD brackets
    F, pA, _ = anova_tukey(groups)
    lo = min(d.min() for d in data); hi = max(d.max() for d in data)
    span = hi - lo
    top = _annotate_pairs(axC, data, y0=hi + 0.05 * span, dy=(0.075 if compact else 0.052) * span,
                          fs_ns=7.0, ns_pvalue=not compact, lw=0.6 if compact else 1.2)
    axC.set_ylim(lo - 0.10 * span, top + 0.03 * span)
    for i, d in enumerate(data):
        axC.text(i, lo - 0.045 * span, 'n=%d' % len(d), ha='center', va='top',
                 fontsize=7.6, color='#666')

    axC.set_xticks(range(len(names)))
    if compact:
        axC.set_xticklabels([n.replace(', ', ',\n').replace(' ', '\n', 1) if n != 'Shuffled Control'
                             else 'Shuffled\nControl' for n in names],
                            rotation=0, ha='center', fontsize=label_fs)
    else:
        axC.set_xticklabels(names, rotation=20, ha='right', fontsize=label_fs)
    # axC.set_ylabel('Step per sequence  (RFP - bin1-1)')
    axC.set_ylabel('Step per sequence\n(no MYT1L − MYT1L bin 1)' if compact
                   else 'Step per sequence  (no MYT1L - MYT1L bin 1)')
    if show_title:
        axC.set_title('C.  Every sequence has its own step\n'
                      '(dots = sequences, black bar = group mean, dashed = no change)\n'
                      f'ANOVA F={F:.1f}, p={pA:.0e}; all 10 Tukey HSD pairs bracketed',
                      loc='left', fontweight='bold', fontsize=11.2)


def _draw_D(axD, groups, label_fs=9.5):
    names = [g[0] for g in groups]; cols = [g[2] for g in groups]
    st = group_stats(groups)
    xb = np.arange(len(groups))
    _region_shading(axD, groups)
    axD.bar(xb, st['step'], yerr=st['se'], color=cols, alpha=0.9, capsize=5,
            edgecolor='k', linewidth=0.6)
    for i, r in st.iterrows():
        axD.text(i, max(r['step'], 0) + r['se'] + 0.004,
                 f"{r['step']:+.3f} (n={int(r['n'])})",
                 ha='center', va='bottom', fontsize=8.4)
    axD.axhline(0, color='k', lw=0.8)

    # one-way ANOVA + Tukey HSD post-hoc; bracket EVERY pair (significant or not)
    F, pA, _ = anova_tukey(groups)
    top = _annotate_pairs(axD, step_values(groups), y0=0.192, dy=0.030) + 0.038

    axD.set_ylim(-0.03, max(0.205, top))
    axD.set_xticks(xb); axD.set_xticklabels(names, rotation=20, ha='right', fontsize=label_fs)
    # axD.set_ylabel('Average step  (RFP - bin1-1)')no MYT1l - MYT1L bin 1
    axD.set_ylabel('Average step  (no MYT1l - MYT1L bin 1)')
    axD.set_title('D.  Average step, with one-way ANOVA + Tukey HSD post-hoc\n'
                  f'(ANOVA F={F:.1f}, p={pA:.0e}; all 10 pairwise Tukey comparisons '
                  'shown, *** p<0.001)',
                  loc='left', fontweight='bold', fontsize=11.2)
    axD.text(0.015, 0.975, 'every group pair is annotated; motif vs no-motif pairs are n.s.',
             transform=axD.transAxes, ha='left', va='top', fontsize=8.3,
             color='#777', style='italic')


# --- panels C + D (final deliverable) ---------------------------------------
# def make_panels_CD(groups, fname='myt1l_step_panels_CD.png'):
def make_panels_CD(groups, fname='myt1l_step_panels_CD.pdf'):
    plt.rcParams.update({'font.size': 11, 'figure.dpi': 140,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, (axC, axD) = plt.subplots(1, 2, figsize=(17.0, 8.8))
    _draw_C(axC, groups)
    _draw_D(axD, groups)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, fname)
    fig.savefig(path, dpi=170, bbox_inches='tight'); plt.close(fig)
    return path


# --- per-condition expression violins ---------------------------------------
# def make_condition_panels(groups, fname='myt1l_expression_by_type_per_condition.png'):
def make_condition_panels(groups, fname='myt1l_expression_by_type_per_condition.pdf'):
    """One violin panel per sorted condition: reporter expression of every sequence
    type, with one-way ANOVA and all-pairs Tukey HSD brackets between the types.

    Panels share a y-axis and a common bracket-ladder height, so the drop from the
    RFP baseline through the increasing-MYT1L bins is comparable across panels."""
    names = [g[0] for g in groups]; cols = [g[2] for g in groups]
    per_cond = {c: condition_values(groups, c) for c in CONDS}

    lo = min(v.min() for vs in per_cond.values() for v in vs)
    hi = max(v.max() for vs in per_cond.values() for v in vs)
    span = hi - lo
    y0, dy = hi + 0.05 * span, 0.052 * span

    plt.rcParams.update({'font.size': 11, 'figure.dpi': 140,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 4, figsize=(25.0, 15.0), sharey=True)

    top = y0
    for k, (ax, cond) in enumerate(zip(axes.flat, CONDS)):
        data = per_cond[cond]
        _region_shading(ax, groups)
        _violin_points(ax, data, cols, s=4.5, point_alpha=0.30)
        ax.axhline(0, color='#888', lw=1, ls='--')

        top = max(top, _annotate_pairs(ax, data, y0=y0, dy=dy,
                                       fs_sig=9.0, fs_ns=6.4))
        for i, d in enumerate(data):
            ax.text(i, lo - 0.045 * span, 'n=%d' % len(d), ha='center', va='top',
                    fontsize=7.2, color='#666')

        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=25, ha='right', fontsize=8.2)
        # RFP is the unsorted baseline, not one of the six GFP-sorted bins
        title = 'No MYT1L (RFP)' if cond == 'RFP' else 'MYT1L bin %d of %d' % (k, len(CONDS) - 1)
        ax.set_title(title, loc='left', fontweight='bold', fontsize=11.5)
        if k % 4 == 0:
            ax.set_ylabel('Reporter expression\n(log2, shuffled-mean normalized)')

    for ax in axes.flat[:len(CONDS)]:
        ax.set_ylim(lo - 0.11 * span, top + 0.03 * span)

    # the unused 8th slot carries the legend / reading guide
    axL = axes.flat[len(CONDS)]
    axL.axis('off')
    handles = [plt.Line2D([], [], marker='s', ls='', ms=12, color=c,
                          alpha=0.6, label=n) for n, c in zip(names, cols)]
    axL.legend(handles=handles, loc='upper left', fontsize=10.5, frameon=False,
               title='Sequence type', title_fontsize=11.5)
    axL.text(0.0, 0.58,
             'Each panel is one sorted condition, ordered left-to-right, top-to-bottom\n'
             'by increasing MYT1L (RFP = baseline, bin2-3 = highest).\n\n'
             'Violin = distribution across elements, dots = individual elements,\n'
             'black bar = group mean, dashed line = shuffled-control level (0).\n\n'
             'Brackets: one-way ANOVA across all five types, then Tukey HSD on\n'
             'ALL 10 type-vs-type pairs. That covers both each type vs the\n'
             'Shuffled Control normalizer and the within-type contrasts.\n'
             'Black stars = significant (*** p<0.001, ** p<0.01, * p<0.05);\n'
             'grey "ns p=..." = tested but not significant (Tukey p shown).\n'
             'Per-panel ANOVA F/p, plus Welch/Holm and Hedges g for every\n'
             'pair, are printed to the console.\n\n'
             'Shading: orange = types carrying a MYT1L site region,\n'
             'teal = types with no MYT1L motif.',
             transform=axL.transAxes, ha='left', va='top', fontsize=9.2, color='#444')

    fig.suptitle('Reporter expression by sequence type, in each sorted condition\n'
                 '(one-way ANOVA + Tukey HSD post-hoc between every sequence type)',
                 fontsize=15.5, fontweight='bold', y=0.998)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    path = os.path.join(OUT_DIR, fname)
    fig.savefig(path, dpi=150, bbox_inches='tight'); plt.close(fig)
    return path


# --- full 4-panel explainer (A build-up -> D summary) ------------------------
# def make_full_figure(groups, fname='myt1l_step_explainer.png'):
def make_full_figure(groups, fname='myt1l_step_explainer.pdf'):
    plt.rcParams.update({'font.size': 11, 'figure.dpi': 140,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 13.2))
    axA, axB, axC, axD = axes.flat

    _draw_A(axA, groups)
    _draw_B(axB, groups)

    _draw_C(axC, groups, label_fs=8.6)
    _draw_D(axD, groups, label_fs=8.6)

    fig.suptitle('How the MYT1L "step" is measured, and how it differs by sequence type',
                 fontsize=14.5, fontweight='bold', y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    path = os.path.join(OUT_DIR, fname)
    fig.savefig(path, dpi=165, bbox_inches='tight'); plt.close(fig)
    return path


def _print_pairwise(tab, indent='  '):
    for _, r in tab.iterrows():
        print(f"{indent}{r['a']:24s} vs {r['b']:24s}  "
              f"diff={r['diff']:+.4f}  g={r['g']:+.2f}  "
              f"Tukey p={r['p_tukey']:.2e} {r['sig']:>3}  "
              f"| Welch p={r['p_welch_raw']:.2e} -> Holm {r['p_welch_holm']:.2e} "
              f"{stars(r['p_welch_holm'])}")


if __name__ == '__main__':
    groups = load()
    print(group_stats(groups).to_string(index=False))
    F, pA, _ = anova_tukey(groups)
    print(f'\nOne-way ANOVA on the RFP -> bin1-1 step:  F={F:.2f}  p={pA:.2e}')
    print('\nAll pairwise comparisons on the step '
          '(Tukey HSD = primary; Welch t + Holm = unequal-variance backup):')
    _print_pairwise(pairwise_table(groups))

    print('\n' + '=' * 78)
    print('Reporter expression by sequence type, WITHIN each sorted condition')
    print('=' * 78)
    for cond in CONDS:
        Fc, pc, _ = anova_tukey_data(condition_values(groups, cond))
        print(f'\n{cond}:  one-way ANOVA F={Fc:.2f}  p={pc:.2e}')
        _print_pairwise(condition_pairwise(groups, cond))

    print('\nwrote', make_panels_CD(groups))
    print('wrote', make_condition_panels(groups))
    print('wrote', make_full_figure(groups))
