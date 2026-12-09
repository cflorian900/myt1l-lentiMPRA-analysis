# -*- coding: utf-8 -*-
"""
Created on Tue Mar  3 09:24:48 2026

@author: cflor
"""

import os
import pandas as pd
import numpy as np
from scipy.stats import kruskal, pearsonr, spearmanr, fisher_exact, mannwhitneyu
from scipy.stats import f_oneway, levene
from scipy.stats import linregress
import matplotlib
# matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import seaborn as sns
from itertools import product as iterproduct
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# ── Optional heavy dependencies ──────────────────────────────────────────────
try:
    from matplotlib_venn import venn2
    HAS_VENN = True
except ImportError:
    HAS_VENN = False
    print("matplotlib_venn not found — Venn diagrams will be skipped.")

try:
    from Bio.Seq import Seq
    from Bio import SeqUtils, motifs as bio_motifs
    HAS_BIO = True
except ImportError:
    HAS_BIO = False
    print("Biopython not found — motif scoring from FASTA will be skipped.")

try:
    import statsmodels.api as sm
    from statsmodels.formula.api import ols
    from statsmodels.stats.anova import anova_lm
    from statsmodels.stats.multicomp import pairwise_tukeyhsd
    HAS_SM = True
except ImportError:
    HAS_SM = False
    print("statsmodels not found — OLS/ANOVA will be skipped.")
#%%
# DATA_DIR = 'C:/Users/cflor/Desktop/Jiayang_data/new_cutnrun/mall'
DATA_DIR = 'C:/Users/jdlab/Desktop/myt1l/lentiMPRA/sortSeq_all/all_posthoc_and_plotting/cutnrun_for_manuscript/Mall'

def count_motif(seq_arr, motif):
    """
    Count occurrences of `motif` in each sequence using BioPython SeqUtils.
    Returns (counts_list, positions_list).
    NOTE: uses uppercase sequences to avoid soft-masked lower-case mismatches.
    """
    if not HAS_BIO:
        return [np.nan] * len(seq_arr), [[] for _ in seq_arr]
    motif_count, motif_position = [], []
    for seq in seq_arr:
        res = SeqUtils.nt_search(str(seq).upper(), motif)
        res.pop(0)          # first element is the search string
        motif_count.append(len(res))
        motif_position.append(res)
    return motif_count, motif_position


def load_fasta_as_dict(fa_path):
    """Load a FASTA file into {header: sequence} dict."""
    fa = np.loadtxt(fa_path, dtype=object)
    ids  = fa[0::2]   # headers
    seqs = fa[1::2]   # sequences
    return dict(zip(ids, seqs))


def attach_sequences(df, fa_dict):
    """
    Attach sequences to a DataFrame by matching fasta_id column to fa_dict keys.
    Returns df with new 'seq' column.
    BUG FIX: original used nested loop O(n²); replaced with O(n) dict lookup.
    """
    df = df.copy()
    df['fasta_id'] = [
        f'>{chrom}:{start}-{end}'
        for chrom, start, end in zip(df['Chr'], df['Start'], df['End'])
    ]
    df['seq'] = df['fasta_id'].map(fa_dict)
    n_missing = df['seq'].isna().sum()
    if n_missing > 0:
        print(f"  WARNING: {n_missing} peaks had no matching FASTA sequence.")
    return df


def score_motif(seq_series, pssm, threshold):
    """
    Count PSSM hits above threshold for each sequence.
    Returns list of counts.
    """
    if not HAS_BIO:
        return [np.nan] * len(seq_series)
    counts = []
    for seq in seq_series:
        hits = [s for _, s in pssm.search(str(seq), threshold=threshold)]
        counts.append(len(hits))
    return counts
def add_logfc_abs(df, col):
    """Add absolute logFC column."""
    df = df.copy()
    df['abs_logFC'] = df[col].abs()
    return df

#%%
# ═══════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════════
os.chdir(DATA_DIR)

# ── Load FASTA sequences ──────────────────────────────────────────────────────
print("Loading FASTA files...")
mall_fa_dict  = load_fasta_as_dict('mod_bed_shrna.fa')

# ── Load CSV data ─────────────────────────────────────────────────────────────
print("Loading CSV data...")

mall_data  = pd.read_csv('mod_bed_df_all_perc_logFC_shrna.csv')

print(f"  Adult PFC peaks loaded: {mall_data.shape[0]}")

mall_data  = attach_sequences(mall_data,  mall_fa_dict)

# ── PSSM construction ─────────────────────────────────────────────────────────
print("Building MYT1L PSSM...")
MOTIF_PSSM_QUANTILE = 0.5   # 50th %ile of flanking-nt scores as PSSM threshold
myt1l_motif_raw = pd.read_csv('myt1l_motif.txt', header=None, sep='\t')
counts_dict = {
    'A': myt1l_motif_raw[0].tolist(),
    'C': myt1l_motif_raw[1].tolist(),
    'G': myt1l_motif_raw[2].tolist(),
    'T': myt1l_motif_raw[3].tolist()
}
motif_obj  = bio_motifs.Motif(counts=counts_dict)
pssm       = motif_obj.pssm
consensus  = motif_obj.consensus

# FIX: use itertools.product (full Cartesian product) not combinations
# Original used combinations which gave C(8,2)=28 pairs, missing same-nt flanks (AA, CC…)
nt_combos  = list(iterproduct(['A', 'G', 'C', 'T'], ['A', 'G', 'C', 'T']))
core_motif = 'AAGTT'
flanked_seqs = [f'{l}{core_motif}{r}' for l, r in nt_combos]   # 16 seqs

scores = []
for fseq in flanked_seqs:
    for _, score in pssm.search(Seq(fseq), threshold=0.0):
        scores.append(score)

motif_threshold = np.quantile(scores, MOTIF_PSSM_QUANTILE)
print(f"  PSSM threshold ({MOTIF_PSSM_QUANTILE:.0%} quantile): {motif_threshold:.3f}")
print(f"  Max consensus score: {pssm.calculate(consensus):.3f}")

# Add motif scores
mall_data['scored_motif_count']  = score_motif(mall_data['seq'],  pssm, motif_threshold)

# Simple 5-nt motif counts (already in CSVs, but recalculate to attach positions)
ad_mc,   ad_mp   = count_motif(mall_data['seq'],  'AASTT')
mall_data['motif_position']  = ad_mp

mall_genes = (mall_data.sort_values('Gene Name')
               .drop_duplicates(subset='Gene Name', keep='first'))
#%%
# for Mall data, need to make log2FC for overexpression and shrna
# formula: log2(control/experimental)
# for overexpression, using MYT1L overexpression only (not BAM factors)
# for knock down, using average of the two shRNAs
mall_data['OE_log2FC'] = np.log2(mall_data['MEFs+Myt1l_48hrs_FPKM']/mall_data['MEFs_rtTA_FPKM'])
mall_data['shRNA_log2FC'] = np.log2(mall_data['Hippo_shRNA_Myt1l_avg_FPKM']/mall_data['Hippo_shRNAcontrol_FPKM'])
# BUG FIX: replace inf/-inf on mall_data itself immediately after log2 computation.
# Previously this was only done on a downstream copy (plot_df), so every subsequent
# block that rebuilt plot_df from mall_data re-introduced inf values — causing OLS
# to produce NaN coefficients even when data=plot_df was passed.
mall_data.replace([np.inf, -np.inf], np.nan, inplace=True)

activator_repressor_OE = []
activator_repressor_shrna = []
for i1, i2 in zip(mall_data['OE_log2FC'], mall_data['shRNA_log2FC']):
    if i1 > 0.1 and i2 < -0.1:
        activator_repressor_OE.append(1)
        activator_repressor_shrna.append(1)
    elif i1 < -0.1 and i2 > 0.1:
        activator_repressor_OE.append(-1)
        activator_repressor_shrna.append(-1)
    else:
        activator_repressor_OE.append(0)
        activator_repressor_shrna.append(0)

mall_data['activator_repressor_OE'] = activator_repressor_OE
mall_data['activator_repressor_shRNA'] = activator_repressor_shrna

activator_repressor_match = []
for idx in mall_data.index:
    # BUG FIX: use .loc[idx] not .iloc[idx] — iloc uses positional integers, so if the
    # DataFrame index is non-contiguous (e.g. after any upstream filtering) iloc[idx]
    # silently reads the wrong row.  .loc[idx] always matches by label.
    if mall_data.loc[idx, 'activator_repressor_OE'] == mall_data.loc[idx, 'activator_repressor_shRNA']:
        activator_repressor_match.append('match')
    else:
        activator_repressor_match.append('mismatch')
mall_data['activator_repressor_match'] = activator_repressor_match

#%%
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# ── Panel A: OE vs shRNA scatter ───────────────────────────────────────────────
plot_df = mall_data.dropna(subset=['OE_log2FC', 'shRNA_log2FC']).copy()
plot_df.replace([np.inf, -np.inf], np.nan, inplace=True)  # belt-and-suspenders; inf already removed from mall_data above
plot_df = plot_df.dropna()
# subset matching direction of effect
# plot_df = plot_df[plot_df['activator_repressor_match'] == 'match']
# actually, OE and shRNA should already match in this regard with the
# way the block above is written

colors_ar = plot_df['activator_repressor_OE'].map(
    {1: '#E8491D', -1: '#2166AC', 0: '#888888'}).fillna('#CCCCCC')

axes[0].scatter(plot_df['OE_log2FC'], plot_df['shRNA_log2FC'],
                c=colors_ar, alpha=0.6, s=20, linewidths=0)

lim = max(plot_df['OE_log2FC'].abs().max(),
          plot_df['shRNA_log2FC'].abs().max()) * 1.1
axes[0].plot([lim, -lim], [-lim, lim],   'k--', linewidth=1, label='y = -x (additive)')
# axes[0].plot([lim, -lim], [-2*lim, 2*lim], color='grey', linestyle=':', linewidth=1, label='y = -2x')
axes[0].set_xlim(-lim, lim)
# axes[0].set_ylim(-2*lim, 2*lim)
axes[0].set_ylim(-lim, lim)
axes[0].set_xlabel('logFC (OE)')
axes[0].set_ylabel('logFC (shRNA)')
# axes[0].set_title('Dose-Response: Het vs Hom logFC\n(E14 CUT&RUN-bound genes)')
axes[0].axhline(0, color='black', linewidth=0.5)
axes[0].axvline(0, color='black', linewidth=0.5)

r, p = pearsonr(plot_df['OE_log2FC'], plot_df['shRNA_log2FC'])
# Place r/p in axes-fraction coords so it never overlaps data
axes[0].text(0.65, 0.93, f'r = {r:.3f}, p = {p:.2e}',
             transform=axes[0].transAxes, fontsize=9,
             bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.7, ec='none'))

legend_elements = [
    mpatches.Patch(color='#E8491D', label='Activator (OE and shRNA)'),
    mpatches.Patch(color='#2166AC', label='Repressor (OE and shRNA)'),
    Line2D([0], [0], color='k',    linestyle='--', label='y = -x'),
    # Line2D([0], [0], color='grey', linestyle=':',  label='y = 2x'),
]
axes[0].legend(handles=legend_elements, fontsize=8, loc='lower left')

# ── Panel B: Bar plot with FIXED p-value annotation ──────────────────────────
melted = mall_data[['OE_log2FC', 'shRNA_log2FC', 'activator_repressor_OE']].copy()
# melted['ar_label']    = melted['activator_repressor_OE'].map(
#     {1: 'Activator', -1: 'Repressor', 0: 'Neutral'})
melted['ar_label']    = melted['activator_repressor_OE'].map(
    {1: 'Activator', -1: 'Repressor'})
melted['|logFC| OE'] = melted['OE_log2FC'].abs()
melted['|logFC| shRNA'] = melted['shRNA_log2FC'].abs()
melted_long = melted[['ar_label', '|logFC| OE', '|logFC| shRNA']].melt(
    id_vars='ar_label', var_name='Genotype', value_name='|logFC|')

# order = ['Activator', 'Repressor', 'Neutral']
order = ['Activator', 'Repressor']
ax    = axes[1]

sns.barplot(data=melted_long, x='ar_label', y='|logFC|', hue='Genotype',
            palette=['#F4A460', '#C0392B'], ax=ax, capsize=0.1,
            order=order, err_kws={'linewidth': 1.5})

# FIX: read bar heights from rendered patch objects, not from raw data.
# seaborn draws hue[0] patches first (all groups), then hue[1].
# Filter out zero-height patches (error bar artifacts in some seaborn versions).
bar_patches = [p for p in ax.patches if p.get_height() > 1e-6]
n_groups    = len(order)
het_bars    = bar_patches[:n_groups]
hom_bars    = bar_patches[n_groups:2*n_groups]

ax.set_ylim(bottom=0)
fig.canvas.draw()  # finalise layout so ylim is accurate before reading it

for i, grp in enumerate(order):
    sub = melted[melted['ar_label'] == grp]
    if len(sub) < 4:
        continue
    _, pval = mannwhitneyu(sub['|logFC| OE'], sub['|logFC| shRNA'],
                            alternative='two-sided')

    # Heights from rendered bars (mean values in axis data coords)
    h_het  = het_bars[i].get_height() if i < len(het_bars) else 0
    h_hom  = hom_bars[i].get_height() if i < len(hom_bars) else 0
    bar_top = max(h_het, h_hom)

    # Offset = 3% of current y-range — scale-agnostic
    y_offset = (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.03

    stars = '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else 'ns'
    ax.text(i, bar_top + y_offset,
            f'{stars}\np={pval:.3f}',
            ha='center', va='bottom', fontsize=8, linespacing=1.3)

# Add headroom above annotations so tight_layout has room to breathe
ax.set_ylim(top=ax.get_ylim()[1] * 1.22)
# ax.set_title('Mean |logFC| by Genotype and Function\n(E14)')
ax.set_xlabel('MYT1L Function at Peak')
ax.set_ylabel('Mean |logFC| ± SEM')
plt.show()
# plt.suptitle('MYT1L Acts Dose-Dependently at Bound Promoters',
#              fontsize=13, fontweight='bold')

#%%
dr_df = plot_df.dropna(
    subset=['OE_log2FC', 'shRNA_log2FC', 'motif_count']
).copy()

dr_df['ar_label'] = dr_df['activator_repressor_OE'].map(
    {1: 'Activator', -1: 'Repressor', 0: 'Neutral'})
dr_df['|logFC| OE'] = dr_df['OE_log2FC'].abs()
dr_df['|logFC| shRNA'] = dr_df['shRNA_log2FC'].abs()
dr_df['dose_ratio']  = (dr_df['|logFC| shRNA'] / dr_df['|logFC| OE']
                        .replace(0, np.nan))  # Hom effect / Het effect (>1 = super-additive)

# Motif count bin: low (0-1), medium (2-3), high (4+)
def _motif_bin(n):
    if n == 0:   return '0'
    if n == 1:   return '1'
    if n == 2:   return '2'
    elif n == 3: return '3'
    else:        return '(≥4)'

dr_df['motif_bin'] = dr_df['motif_count'].apply(_motif_bin)
MOTIF_BIN_ORDER = ['0', '1', '2', '3', '(≥4)']

PAL_DOSE   = {'|logFC| OE': '#F4A460', '|logFC| shRNA': '#C0392B'}
PAL_AR     = {1: '#E8491D', -1: '#2166AC', 0: '#888888'}
PAL_AR_LBL = {'Activator': '#E8491D', 'Repressor': '#2166AC', 'Neutral': '#888888'}
AR_ORDER   = ['Activator', 'Repressor', 'Neutral']

fig, axes = plt.subplots(1, 5, figsize=(28, 6), sharey=True, sharex=True)

for ax, mbin in zip(axes, MOTIF_BIN_ORDER):
    sub = dr_df[dr_df['motif_bin'] == mbin].copy()
    n   = len(sub)

    colors_ar = sub['activator_repressor_shRNA'].map(PAL_AR).fillna('#CCCCCC')
    ax.scatter(sub['OE_log2FC'], sub['shRNA_log2FC'],
               c=colors_ar, alpha=0.6, s=20, linewidths=0)

    lim = max(dr_df['OE_log2FC'].abs().max(),
              dr_df['shRNA_log2FC'].abs().max()) * 1.1
    ax.plot([lim, -lim], [-lim, lim],   'k--', linewidth=1,   label='y = x (additive)')
    ax.plot([lim, -lim], [-2*lim, 2*lim], color='grey', linestyle=':', linewidth=1, label='y = 2x')
    ax.axhline(0, color='black', linewidth=0.5)
    ax.axvline(0, color='black', linewidth=0.5)
    ax.set_xlim(-lim, lim);  ax.set_ylim(-lim, lim)
    ax.set_xlabel('logFC (OE)')
    ax.set_title(f'Motif count: {mbin}\n(n = {n})')

    if len(sub) >= 5:
        r, p = pearsonr(sub['OE_log2FC'], sub['shRNA_log2FC'])
        ax.text(0.6, 0.93, f'r = {r:.3f}, p = {p:.2e}',
                transform=ax.transAxes, fontsize=8,
                bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.7, ec='none'))

axes[0].set_ylabel('logFC (shRNA)')

legend_elements = [
    mpatches.Patch(color='#E8491D', label='Activator (OE and shRNA)'),
    mpatches.Patch(color='#2166AC', label='Repressor (OE and shRNA)'),
    Line2D([0], [0], color='k',    linestyle='--', label='y = -x'),
    Line2D([0], [0], color='grey', linestyle=':',  label='y = -2x'),
]
axes[2].legend(handles=legend_elements, fontsize=8, loc='lower left')

#%%
# running with abs(exp) shows that the absolute expression is not a result of motif count
# the relationship is largely driven by repressors (i.e. plot_df[plot_df.activator_repressor_OE == -1])

# plot_df['OE_log2FC'] = abs(plot_df.OE_log2FC).copy()
# plot_df = plot_df[plot_df.activator_repressor_OE == 1]
# plot_df = plot_df[plot_df.activator_repressor_OE == -1]
# plot_df = plot_df[plot_df.activator_repressor_shRNA == 1]
# plot_df = plot_df[plot_df.activator_repressor_shRNA == -1]

fig, axes = plt.subplots(1, 2, figsize=(18, 5))

for ax, df, logfc_col, title in [
    (axes[0], plot_df, 'OE_log2FC', 'OE'),
    (axes[1], plot_df, 'shRNA_log2FC', 'shRNA'),
]:
    plot_df = df.dropna(subset=['motif_count', logfc_col]).copy()
    plot_df = plot_df[plot_df['motif_count'] <= 4]  # cap for display
    plot_df['motif_count_str'] = plot_df['motif_count'].astype(str)  # categorical for swarmplot

    # Swarm plot of raw data points (replaces scatter)
    # sns.swarmplot(data=plot_df, x='motif_count', y=logfc_col,
    #               color='steelblue', alpha=0.7, size=5, ax=ax)
    sns.violinplot(data=plot_df, x='motif_count', y=logfc_col,
                  color='steelblue', alpha=0.7, ax=ax)

    # Median per motif count
    medians = plot_df.groupby('motif_count')[logfc_col].median()
    ax.plot(medians.index, medians.values, 'r-o', linewidth=2, markersize=5,
            label='Median logFC')

    # OLS regression + stats
    # BUG FIX: was `data=mall_data` — mall_data contains rows where OE_log2FC /
    # shRNA_log2FC may be -inf/inf (from log2 of zero FPKM), which propagate to
    # NaN in all OLS coefficients. Must use the locally cleaned plot_df instead.
    model = ols(f'{logfc_col} ~ motif_count', data=plot_df).fit()
    x_range = np.linspace(plot_df['motif_count'].min(),
                          plot_df['motif_count'].max(), 100)
    y_pred  = model.params['Intercept'] + model.params['motif_count'] * x_range
    ax.plot(x_range, y_pred, 'k--', linewidth=1.5,
            label=f'OLS: β={model.params["motif_count"]:.3f}, '
                  f'p={model.pvalues["motif_count"]:.3f}')

    ax.axhline(0, color='grey', linewidth=0.5)
    ax.set_xticks(range(5))
    ax.set_xlabel('MYT1L Motif Count')
    ax.set_ylabel('logFC')
    ax.set_title(f'{title}')
    ax.legend(fontsize=7)

# plt.suptitle('Motif Count vs Transcriptional Effect\n(note: small effect size expected — '
#              'motif count is a proxy for binding)',
#              fontsize=11, fontweight='bold')

#%%
# stacked bar chart for percent of promoters meeting motif count cutoffs
# shows MYT1L function at each level

# ── Build per-element long-form data and percent summary ─────────────────────
perc_act  = []
perc_rep  = []
exp_rows  = []   # raw (not averaged) expression values for boxplot

for mbin in MOTIF_BIN_ORDER:
    sub = dr_df[dr_df['motif_bin'] == mbin].copy()
    sub = sub.loc[(sub['activator_repressor_shRNA'] == 1) | (sub['activator_repressor_shRNA'] == -1)]
    n   = len(sub)

    perc_act.append(round((len(sub[sub['activator_repressor_shRNA'] == 1]) / n) * 100, 2))
    perc_rep.append(round((len(sub[sub['activator_repressor_shRNA'] == -1]) / n) * 100, 2))

    for _, row in sub.iterrows():
        ar_label = 'Activator' if row['activator_repressor_shRNA'] == 1 else 'Repressor'
        exp_rows.append({
            'motif_bin':  mbin,
            'AR':         ar_label,
            'assay':      'OE',
            '|logFC|':    abs(row['OE_log2FC']),
        })
        exp_rows.append({
            'motif_bin':  mbin,
            'AR':         ar_label,
            'assay':      'shRNA',
            '|logFC|':    abs(row['shRNA_log2FC']),
        })

exp_df = pd.DataFrame(exp_rows)
# hue key combining assay × AR for boxplot grouping
exp_df['group'] = exp_df['assay'] + ' ' + exp_df['AR']

# ── Plot 1: Stacked percent bar chart ────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 5))

ind   = np.arange(len(MOTIF_BIN_ORDER))
width = 0.6

ax.bar(ind, perc_act, width, color='#E8491D', label='% Activator')
ax.bar(ind, perc_rep, width, color='#2166AC', bottom=perc_act, label='% Repressor')

ax.set_ylabel('% Activator or Repressor')
ax.set_xlabel('Motif Count (bin)')
ax.set_xticks(ind)
ax.set_xticklabels(MOTIF_BIN_ORDER)
ax.set_yticks(np.arange(0, 110, 25))
ax.set_ylim(0, 100)
ax.legend(loc='upper left', fontsize=9)
ax.set_title('Activator / Repressor Percent by Motif Count')
plt.tight_layout()
# plt.show()

# ═══════════════════════════════════════════════════════════════════════════════
# ANOVA: does MYT1L motif count affect expression magnitude (|logFC|)?
# ═══════════════════════════════════════════════════════════════════════════════
def motif_count_anova(df, groups, value_col='|logFC|', bin_col='motif_bin',
                      bin_order=None, min_n=3, post_hoc=True, verbose=True):
    """
    One-way ANOVA of |logFC| across motif-count bins, run SEPARATELY within each
    assay x class group (e.g. 'OE Repressor').

    Why separate: each element contributes both an OE and an shRNA row, so the
    two assays are paired, not independent -- pooling them into one ANOVA would
    violate the independence assumption. Activator/Repressor are defined by the
    sign of the effect, so they are also kept apart.

    Per group reports:
        F, p        classical one-way ANOVA (scipy.f_oneway)
        eta_sq      effect size = SS_between / SS_total
        levene_p    variance-homogeneity check (<0.05 -> prefer Kruskal)
        kruskal_p   rank-based backup (no normality assumption)
        tukey       pairwise HSD post-hoc (only if omnibus p < 0.05)
    Returns dict: group -> results dict (or None if too few bins).
    """
    if bin_order is None:
        bin_order = list(pd.unique(df[bin_col]))

    results = {}
    for g in groups:
        sub = df[df['group'] == g]
        samples, labels, ns = [], [], []
        for b in bin_order:
            v = sub.loc[sub[bin_col] == b, value_col].dropna().values
            if len(v) >= min_n:
                samples.append(v); labels.append(b); ns.append(len(v))
        if len(samples) < 2:
            results[g] = None
            if verbose:
                print(f'\n-- {g} -- skipped (fewer than 2 bins with n >= {min_n})')
            continue

        F, p    = f_oneway(*samples)
        H, p_kw = kruskal(*samples)
        try:
            _, p_lev = levene(*samples, center='median')
        except Exception:
            p_lev = np.nan

        allv   = np.concatenate(samples)
        grand  = allv.mean()
        ss_bet = sum(len(s) * (s.mean() - grand) ** 2 for s in samples)
        ss_tot = ((allv - grand) ** 2).sum()
        eta_sq = ss_bet / ss_tot if ss_tot > 0 else np.nan

        res = dict(F=F, p=p, eta_sq=eta_sq, levene_p=p_lev, kruskal_p=p_kw,
                   bins=labels, n=ns, df_between=len(samples) - 1,
                   df_within=len(allv) - len(samples), tukey=None)

        if post_hoc and HAS_SM and p < 0.05:
            long = pd.DataFrame({
                value_col: allv,
                bin_col:   np.concatenate([[l] * len(s)
                                           for l, s in zip(labels, samples)])
            })
            res['tukey'] = pairwise_tukeyhsd(long[value_col], long[bin_col],
                                             alpha=0.05)
        results[g] = res

        if verbose:
            print(f'\n-- {g} --  (n per bin: ' +
                  ', '.join(f'{l}:{n}' for l, n in zip(labels, ns)) + ')')
            print(f'   ANOVA   F({res["df_between"]},{res["df_within"]}) = {F:.3f}, '
                  f'p = {p:.3g},  eta^2 = {eta_sq:.4f}')
            flag = '   [unequal variances -- prefer Kruskal]' \
                   if (p_lev == p_lev and p_lev < 0.05) else ''
            print(f'   Levene  p = {p_lev:.3g}{flag}')
            print(f'   Kruskal H = {H:.3f}, p = {p_kw:.3g}')
            if res['tukey'] is not None:
                print(res['tukey'])
    return results


def _p_stars(p):
    return ('****' if p < 1e-4 else '***' if p < 1e-3 else
            '**'   if p < 1e-2 else '*'   if p < 0.05 else 'n.s.')


def annotate_motif_anova(ax, df, groups, bin_order, value_col='|logFC|',
                         x=0.01, y=0.98, ha='left', **kw):
    """Run motif_count_anova and stamp F / p / eta^2 for each group onto `ax`."""
    res = motif_count_anova(df, groups, value_col=value_col,
                            bin_order=bin_order, **kw)
    lines = []
    for g in groups:
        r = res.get(g)
        if r is None:
            lines.append(f'{g}: n/a')
        else:
            lines.append(f'{g}: p={r["p"]:.2g} {_p_stars(r["p"])}'
                         # f'{g}: F({r["df_between"]},{r["df_within"]})={r["F"]:.2f}, '
                         # f'p={r["p"]:.2g} {_p_stars(r["p"])}, '
                         # f'eta^2={r["eta_sq"]:.3f}')
                         )
        ax.text(x, y, 'One-way ANOVA (|logFC| ~ motif bin)\n' + '\n'.join(lines),
            transform=ax.transAxes, va='top', ha=ha, fontsize=7.5,
            bbox=dict(boxstyle='round', fc='white', ec='0.7', alpha=0.85))
    return res


def connect_box_medians(ax, df, x_order, hue_order, colors,
                        x_col='motif_bin', y_col='|logFC|', hue_col='group',
                        total_width=0.8, lw=1.4, marker='o', ms=4, min_n=1):
    """
    Draw a dotted line through the box medians of each hue series.

    Reproduces seaborn's dodge geometry: with `n` hues sharing `total_width`,
    the i-th box sits at  x + (i - (n-1)/2) * total_width/n.  Bins with fewer
    than `min_n` observations are skipped, and the line breaks there (NaN)
    rather than interpolating across a missing bin.
    """
    n_hue = len(hue_order)
    step  = total_width / n_hue
    for i, h in enumerate(hue_order):
        offset = (i - (n_hue - 1) / 2) * step
        xs, ys = [], []
        for j, b in enumerate(x_order):
            v = df.loc[(df[hue_col] == h) & (df[x_col] == b), y_col].dropna()
            xs.append(j + offset)
            ys.append(v.median() if len(v) >= min_n else np.nan)
        ax.plot(xs, ys, linestyle=':', linewidth=lw, marker=marker,
                markersize=ms, color=colors.get(h, 'k'),
                markeredgecolor='black', markeredgewidth=0.5,
                zorder=10, clip_on=False, label='_nolegend_')


# ── Plot 2: |logFC| boxplot — OE & shRNA × Activator/Repressor × motif bin ──
# Four boxes per motif bin: OE Activator, OE Repressor, shRNA Activator, shRNA Repressor
GROUP_ORDER  = ['OE Activator', 'OE Repressor', 'shRNA Activator', 'shRNA Repressor']
GROUP_COLORS = {
    'OE Activator':    '#FDB863',
    'OE Repressor':    '#B35806',
    'shRNA Activator': '#A6DBA0',
    'shRNA Repressor': '#1A7837',
}

fig2, ax3 = plt.subplots(figsize=(13, 6))

sns.boxplot(
    data=exp_df,
    x='motif_bin', y='|logFC|',
    hue='group', hue_order=GROUP_ORDER,
    order=MOTIF_BIN_ORDER,
    palette=GROUP_COLORS,
    showfliers=False,
    # flierprops=dict(marker='o', markersize=2, alpha=0.4),
    ax=ax3,
)

ax3.set_xlabel('Motif Count')
ax3.set_ylabel('|log₂FC|')
ax3.set_title('Expression Magnitude by Motif Count, Assay, and Activator/Repressor')
ax3.legend(title='Assay × Class', bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=8)

print('\n=== ANOVA: motif count effect on |logFC| (all four groups) ===')
anova_all = annotate_motif_anova(ax3, exp_df, GROUP_ORDER, MOTIF_BIN_ORDER)
connect_box_medians(ax3, exp_df, MOTIF_BIN_ORDER, GROUP_ORDER, GROUP_COLORS)
plt.tight_layout()
# plt.show()

#%%
#===========================================#
# same as above but split into OE and shRNA #
#===========================================#

# ── Plot 2: |logFC| boxplot — OE & shRNA × Activator/Repressor × motif bin ──
# Four boxes per motif bin: OE Activator, OE Repressor, shRNA Activator, shRNA Repressor
GROUP_ORDER  = ['OE Activator', 'OE Repressor']
GROUP_COLORS = {
    'OE Activator':    '#E8491D',
    'OE Repressor':    '#2166AC',
}
_ANOVA_ANNOT = dict(x=0.99, ha='right')   # keep text clear of the inset legend

fig2, ax3 = plt.subplots(figsize=(13, 6))

sns.boxplot(
    data=exp_df,
    x='motif_bin', y='|logFC|',
    hue='group', hue_order=GROUP_ORDER,
    order=MOTIF_BIN_ORDER,
    palette=GROUP_COLORS,
    showfliers=False,
    # flierprops=dict(marker='o', markersize=2, alpha=0.4),
    ax=ax3,
)

ax3.set_xlabel('Motif Count')
ax3.set_ylabel('|log₂FC|')
ax3.set_title('Expression Magnitude by Motif Count, Assay, and Activator/Repressor')
ax3.legend(title='Assay × Class', bbox_to_anchor=(0, 1), loc='upper left', fontsize=8)

print('\n=== ANOVA: motif count effect on |logFC| (OE only) ===')
anova_oe = annotate_motif_anova(ax3, exp_df, GROUP_ORDER, MOTIF_BIN_ORDER,
                                **_ANOVA_ANNOT)
connect_box_medians(ax3, exp_df, MOTIF_BIN_ORDER, GROUP_ORDER, GROUP_COLORS)
plt.tight_layout()
# plt.show()
#%%
GROUP_ORDER  = ['shRNA Activator', 'shRNA Repressor']
GROUP_COLORS = {
    'shRNA Activator': '#E8491D',
    'shRNA Repressor': '#2166AC',
}

fig2, ax3 = plt.subplots(figsize=(13, 6))

sns.boxplot(
    data=exp_df,
    x='motif_bin', y='|logFC|',
    hue='group', hue_order=GROUP_ORDER,
    order=MOTIF_BIN_ORDER,
    palette=GROUP_COLORS,
    showfliers=False,
    # flierprops=dict(marker='o', markersize=2, alpha=0.4),
    ax=ax3,
)

ax3.set_xlabel('Motif Count')
ax3.set_ylabel('|log₂FC|')
ax3.set_title('Expression Magnitude by Motif Count, Assay, and Activator/Repressor')
ax3.legend(title='Assay × Class', bbox_to_anchor=(0, 1), loc='upper left', fontsize=8)

print('\n=== ANOVA: motif count effect on |logFC| (shRNA only) ===')
anova_sh = annotate_motif_anova(ax3, exp_df, GROUP_ORDER, MOTIF_BIN_ORDER,
                                **_ANOVA_ANNOT)
connect_box_medians(ax3, exp_df, MOTIF_BIN_ORDER, GROUP_ORDER, GROUP_COLORS)
plt.tight_layout()
#%%
# ═══════════════════════════════════════════════════════════════════════════════
# Bar plot — mean |logFC| Het vs Hom stratified by motif_count bin
# (3 rows = motif count bin; 2 columns = Activator / Repressor)
# ═══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 5, figsize=(28, 10), sharey='row')

for col_idx, mbin in enumerate(MOTIF_BIN_ORDER):
    sub_bin = dr_df[dr_df['motif_bin'] == mbin].copy()

    for row_idx, (ar_val, ar_lbl) in enumerate([(1, 'Activator'), (-1, 'Repressor')]):
        ax  = axes[row_idx, col_idx]
        sub = sub_bin[sub_bin['activator_repressor_hom'] == ar_val].copy()

        if len(sub) < 4:
            ax.text(0.5, 0.5, f'n < 4\n({len(sub)})', ha='center', va='center',
                    transform=ax.transAxes, fontsize=10)
            ax.set_title(f'{ar_lbl} | Motif {mbin}', fontsize=9)
            continue

        melted = sub[['|logFC| Het', '|logFC| Hom']].melt(
            var_name='Genotype', value_name='|logFC|')
        melted['ar_label'] = ar_lbl

        sns.barplot(data=melted, x='ar_label', y='|logFC|', hue='Genotype',
                    palette=PAL_DOSE, ax=ax, capsize=0.1,
                    err_kws={'linewidth': 1.5})

        fig.canvas.draw()
        bar_patches = [p for p in ax.patches if p.get_height() > 1e-6]
        het_bars = bar_patches[:1]
        hom_bars = bar_patches[1:2]

        ax.set_ylim(bottom=0)
        fig.canvas.draw()

        _, pval = mannwhitneyu(sub['|logFC| Het'], sub['|logFC| Hom'],
                               alternative='two-sided')
        bar_top = max((het_bars[0].get_height() if het_bars else 0),
                      (hom_bars[0].get_height() if hom_bars else 0))
        y_offset = (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.03
        ax.text(0, bar_top + y_offset,
                f'{_sig_stars(pval)}\np={pval:.3f}',
                ha='center', va='bottom', fontsize=8)
        ax.set_ylim(top=ax.get_ylim()[1] * 1.22)

        n_sub = len(sub)
        ax.set_title(f'{ar_lbl} | Motif {mbin}\n(n = {n_sub})', fontsize=9)
        ax.set_xlabel('')
        ax.set_ylabel('Mean |logFC| ± SEM' if col_idx == 0 else '')
        ax.get_legend().remove() if ax.get_legend() else None

# Shared legend
handles = [mpatches.Patch(color=v, label=k) for k, v in PAL_DOSE.items()]
fig.legend(handles=handles, loc='lower center', ncol=2, fontsize=10, frameon=True)

plt.suptitle('Dose-Response (Het vs Hom) by Motif Count and TF Function (E14)',
             fontsize=13, fontweight='bold')
plt.subplots_adjust(bottom=0.08)

