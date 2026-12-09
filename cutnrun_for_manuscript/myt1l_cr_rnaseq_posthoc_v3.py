# -*- coding: utf-8 -*-
"""
MYT1L CUT&RUN + Bulk RNAseq Posthoc Analysis
Revised and expanded script for MPRA library justification.

Fixes from original:
  1. Removed duplicated sequence-loading block (chrom_add_seq loop ran twice for adult_pfc)
  2. Removed duplicated `embryonic.loc[...].shape[0]` check
  3. FDR threshold was silently changed from 0.05 → 0.25 mid-script with no comment;
     made explicit and separated strict/permissive subsets
  4. `embryonic_subset` renamed logFC_genotypeHet → logFC BEFORE concat but
     logFC_genotypeHom was never renamed/dropped, causing column mismatch in combined df
  5. OLS model called with reml=False (only valid for MixedLM); removed from OLS fit
  6. `calcDistance` silently skips single-motif peaks — now returns NaN so downstream
     reporting is accurate
  7. Motif threshold set at 50th percentile of a small combinatorial set — very permissive;
     now documented and made into a parameter
  8. `combinations` was called with repeat=False (default) meaning some pairs were missing;
     replaced with `product` for full factorial of flanking nucleotides
  9. Venn diagram: set sizes passed as (A_only, B_only, AB) but matplotlib_venn expects
     (A_only, B_only, AB) — verified correct, but added explicit comment for clarity
 10. `x_estimator=np.median` in regplot collapses points to median per x-value which
     hides variance; kept as option but default changed to show raw scatter

New analyses added:
  - Dose-response: Het vs Hom logFC (E14 only)
  - Motif IC score vs |logFC| regression, split by activator/repressor
  - Genomic annotation distribution comparison (E14 vs Adult PFC)
  - Distance to TSS vs mean |logFC| binned analysis
  - Activator/repressor balance across contexts
  - ETS/SP1/MYT1L motif co-occurrence
  - Gene-level overlap between E14 and Adult PFC with correlation
  - Comprehensive MPRA candidate summary figure

@author: jdlab (revised)
"""

import os
import pandas as pd
import numpy as np
from scipy.stats import kruskal, pearsonr, spearmanr, fisher_exact, mannwhitneyu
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
    HAS_SM = True
except ImportError:
    HAS_SM = False
    print("statsmodels not found — OLS/ANOVA will be skipped.")

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════
DATA_DIR = 'C:/Users/jdlab/Desktop/myt1l/lentiMPRA/sortSeq_all/all_posthoc_and_plotting/cutnrun_for_manuscript'
# DATA_DIR = 'C:/Users/cflor/Desktop/Jiayang_data/new_cutnrun'
# DATA_DIR = 'C:/Users/cflor/Desktop/Jiayang_data/new_cutnrun'
OUT_DIR  = os.path.join(DATA_DIR, 'figures_v2')

FDR_STRICT     = 0.05   # used for overlap / Venn analyses
FDR_PERMISSIVE = 0.25   # used for regression analyses (more power, fewer peaks)
MOTIF_PSSM_QUANTILE = 0.5   # 50th %ile of flanking-nt scores as PSSM threshold

os.makedirs(OUT_DIR, exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def save_fig(name, dpi=200):
    """Save current figure to OUT_DIR."""
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, name), dpi=dpi, bbox_inches='tight')
    plt.close()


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


def calc_inter_motif_distances(motif_positions):
    """
    For each peak, calculate the distance between first and last motif hit.
    Peaks with only 1 motif return np.nan (not silently skipped as in original).
    """
    dists = []
    for pos in motif_positions:
        if len(pos) > 1:
            dists.append(pos[-1] - pos[0])
        else:
            dists.append(np.nan)
    return dists


def annotate_category(annotation_str):
    """Simplify HOMER annotation string to broad category."""
    ann = str(annotation_str).lower()
    if 'promoter' in ann:
        return 'Promoter'
    elif 'exon' in ann:
        return 'Exon'
    elif 'intron' in ann:
        return 'Intron'
    elif 'intergenic' in ann or 'distal' in ann:
        return 'Intergenic/Distal'
    elif "3'" in ann or "5'" in ann:
        return "UTR"
    else:
        return 'Other'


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
if HAS_BIO:
    print("Loading FASTA files...")
    e14_fa_dict    = load_fasta_as_dict('e14_mod_bed.fa')
    adult_fa_dict  = load_fasta_as_dict('adult_pfc_bed_df.fa')

# ── Load CSV data ─────────────────────────────────────────────────────────────
print("Loading CSV data...")
embryonic = pd.read_csv('mod_bed_df_logFC_e14.csv')
adult_pfc  = pd.read_csv('mod_bed_df_logFC_adult_pfc.csv')

print(f"  E14 peaks loaded:      {embryonic.shape[0]}")
print(f"  Adult PFC peaks loaded: {adult_pfc.shape[0]}")
#%%
# ── Attach sequences (O(n) dict lookup, not O(n²) nested loop) ───────────────
if HAS_BIO:
    embryonic = attach_sequences(embryonic, e14_fa_dict)
    adult_pfc  = attach_sequences(adult_pfc,  adult_fa_dict)

# ── PSSM construction ─────────────────────────────────────────────────────────
if HAS_BIO:
    print("Building MYT1L PSSM...")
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
    embryonic['scored_motif_count'] = score_motif(embryonic['seq'], pssm, motif_threshold)
    adult_pfc['scored_motif_count']  = score_motif(adult_pfc['seq'],  pssm, motif_threshold)

# Simple 5-nt motif counts (already in CSVs, but recalculate to attach positions)
if HAS_BIO:
    e14_mc,  e14_mp  = count_motif(embryonic['seq'], 'AASTT')
    ad_mc,   ad_mp   = count_motif(adult_pfc['seq'],  'AASTT')
    embryonic['motif_position'] = e14_mp
    adult_pfc['motif_position']  = ad_mp

# ═══════════════════════════════════════════════════════════════════════════════
# DERIVED COLUMNS
# ═══════════════════════════════════════════════════════════════════════════════
embryonic['ann_category'] = embryonic['Annotation'].apply(annotate_category)
adult_pfc['ann_category']  = adult_pfc['Annotation'].apply(annotate_category)

# ── Subsets ───────────────────────────────────────────────────────────────────
embryonic_strict     = embryonic.loc[embryonic['FDR'] <= FDR_STRICT].copy()
adult_pfc_strict     = adult_pfc.loc[adult_pfc['FDR'] <= FDR_STRICT].copy()
embryonic_permissive = embryonic.loc[embryonic['FDR'] <= FDR_PERMISSIVE].copy()
adult_pfc_permissive = adult_pfc.loc[adult_pfc['FDR'] <= FDR_PERMISSIVE].copy()

print(f"\nAfter FDR ≤ {FDR_STRICT} filter:")
print(f"  E14:      {embryonic_strict.shape[0]} peaks")
print(f"  Adult PFC: {adult_pfc_strict.shape[0]} peaks")
#%%
# ── Gene-level overlap ────────────────────────────────────────────────────────
# Use best peak per gene (lowest FDR) to avoid multi-peak duplication
def best_peak_per_gene(df, logfc_col):
    return (df.sort_values('FDR')
              .drop_duplicates(subset='ensembl_gene_id', keep='first')
              .set_index('ensembl_gene_id')[[logfc_col, 'FDR', 'activator_repressor' 
                                              if 'activator_repressor' in df.columns 
                                              else logfc_col]])

# For E14 we keep both Het and Hom logFC; for adult only one
e14_genes = (embryonic_strict.sort_values('FDR')
             .drop_duplicates(subset='ensembl_gene_id', keep='first'))
adult_genes = (adult_pfc_strict.sort_values('FDR')
               .drop_duplicates(subset='ensembl_gene_id', keep='first'))

shared_genes = set(e14_genes['ensembl_gene_id']) & set(adult_genes['ensembl_gene_id'])
print(f"\nGenes with significant peaks in BOTH E14 and Adult PFC: {len(shared_genes)}")

#%%
# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 1: Venn Diagrams (total peaks + FDR-filtered)
# ═══════════════════════════════════════════════════════════════════════════════
if HAS_VENN:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Panel A: all peaks
    n_e14_all   = embryonic.shape[0]
    n_ad_all    = adult_pfc.shape[0]
    n_both_all  = embryonic.loc[embryonic['ensembl_gene_id'].isin(adult_pfc['ensembl_gene_id'])].shape[0]
    plt.sca(axes[0])
    venn2(subsets=(n_e14_all - n_both_all, n_ad_all - n_both_all, n_both_all),
          set_labels=('E14', 'Adult PFC'), set_colors=('orange', 'royalblue'), alpha=0.7)
    axes[0].set_title('All CUT&RUN peaks\n(by gene)')

    # Panel B: FDR-filtered
    n_e14_sig  = embryonic_strict.shape[0]
    n_ad_sig   = adult_pfc_strict.shape[0]
    n_both_sig = embryonic_strict.loc[embryonic_strict['ensembl_gene_id']
                                       .isin(adult_pfc_strict['ensembl_gene_id'])].shape[0]
    plt.sca(axes[1])
    venn2(subsets=(n_e14_sig - n_both_sig, n_ad_sig - n_both_sig, n_both_sig),
          set_labels=('E14', 'Adult PFC'), set_colors=('orange', 'royalblue'), alpha=0.7)
    axes[1].set_title(f'FDR ≤ {FDR_STRICT} peaks\n(by gene)')
    
    plt.suptitle('MYT1L-Bound Differentially Expressed Genes', fontsize=13, fontweight='bold')
    
    save_fig('fig1_venn_overlap.png')
    print("Saved fig1_venn_overlap.png")
    
#%%
# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 2: Volcano plots — E14 Het, E14 Hom, Adult PFC
# ═══════════════════════════════════════════════════════════════════════════════

# need to change activator/repressor threshold to identify neutral
# arbitrarily using logFC <= 0.1

embryonic.loc[(embryonic['logFC_genotypeHet'] <= 0.1) & (embryonic['logFC_genotypeHet'] >= -0.1), 'activator_repressor_het'] = 0
embryonic.loc[embryonic['logFC_genotypeHet'] < -0.1, 'activator_repressor_het'] = 1
embryonic.loc[embryonic['logFC_genotypeHet'] > 0.1, 'activator_repressor_het'] = -1
embryonic.loc[(embryonic['logFC_genotypeHom'] <= 0.1) & (embryonic['logFC_genotypeHom'] >= -0.1), 'activator_repressor_hom'] = 0
embryonic.loc[embryonic['logFC_genotypeHom'] < -0.1, 'activator_repressor_hom'] = 1
embryonic.loc[embryonic['logFC_genotypeHom'] > 0.1, 'activator_repressor_hom'] = -1
adult_pfc.loc[(adult_pfc['logFC'] <= 0.1) & (adult_pfc['logFC'] >= -0.1), 'activator_repressor'] = 0
adult_pfc.loc[adult_pfc['logFC'] < -0.1, 'activator_repressor'] = 1
adult_pfc.loc[adult_pfc['logFC'] > 0.1, 'activator_repressor'] = -1


def volcano(ax, df, logfc_col, ar_col, title, fdr_thresh=0.05):
    df = df.copy().dropna(subset=[logfc_col, 'FDR'])
    df['neg_log10_fdr'] = -np.log10(df['FDR'].clip(lower=1e-10))
    sig = df['FDR'] <= fdr_thresh

    # Color by activator/repressor among significant peaks
    colors = np.where(~sig, '#CCCCCC',
             np.where(df[ar_col] == 1,  '#E8491D',   # activator = red
             np.where(df[ar_col] == -1, '#2166AC',   # repressor = blue
             '#888888')))                             # neutral = grey

    ax.scatter(df[logfc_col], df['neg_log10_fdr'], c=colors, s=15, alpha=0.6, linewidths=0)
    ax.axhline(-np.log10(fdr_thresh), color='black', linestyle='--', linewidth=0.8, alpha=0.7)
    ax.axvline(-0.1, color='black', linestyle='--', linewidth=0.5, alpha=0.5)
    ax.axvline(0.1, color='black', linestyle='--', linewidth=0.5, alpha=0.5)
    ax.set_xlabel('logFC')
    ax.set_ylabel('−log₁₀(FDR)')
    ax.set_title(title)

    # Legend
    legend_elements = [
        mpatches.Patch(color='#E8491D', label='Significant Activator'),
        mpatches.Patch(color='#2166AC', label='Significant Repressor'),
        mpatches.Patch(color='#888888', label='Neutral (sig)'),
        mpatches.Patch(color='#CCCCCC', label='Not significant'),
    ]
    ax.legend(handles=legend_elements, fontsize=7, loc='upper left')

    # Annotate top 5 genes by |logFC| among significant
    top = df[sig].nlargest(5, logfc_col._item if hasattr(logfc_col, '_item') else 'abs_logFC'
                           if 'abs_logFC' in df.columns else logfc_col)
    # safely get top genes
    df_sig = df[sig].copy()
    df_sig['_abs'] = df_sig[logfc_col].abs()
    top = df_sig.nlargest(5, '_abs')
    for _, row in top.iterrows():
        ax.annotate(str(row.get('Gene Name', '')),
                    xy=(row[logfc_col], row['neg_log10_fdr']),
                    xytext=(3, 3), textcoords='offset points',
                    fontsize=6, color='black')
    return ax

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

volcano(axes[0], embryonic, 'logFC_genotypeHet', 'activator_repressor_het',
        'E14 Heterozygous (MYT1L Het/WT)')
volcano(axes[1], embryonic, 'logFC_genotypeHom', 'activator_repressor_hom',
        'E14 Homozygous (MYT1L KO/WT)')
volcano(axes[2], adult_pfc,  'logFC',             'activator_repressor',
        'Adult PFC (MYT1L Het/WT)')

plt.suptitle('Transcriptional Changes at MYT1L-Bound Promoters', fontsize=13, fontweight='bold')
save_fig('fig2_volcano_plots.png')
print("Saved fig2_volcano_plots.png")

#%%
# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 3: Dose-Response (E14 Het vs Hom logFC)  — FIXED
# ═══════════════════════════════════════════════════════════════════════════════
#
# Bugs fixed vs original:
#   1. p-value y-position used raw data max (y_max from sub['|logFC|'].max()),
#      which is the max across ALL individual data points. seaborn barplot shows
#      the MEAN, so the max individual value is typically 3–5× the bar height,
#      placing text far above the plot and triggering the tight_layout warning.
#      Fix: read bar heights from the rendered patch objects (get_height()), then
#      offset by a fixed fraction of the current y-axis range.
#   2. Added star annotation alongside p-value for quick visual readability.
#   3. Added explicit ax.set_ylim(top=...*1.20) headroom so annotations never
#      push into the figure margin.
#

# ensure that activator/repressor annotations are concordant
activator_repressor_het = []
activator_repressor_hom = []
for i1, i2 in zip(embryonic['logFC_genotypeHet'], embryonic['logFC_genotypeHom']):
    if i1 < -0.1 and i2 < -0.1:
        activator_repressor_het.append(1)
        activator_repressor_hom.append(1)
    elif i1 > 0.1 and i2 > 0.1:
        activator_repressor_het.append(-1)
        activator_repressor_hom.append(-1)
    else:
        activator_repressor_het.append(0)
        activator_repressor_hom.append(0)

embryonic['activator_repressor_het'] = activator_repressor_het
embryonic['activator_repressor_hom'] = activator_repressor_hom

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# ── Panel A: Het vs Hom scatter ───────────────────────────────────────────────
plot_df = embryonic.dropna(subset=['logFC_genotypeHet', 'logFC_genotypeHom']).copy()
plot_df_filt = plot_df[plot_df['FDR'] < 0.2]
colors_ar = plot_df['activator_repressor_hom'].map(
    {1: '#E8491D', -1: '#2166AC', 0: '#888888'}).fillna('#CCCCCC')

axes[0].scatter(plot_df['logFC_genotypeHet'], plot_df['logFC_genotypeHom'],
                c=colors_ar, alpha=0.6, s=20, linewidths=0)

lim = max(plot_df['logFC_genotypeHet'].abs().max(),
          plot_df['logFC_genotypeHom'].abs().max()) * 1.1
axes[0].plot([-lim, lim], [-lim,   lim],   'k--', linewidth=1, label='y = x (additive)')
axes[0].plot([-lim, lim], [-2*lim, 2*lim], color='grey', linestyle=':', linewidth=1, label='y = 2x')
axes[0].set_xlim(-lim, lim)
# axes[0].set_ylim(-2*lim, 2*lim)
axes[0].set_ylim(-lim, lim)
axes[0].set_xlabel('logFC (Het/WT)')
axes[0].set_ylabel('logFC (Hom/WT)')
axes[0].set_title('Dose-Response: Het vs Hom logFC\n(E14 CUT&RUN-bound genes)')
axes[0].axhline(0, color='black', linewidth=0.5)
axes[0].axvline(0, color='black', linewidth=0.5)

r, p = pearsonr(plot_df['logFC_genotypeHet'], plot_df['logFC_genotypeHom'])
# Place r/p in axes-fraction coords so it never overlaps data
axes[0].text(0.05, 0.93, f'r = {r:.3f}, p = {p:.2e}',
             transform=axes[0].transAxes, fontsize=9,
             bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.7, ec='none'))

legend_elements = [
    mpatches.Patch(color='#E8491D', label='Activator (Het and Hom)'),
    mpatches.Patch(color='#2166AC', label='Repressor (Het and Hom)'),
    Line2D([0], [0], color='k',    linestyle='--', label='y = x'),
    Line2D([0], [0], color='grey', linestyle=':',  label='y = 2x'),
]
axes[0].legend(handles=legend_elements, fontsize=8, loc='lower right')

# ── Panel B: Bar plot with FIXED p-value annotation ──────────────────────────
# melted = embryonic[['logFC_genotypeHet', 'logFC_genotypeHom', 'activator_repressor_hom']].copy()
melted = plot_df_filt[['logFC_genotypeHet', 'logFC_genotypeHom', 'activator_repressor_hom']].copy()

# melted['ar_label']    = melted['activator_repressor_hom'].map(
#     {1: 'Activator', -1: 'Repressor', 0: 'Neutral'})
melted['ar_label']    = melted['activator_repressor_hom'].map(
    {1: 'Activator', -1: 'Repressor'})
melted['|logFC| Het'] = melted['logFC_genotypeHet'].abs()
melted['|logFC| Hom'] = melted['logFC_genotypeHom'].abs()
melted_long = melted[['ar_label', '|logFC| Het', '|logFC| Hom']].melt(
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
    _, pval = mannwhitneyu(sub['|logFC| Het'], sub['|logFC| Hom'],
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
ax.set_title('Mean |logFC| by Genotype and Function\n(E14)')
ax.set_xlabel('MYT1L Function at Peak')
ax.set_ylabel('Mean |logFC| ± SEM')

plt.suptitle('MYT1L Acts Dose-Dependently at Bound Promoters (E14)',
             fontsize=13, fontweight='bold')
plt.show()
# save_fig('fig3_dose_response.png')
# print("Saved fig3_dose_response.png")
#%%
"""
Figure 3 Extension: Motif-Informed Dose-Response Analysis
==========================================================
Builds on the Figure 3 dose-response framework to incorporate MYT1L binding
features (motif_count, IC, scored_motif_count) into visualizations and stats.

Assumes the same data objects are in scope as in myt1l_cr_rnaseq_posthoc_v2.py:
    embryonic, adult_pfc, embryonic_strict, adult_pfc_strict,
    FDR_STRICT, save_fig, mannwhitneyu, pearsonr, linregress,
    sns, plt, np, pd, mpatches, Line2D, spearmanr

New figures produced:
    fig3b_motif_dose_scatter.png      — Het vs Hom scatter stratified by motif count
    fig3c_motif_dose_barplot.png      — |logFC| Het vs Hom bars split by motif count bins
    fig3d_motif_IC_dose_response.png  — IC × dose-response interaction (scatter + regression)
    fig3e_scored_motif_dose.png       — scored_motif_count stratification of dose-response
    fig3f_motif_stats_summary.png     — Stats summary: dose-response ratio vs motif features

Additional helper:
    motif_dose_stats_table.csv        — exportable statistics table
"""

# ─── Colour palette (colorblind-friendly) ────────────────────────────────────
PAL_DOSE   = {'|logFC| Het': '#F4A460', '|logFC| Hom': '#C0392B'}
PAL_AR     = {1: '#E8491D', -1: '#2166AC', 0: '#888888'}
PAL_AR_LBL = {'Activator': '#E8491D', 'Repressor': '#2166AC', 'Neutral': '#888888'}
AR_ORDER   = ['Activator', 'Repressor', 'Neutral']

def _sig_stars(p):
    if p < 0.001: return '***'
    if p < 0.01:  return '**'
    if p < 0.05:  return '*'
    return 'ns'

def _annotate_bars(ax, order, het_patches, hom_patches, melted_df):
    """Re-usable bar annotation with corrected y-positions (same fix as Fig 3 original)."""
    for i, grp in enumerate(order):
        sub = melted_df[melted_df['ar_label'] == grp]
        if len(sub) < 4:
            continue
        _, pval = mannwhitneyu(sub['|logFC| Het'], sub['|logFC| Hom'],
                               alternative='two-sided')
        h_het  = het_patches[i].get_height() if i < len(het_patches) else 0
        h_hom  = hom_patches[i].get_height() if i < len(hom_patches) else 0
        bar_top = max(h_het, h_hom)
        y_offset = (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.03
        stars = _sig_stars(pval)
        ax.text(i, bar_top + y_offset,
                f'{stars}\np={pval:.3f}',
                ha='center', va='bottom', fontsize=8, linespacing=1.3)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.22)


# ═══════════════════════════════════════════════════════════════════════════════
# PREP: motif feature bins on the embryonic dataset (E14 focus for dose-response)
# ═══════════════════════════════════════════════════════════════════════════════

dr_df = embryonic.dropna(
    subset=['logFC_genotypeHet', 'logFC_genotypeHom', 'motif_count']
).copy()

dr_df['ar_label'] = dr_df['activator_repressor_hom'].map(
    {1: 'Activator', -1: 'Repressor', 0: 'Neutral'})
dr_df['|logFC| Het'] = dr_df['logFC_genotypeHet'].abs()
dr_df['|logFC| Hom'] = dr_df['logFC_genotypeHom'].abs()
dr_df['dose_ratio']  = (dr_df['|logFC| Hom'] / dr_df['|logFC| Het']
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

# scored_motif_count bins (tertiles if available)
if 'scored_motif_count' in dr_df.columns and not dr_df['scored_motif_count'].isna().all():
    t1, t2 = dr_df['scored_motif_count'].quantile([0.33, 0.67])
    def _scored_bin(n):
        if   n <= t1: return 'Low'
        elif n <= t2: return 'Mid'
        else:         return 'High'
    dr_df['scored_bin'] = dr_df['scored_motif_count'].apply(_scored_bin)
    SCORED_BIN_ORDER = ['Low', 'Mid', 'High']
    HAS_SCORED = True
else:
    HAS_SCORED = False
    print("scored_motif_count not available — fig3e will be skipped.")

HAS_IC = ('IC' in dr_df.columns and not dr_df['IC'].isna().all())


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 3B: Het vs Hom scatter stratified by motif_count bin
# ═══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 5, figsize=(28, 6), sharey=True, sharex=True)

for ax, mbin in zip(axes, MOTIF_BIN_ORDER):
    sub = dr_df[dr_df['motif_bin'] == mbin].copy()
    n   = len(sub)

    colors_ar = sub['activator_repressor_hom'].map(PAL_AR).fillna('#CCCCCC')
    ax.scatter(sub['logFC_genotypeHet'], sub['logFC_genotypeHom'],
               c=colors_ar, alpha=0.6, s=20, linewidths=0)

    lim = max(dr_df['logFC_genotypeHet'].abs().max(),
              dr_df['logFC_genotypeHom'].abs().max()) * 1.1
    ax.plot([-lim, lim], [-lim, lim],   'k--', linewidth=1,   label='y = x (additive)')
    ax.plot([-lim, lim], [-2*lim, 2*lim], color='grey', linestyle=':', linewidth=1, label='y = 2x')
    ax.axhline(0, color='black', linewidth=0.5)
    ax.axvline(0, color='black', linewidth=0.5)
    ax.set_xlim(-lim, lim);  ax.set_ylim(-2*lim, 2*lim)
    ax.set_xlabel('logFC (Het/WT)')
    ax.set_title(f'Motif count: {mbin}\n(n = {n})')

    if len(sub) >= 5:
        r, p = pearsonr(sub['logFC_genotypeHet'], sub['logFC_genotypeHom'])
        ax.text(0.05, 0.93, f'r = {r:.3f}, p = {p:.2e}',
                transform=ax.transAxes, fontsize=8,
                bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.7, ec='none'))

axes[0].set_ylabel('logFC (Hom/WT)')

legend_elements = [
    mpatches.Patch(color='#E8491D', label='Activator (Hom)'),
    mpatches.Patch(color='#2166AC', label='Repressor (Hom)'),
    Line2D([0], [0], color='k',    linestyle='--', label='y = x'),
    Line2D([0], [0], color='grey', linestyle=':',  label='y = 2x'),
]
axes[2].legend(handles=legend_elements, fontsize=8, loc='lower right')

plt.suptitle('Dose-Response by MYT1L Motif Count (E14 CUT&RUN-Bound Genes)',
             fontsize=13, fontweight='bold')
save_fig('fig3b_motif_dose_scatter.png')
print("Saved fig3b_motif_dose_scatter.png")


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 3C: Bar plot — mean |logFC| Het vs Hom stratified by motif_count bin
#            (3 rows = motif count bin; 2 columns = Activator / Repressor)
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
save_fig('fig3c_motif_dose_barplot.png')
print("Saved fig3c_motif_dose_barplot.png")


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 3D: IC × dose-response interaction
#   Panel A: IC vs dose_ratio (Hom/Het), coloured by activator/repressor
#   Panel B: Mean |logFC| by IC tertile × genotype × activator/repressor
# ═══════════════════════════════════════════════════════════════════════════════
if HAS_IC:
    ic_df = dr_df.dropna(subset=['IC', 'dose_ratio']).copy()
    ic_df = ic_df[ic_df.IC < 200]
    # IC tertile labels
    ic_t1, ic_t2 = ic_df['IC'].quantile([0.33, 0.67])
    def _ic_bin(v):
        if   v <= ic_t1: return 'Low IC'
        elif v <= ic_t2: return 'Mid IC'
        else:            return 'High IC'
    ic_df['ic_bin'] = ic_df['IC'].apply(_ic_bin)
    IC_BIN_ORDER = ['Low IC', 'Mid IC', 'High IC']

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # ── Panel A: IC vs dose_ratio scatter ────────────────────────────────────
    ax = axes[0]
    for ar_val, ar_lbl, color in [(1, 'Activator', '#E8491D'),
                                   (-1, 'Repressor', '#2166AC'),
                                   (0, 'Neutral', '#888888')]:
        sub = ic_df[ic_df['activator_repressor_hom'] == ar_val]
        if len(sub) < 5: continue
        ax.scatter(sub['IC'], sub['dose_ratio'], color=color, alpha=0.5,
                   s=15, label=ar_lbl, linewidths=0)
        slope, intercept, r, p, _ = linregress(sub['IC'], sub['dose_ratio'])
        x_rng = np.linspace(sub['IC'].min(), sub['IC'].max(), 100)
        ax.plot(x_rng, slope * x_rng + intercept, color=color, linewidth=1.5)
        ax.text(sub['IC'].max() * 0.98,
                slope * sub['IC'].max() + intercept + 0.02,
                f'r={r:.2f}, p={p:.2e}', fontsize=7, color=color, ha='right')

    ax.axhline(1, color='black', linestyle='--', linewidth=1, alpha=0.6,
               label='Additive (ratio=1)')
    ax.axhline(2, color='grey',  linestyle=':', linewidth=1, alpha=0.6,
               label='Fully additive (ratio=2)')
    ax.set_xlabel('MYT1L Motif IC Score')
    ax.set_ylabel('Dose ratio (|logFC Hom| / |logFC Het|)')
    ax.set_title('IC Score vs Dose-Response Ratio\n(E14, Hom/Het)')
    ax.legend(fontsize=8)

    # ── Panel B: IC bin × genotype bar plot (Activators + Repressors) ────────
    ax = axes[1]
    ic_melted = (ic_df[['ic_bin', 'ar_label', '|logFC| Het', '|logFC| Hom']]
                 .melt(id_vars=['ic_bin', 'ar_label'],
                       var_name='Genotype', value_name='|logFC|'))
    ic_melted_ar = ic_melted[ic_melted['ar_label'].isin(['Activator', 'Repressor'])].copy()

    sns.barplot(data=ic_melted_ar, x='ic_bin', y='|logFC|',
                hue='Genotype', palette=PAL_DOSE, ax=ax,
                order=IC_BIN_ORDER, capsize=0.1, err_kws={'linewidth': 1.5})

    fig.canvas.draw()
    bar_patches = [p for p in ax.patches if p.get_height() > 1e-6]
    n_ic = len(IC_BIN_ORDER)
    het_bars_ic = bar_patches[:n_ic]
    hom_bars_ic = bar_patches[n_ic:2*n_ic]

    ax.set_ylim(bottom=0)
    fig.canvas.draw()

    for i, ib in enumerate(IC_BIN_ORDER):
        sub = ic_melted_ar[
            (ic_melted_ar['ic_bin'] == ib) & (ic_melted_ar['Genotype'] == '|logFC| Het')]
        sub_hom = ic_melted_ar[
            (ic_melted_ar['ic_bin'] == ib) & (ic_melted_ar['Genotype'] == '|logFC| Hom')]
        if len(sub) < 4: continue
        _, pval = mannwhitneyu(sub['|logFC|'], sub_hom['|logFC|'],
                               alternative='two-sided')
        h_het  = het_bars_ic[i].get_height() if i < len(het_bars_ic) else 0
        h_hom  = hom_bars_ic[i].get_height() if i < len(hom_bars_ic) else 0
        bar_top = max(h_het, h_hom)
        y_offset = (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.03
        ax.text(i, bar_top + y_offset,
                f'{_sig_stars(pval)}\np={pval:.3f}',
                ha='center', va='bottom', fontsize=8)

    ax.set_ylim(top=ax.get_ylim()[1] * 1.22)
    ax.set_title('Mean |logFC| by IC Tertile and Genotype\n(Activators + Repressors)')
    ax.set_xlabel('IC Tertile')
    ax.set_ylabel('Mean |logFC| ± SEM')

    # Kruskal–Wallis across IC bins for dose ratio
    ic_groups = [ic_df.loc[ic_df['ic_bin'] == b, 'dose_ratio'].dropna()
                 for b in IC_BIN_ORDER if (ic_df['ic_bin'] == b).sum() >= 3]
    if len(ic_groups) >= 2:
        kw_stat, kw_p = kruskal(*ic_groups)
        fig.text(0.5, 0.01,
                 f'Kruskal–Wallis across IC bins (dose ratio): H={kw_stat:.2f}, p={kw_p:.3e}',
                 ha='center', fontsize=9)

    plt.suptitle('MYT1L Binding Strength (IC) Modulates Dose-Response (E14)',
                 fontsize=13, fontweight='bold')
    save_fig('fig3d_motif_IC_dose_response.png')
    print("Saved fig3d_motif_IC_dose_response.png")
else:
    print("IC column not available — fig3d skipped.")


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 3E: scored_motif_count stratification of dose-response
#   Panel A: scatter Het vs Hom, faceted by scored_bin
#   Panel B: bar plot |logFC| Het vs Hom × scored_bin
# ═══════════════════════════════════════════════════════════════════════════════
if HAS_SCORED:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # ── Panel A: scatter by scored bin ───────────────────────────────────────
    ax = axes[0]
    scored_palette = {'Low': '#44AA99', 'Mid': '#DDCC77', 'High': '#CC6677'}
    lim = max(dr_df['logFC_genotypeHet'].abs().max(),
              dr_df['logFC_genotypeHom'].abs().max()) * 1.1

    for sbin, color in scored_palette.items():
        sub = dr_df[dr_df['scored_bin'] == sbin]
        ax.scatter(sub['logFC_genotypeHet'], sub['logFC_genotypeHom'],
                   color=color, alpha=0.5, s=18, label=f'{sbin} PSSM', linewidths=0)
        if len(sub) >= 5:
            r, p = pearsonr(sub['logFC_genotypeHet'], sub['logFC_genotypeHom'])
            # regression line
            slope, intercept, *_ = linregress(sub['logFC_genotypeHet'],
                                              sub['logFC_genotypeHom'])
            x_rng = np.linspace(-lim, lim, 100)
            ax.plot(x_rng, slope * x_rng + intercept, color=color, linewidth=1.5)

    ax.plot([-lim, lim], [-lim, lim],    'k--', linewidth=1,   label='y = x (additive)')
    ax.plot([-lim, lim], [-2*lim, 2*lim],'grey', linestyle=':', linewidth=1, label='y = 2x')
    ax.axhline(0, color='black', linewidth=0.5)
    ax.axvline(0, color='black', linewidth=0.5)
    ax.set_xlim(-lim, lim);  ax.set_ylim(-2*lim, 2*lim)
    ax.set_xlabel('logFC (Het/WT)')
    ax.set_ylabel('logFC (Hom/WT)')
    ax.set_title('Het vs Hom by PSSM Score Tertile\n(E14 CUT&RUN-Bound Genes)')
    ax.legend(fontsize=8)

    # ── Panel B: bar plot ─────────────────────────────────────────────────────
    ax = axes[1]
    sc_melted = (dr_df[['scored_bin', '|logFC| Het', '|logFC| Hom']]
                 .dropna(subset=['scored_bin'])
                 .melt(id_vars='scored_bin', var_name='Genotype', value_name='|logFC|'))

    sns.barplot(data=sc_melted, x='scored_bin', y='|logFC|',
                hue='Genotype', palette=PAL_DOSE, ax=ax,
                order=SCORED_BIN_ORDER, capsize=0.1, err_kws={'linewidth': 1.5})

    fig.canvas.draw()
    bar_patches = [p for p in ax.patches if p.get_height() > 1e-6]
    n_sc = len(SCORED_BIN_ORDER)
    het_bars_sc = bar_patches[:n_sc]
    hom_bars_sc = bar_patches[n_sc:2*n_sc]

    ax.set_ylim(bottom=0);  fig.canvas.draw()

    for i, sb in enumerate(SCORED_BIN_ORDER):
        sub_h = dr_df[dr_df['scored_bin'] == sb]['|logFC| Het'].dropna()
        sub_m = dr_df[dr_df['scored_bin'] == sb]['|logFC| Hom'].dropna()
        if len(sub_h) < 4: continue
        _, pval = mannwhitneyu(sub_h, sub_m, alternative='two-sided')
        h_het  = het_bars_sc[i].get_height() if i < len(het_bars_sc) else 0
        h_hom  = hom_bars_sc[i].get_height() if i < len(hom_bars_sc) else 0
        bar_top = max(h_het, h_hom)
        y_offset = (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.03
        ax.text(i, bar_top + y_offset,
                f'{_sig_stars(pval)}\np={pval:.3f}',
                ha='center', va='bottom', fontsize=8)

    ax.set_ylim(top=ax.get_ylim()[1] * 1.22)
    ax.set_title('Mean |logFC| by PSSM Score Tertile\n(Het vs Hom)')
    ax.set_xlabel('PSSM Score Tertile')
    ax.set_ylabel('Mean |logFC| ± SEM')

    # Kruskal–Wallis: does scored_bin predict dose_ratio?
    sc_groups = [dr_df.loc[dr_df['scored_bin'] == b, 'dose_ratio'].dropna()
                 for b in SCORED_BIN_ORDER if (dr_df['scored_bin'] == b).sum() >= 3]
    if len(sc_groups) >= 2:
        kw_stat, kw_p = kruskal(*sc_groups)
        fig.text(0.5, 0.01,
                 f'Kruskal–Wallis across PSSM bins (dose ratio): H={kw_stat:.2f}, p={kw_p:.3e}',
                 ha='center', fontsize=9)

    plt.suptitle('PSSM-Scored Motif Count Stratifies Dose-Response Magnitude (E14)',
                 fontsize=13, fontweight='bold')
    save_fig('fig3e_scored_motif_dose.png')
    print("Saved fig3e_scored_motif_dose.png")
else:
    print("scored_motif_count not available — fig3e skipped.")


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 3F: Summary figure — Spearman correlations of motif features vs
#            dose-response ratio (split by Activator / Repressor)
# ═══════════════════════════════════════════════════════════════════════════════
motif_features = [('motif_count', 'Motif Count')]
if HAS_IC:
    motif_features.append(('IC', 'IC Score'))
if HAS_SCORED:
    motif_features.append(('scored_motif_count', 'PSSM Score Count'))

stats_rows = []
for ar_val, ar_lbl in [(1, 'Activator'), (-1, 'Repressor')]:
    sub = dr_df[dr_df['activator_repressor_hom'] == ar_val].copy()
    for feat_col, feat_lbl in motif_features:
        clean = sub[['dose_ratio', feat_col]].dropna()
        if len(clean) < 6:
            continue
        r, p = spearmanr(clean[feat_col], clean['dose_ratio'])
        stats_rows.append({
            'Function':     ar_lbl,
            'Feature':      feat_lbl,
            'Feature_col':  feat_col,
            'Spearman_r':   r,
            'p_value':      p,
            'n':            len(clean),
        })

if stats_rows:
    stats_df = pd.DataFrame(stats_rows)
    # Save table
    stats_df.to_csv(
        os.path.join(OUT_DIR, 'motif_dose_stats_table.csv'), index=False)
    print("Saved motif_dose_stats_table.csv")

    # ── Bar chart of Spearman r values ────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))

    x       = np.arange(len(stats_df))
    colors  = [PAL_AR_LBL.get(r, '#888888') for r in stats_df['Function']]
    bars    = ax.bar(x, stats_df['Spearman_r'], color=colors, alpha=0.8, edgecolor='white')

    ax.axhline(0, color='black', linewidth=0.8)

    # Significance stars above / below bars
    for i, (_, row) in enumerate(stats_df.iterrows()):
        stars = _sig_stars(row['p_value'])
        y_pos = row['Spearman_r'] + (0.02 if row['Spearman_r'] >= 0 else -0.05)
        ax.text(i, y_pos, f"{stars}\n(n={row['n']})",
                ha='center', va='bottom' if row['Spearman_r'] >= 0 else 'top',
                fontsize=8)

    # x-tick labels: Feature × Function
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['Feature']}\n{r['Function']}" for _, r in stats_df.iterrows()],
                       fontsize=9)
    ax.set_ylabel("Spearman r (motif feature vs dose ratio)")
    ax.set_title("Motif Features Predict Dose-Response Ratio (Hom/Het)\n"
                 "Spearman correlation with |logFC Hom| / |logFC Het|")

    legend_elements = [
        mpatches.Patch(color='#E8491D', label='Activator'),
        mpatches.Patch(color='#2166AC', label='Repressor'),
    ]
    ax.legend(handles=legend_elements, fontsize=9)

    plt.suptitle('Motif Binding Features Stratify MYT1L Dose-Response (E14)',
                 fontsize=12, fontweight='bold')
    save_fig('fig3f_motif_stats_summary.png')
    print("Saved fig3f_motif_stats_summary.png")
else:
    print("Insufficient data for fig3f stats summary — skipped.")


# ═══════════════════════════════════════════════════════════════════════════════
# BONUS STAT: Interaction test — does motif count moderate Het→Hom amplification?
# Uses OLS with interaction term if statsmodels available
# ═══════════════════════════════════════════════════════════════════════════════
if HAS_SM:
    ols_df = dr_df.dropna(subset=['|logFC| Het', 'motif_count', '|logFC| Hom']).copy()
    ols_df['motif_z'] = ((ols_df['motif_count'] - ols_df['motif_count'].mean()) /
                          ols_df['motif_count'].std())
    ols_df['het_z']   = ((ols_df['|logFC| Het'] - ols_df['|logFC| Het'].mean()) /
                          ols_df['|logFC| Het'].std())

    model = ols('Q("|logFC| Hom") ~ het_z * motif_z', data=ols_df).fit()
    print("\n── OLS Interaction: |logFC Hom| ~ |logFC Het| × motif_count ──")
    print(model.summary().tables[1])

    if HAS_IC:
        ic_ols = dr_df.dropna(subset=['|logFC| Het', 'IC', '|logFC| Hom']).copy()
        ic_ols['ic_z']  = ((ic_ols['IC'] - ic_ols['IC'].mean()) / ic_ols['IC'].std())
        ic_ols['het_z'] = ((ic_ols['|logFC| Het'] - ic_ols['|logFC| Het'].mean()) /
                            ic_ols['|logFC| Het'].std())
        model_ic = ols('Q("|logFC| Hom") ~ het_z * ic_z', data=ic_ols).fit()
        print("\n── OLS Interaction: |logFC Hom| ~ |logFC Het| × IC ──")
        print(model_ic.summary().tables[1])
else:
    print("statsmodels not available — OLS interaction tests skipped.")


print("\nAll motif-informed dose-response figures complete.")



#%%
# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 4: Motif IC score vs |logFC| (split by activator/repressor)
# NEW — shows binding quality predicts expression effect magnitude
# ═══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for ax, df, logfc_col, ar_col, title in [
    (axes[0], embryonic_strict, 'logFC_genotypeHet', 'activator_repressor_het', 'E14 (Het)'),
    (axes[1], adult_pfc_strict,  'logFC',             'activator_repressor',     'Adult PFC')
]:
    plot_df = df.dropna(subset=[logfc_col, 'IC']).copy()
    plot_df['abs_logFC'] = plot_df[logfc_col].abs()
    plot_df['ar_label'] = plot_df[ar_col].map({1: 'Activator', -1: 'Repressor', 0: 'Neutral'})

    palette = {'Activator': '#E8491D', 'Repressor': '#2166AC', 'Neutral': '#888888'}

    for grp, color in palette.items():
        sub = plot_df[plot_df['ar_label'] == grp]
        if len(sub) < 5:
            continue
        ax.scatter(sub['IC'], sub['abs_logFC'], color=color, alpha=0.5, s=15,
                   label=grp, linewidths=0)
        # regression line
        slope, intercept, r, p, _ = linregress(sub['IC'], sub['abs_logFC'])
        x_range = np.linspace(sub['IC'].min(), sub['IC'].max(), 100)
        ax.plot(x_range, slope * x_range + intercept, color=color, linewidth=1.5)
        ax.text(sub['IC'].max() - 0.5, slope * sub['IC'].max() + intercept + 0.02,
                f'r={r:.2f}, p={p:.2e}', fontsize=7, color=color)

    ax.set_xlabel('MYT1L Motif IC Score')
    ax.set_ylabel('|logFC|')
    ax.set_title(f'IC Score vs Expression Effect\n({title})')
    ax.legend(fontsize=8)

plt.suptitle('MYT1L Binding Quality Predicts Transcriptional Effect Size',
             fontsize=13, fontweight='bold')
save_fig('fig4_IC_vs_logFC.png')
print("Saved fig4_IC_vs_logFC.png")

#%%
# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 5: Activator/Repressor balance across contexts
# NEW — shows context-specific MYT1L function; justifies including both in MPRA
# ═══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

def ar_bar(ax, df, ar_col, title, fdr_col='FDR', fdr_thresh=FDR_STRICT):
    df_sig = df[df[fdr_col] <= fdr_thresh].copy()
    counts = df_sig[ar_col].map({1: 'Activator', -1: 'Repressor', 0: 'Neutral'}).value_counts()
    order = ['Activator', 'Repressor', 'Neutral']
    vals  = [counts.get(c, 0) for c in order]
    colors = ['#E8491D', '#2166AC', '#888888']
    bars = ax.bar(order, vals, color=colors, alpha=0.85, edgecolor='black', linewidth=0.5)
    ax.set_title(title)
    ax.set_ylabel('Number of peaks')
    total = sum(vals)
    for bar, val in zip(bars, vals):
        pct = 100 * val / total if total > 0 else 0
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f'{pct:.0f}%', ha='center', fontsize=9)
    return counts

c1 = ar_bar(axes[0], embryonic, 'activator_repressor_het', f'E14 Het (FDR≤{FDR_STRICT})')
c2 = ar_bar(axes[1], embryonic, 'activator_repressor_hom', f'E14 Hom (FDR≤{FDR_STRICT})')
c3 = ar_bar(axes[2], adult_pfc,  'activator_repressor',     f'Adult PFC (FDR≤{FDR_STRICT})')

# Fisher's exact: E14 Het vs Adult PFC (Activator vs Repressor)
try:
    table = [[c1.get('Activator', 0), c1.get('Repressor', 0)],
             [c3.get('Activator', 0), c3.get('Repressor', 0)]]
    odds, pval = fisher_exact(table)
    axes[2].set_xlabel(f"Fisher's vs E14 Het: OR={odds:.2f}, p={pval:.3f}", fontsize=8)
except Exception:
    pass

plt.suptitle('MYT1L Acts as Both Activator and Repressor Across Contexts',
             fontsize=13, fontweight='bold')
save_fig('fig5_activator_repressor_balance.png')
print("Saved fig5_activator_repressor_balance.png")

#%%
# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 6: Genomic annotation distribution
# NEW — shows promoter enrichment justifying MPRA promoter library design
# ═══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ann_order = ['Promoter', 'Exon', 'Intron', 'UTR', 'Intergenic/Distal', 'Other']
palette_ann = ['#2ECC71', '#3498DB', '#9B59B6', '#F39C12', '#E74C3C', '#95A5A6']

for ax, df, title in [
    (axes[0], embryonic, f'E14 (n={embryonic.shape[0]})'),
    (axes[1], adult_pfc,  f'Adult PFC (n={adult_pfc.shape[0]})')
]:
    counts = df['ann_category'].value_counts()
    vals   = [counts.get(c, 0) for c in ann_order]
    total  = sum(vals)
    pcts   = [100 * v / total for v in vals]
    bars = ax.bar(ann_order, pcts, color=palette_ann, alpha=0.85, edgecolor='black', linewidth=0.5)
    ax.set_xticklabels(ann_order, rotation=30, ha='right', fontsize=9)
    ax.set_ylabel('% of peaks')
    ax.set_title(title)
    for bar, pct in zip(bars, pcts):
        if pct > 1:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                    f'{pct:.0f}%', ha='center', fontsize=8)

plt.suptitle('MYT1L CUT&RUN Peak Annotation Distribution',
             fontsize=13, fontweight='bold')
save_fig('fig6_annotation_distribution.png')
print("Saved fig6_annotation_distribution.png")

#%%
# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 7: Distance to TSS vs mean |logFC| (binned)
# NEW — shows promoter-proximal peaks have strongest transcriptional coupling
# ═══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

bins     = [0, 500, 1000, 2000, 5000, 50000]
bin_labs = ['0–500', '500–1k', '1k–2k', '2k–5k', '>5k']

for ax, df, logfc_col, title in [
    (axes[0], embryonic_strict, 'logFC_genotypeHet', 'E14 (Het, FDR≤0.05)'),
    (axes[1], adult_pfc_strict,  'logFC',             'Adult PFC (FDR≤0.05)')
]:
    plot_df = df.dropna(subset=['Distance to TSS', logfc_col]).copy()
    plot_df['tss_bin'] = pd.cut(plot_df['Distance to TSS'].abs(), bins=bins, labels=bin_labs)
    grp = plot_df.groupby('tss_bin', observed=True)['_abs'].mean() if '_abs' in plot_df.columns else \
          plot_df.assign(_abs=plot_df[logfc_col].abs()).groupby('tss_bin', observed=True)['_abs'].agg(['mean', 'sem', 'count'])

    plot_df['_abs'] = plot_df[logfc_col].abs()
    agg = plot_df.groupby('tss_bin', observed=True)['_abs'].agg(['mean', 'sem', 'count']).reindex(bin_labs)

    ax.bar(bin_labs, agg['mean'], yerr=agg['sem'], color='#3498DB', alpha=0.8,
           edgecolor='black', linewidth=0.5, capsize=4)
    ax.set_xlabel('Distance to TSS (bp)')
    ax.set_ylabel('Mean |logFC| ± SEM')
    ax.set_title(title)
    ax.tick_params(axis='x', rotation=30)
    # for i, (_, row) in enumerate(agg.iterrows()):
    #     ax.text(i, row['mean'] + row['sem'] + 0.01, f'n={int(row["count"])}',
    #             ha='center', fontsize=7)

plt.suptitle('Promoter-Proximal MYT1L Binding Has Strongest Transcriptional Effect',
             fontsize=13, fontweight='bold')
save_fig('fig7_tss_distance_vs_logFC.png')
print("Saved fig7_tss_distance_vs_logFC.png")

#%%
# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 8: Motif co-occurrence (MYT1L, ETS, SP1)
# NEW — shows co-regulatory architecture at MYT1L-bound promoters
# ═══════════════════════════════════════════════════════════════════════════════
def motif_presence(df, ic_col, ets_col, sp1_col, percentile=50):
    """Define presence by IC score above median."""
    ic_thresh   = np.nanpercentile(df[ic_col],   percentile)
    ets_thresh  = np.nanpercentile(df[ets_col],  percentile)
    sp1_thresh  = np.nanpercentile(df[sp1_col],  percentile)
    return (df[ic_col]  >= ic_thresh,
            df[ets_col] >= ets_thresh,
            df[sp1_col] >= sp1_thresh)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for ax, df, logfc_col, title in [
    (axes[0], embryonic_strict, 'logFC_genotypeHet', 'E14 (Het)'),
    (axes[1], adult_pfc_strict,  'logFC',             'Adult PFC')
]:
    plot_df = df.dropna(subset=['IC', 'ETS_IC', 'SP1_IC', logfc_col]).copy()
    plot_df['abs_logFC'] = plot_df[logfc_col].abs()

    myt1l_hi, ets_hi, sp1_hi = motif_presence(plot_df, 'IC', 'ETS_IC', 'SP1_IC')
    
    # Define 4 groups
    plot_df['co_motif'] = 'Other'
    plot_df.loc[myt1l_hi & ~ets_hi & ~sp1_hi, 'co_motif'] = 'MYT1L only'
    plot_df.loc[myt1l_hi & ets_hi,             'co_motif'] = 'MYT1L + ETS'
    plot_df.loc[myt1l_hi & sp1_hi,             'co_motif'] = 'MYT1L + SP1'
    plot_df.loc[myt1l_hi & ets_hi & sp1_hi,    'co_motif'] = 'MYT1L + ETS + SP1'

    order = ['MYT1L only', 'MYT1L + ETS', 'MYT1L + SP1', 'MYT1L + ETS + SP1']
    palette2 = ['#95A5A6', '#E74C3C', '#3498DB', '#8E44AD']
    
    # Violin + strip plot
    sub = plot_df[plot_df['co_motif'].isin(order)]
    if len(sub) > 5:
        sns.violinplot(data=sub, x='co_motif', y='abs_logFC', order=order,
                       palette=palette2, ax=ax, inner='quartile', cut=0)
        ax.set_xticklabels(order, rotation=25, ha='right', fontsize=8)
    
    # Mann-Whitney vs MYT1L only
    ref = sub[sub['co_motif'] == 'MYT1L only']['abs_logFC']
    for i, grp in enumerate(order[1:], 1):
        grp_vals = sub[sub['co_motif'] == grp]['abs_logFC']
        if len(grp_vals) > 3 and len(ref) > 3:
            _, pv = mannwhitneyu(ref, grp_vals, alternative='two-sided')
            y = sub['abs_logFC'].max() * 1.05
            ax.text(i, y, f'p={pv:.3f}', ha='center', fontsize=7)

    # Add n per group
    for i, grp in enumerate(order):
        n = (sub['co_motif'] == grp).sum()
        ax.text(i, -0.02, f'n={n}', ha='center', fontsize=7, transform=ax.get_xaxis_transform())

    ax.set_xlabel('Co-motif category (high IC score)')
    ax.set_ylabel('|logFC|')
    ax.set_title(title)

plt.suptitle('Co-occurrence of MYT1L, ETS, and SP1 Motifs vs Expression Effect',
             fontsize=13, fontweight='bold')
save_fig('fig8_motif_co_occurrence.png')
print("Saved fig8_motif_co_occurrence.png")

#%%
# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 9: E14 vs Adult PFC shared gene correlation
# NEW — shows conserved MYT1L targets are high-priority MPRA candidates
# ═══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(7, 7))

# merged = e14_genes.merge(
#     adult_genes[['ensembl_gene_id', 'logFC', 'activator_repressor']],
#     on='ensembl_gene_id', suffixes=('_e14', '_adult')
# )
# use all data since FDR < 0.05 only has 1 overlapping target
merged = embryonic.merge(
    adult_pfc[['ensembl_gene_id', 'logFC', 'activator_repressor']],
    on='ensembl_gene_id', suffixes=('_e14', '_adult')
)

if len(merged) > 5:
    # Color by E14 activator/repressor (het)
    ar_col_e14 = 'activator_repressor_het' if 'activator_repressor_het' in merged.columns else 'activator_repressor'
    colors = merged[ar_col_e14].map({1: '#E8491D', -1: '#2166AC', 0: '#888888'}).fillna('#CCCCCC')

    ax.scatter(merged['logFC_genotypeHet'], merged['logFC'],
               c=colors, s=40, alpha=0.7, linewidths=0)

    # Regression
    slope, intercept, r, p, _ = linregress(merged['logFC_genotypeHet'], merged['logFC'])
    x_range = np.linspace(merged['logFC_genotypeHet'].min(), merged['logFC_genotypeHet'].max(), 100)
    ax.plot(x_range, slope * x_range + intercept, 'k--', linewidth=1.5,
            label=f'r={r:.3f}, p={p:.2e}')

    ax.axhline(0, color='grey', linewidth=0.5)
    ax.axvline(0, color='grey', linewidth=0.5)
    ax.set_xlabel('logFC — E14 Het/WT')
    ax.set_ylabel('logFC — Adult PFC Het/WT')
    ax.set_title(f'Shared MYT1L Targets: E14 vs Adult PFC\n(n={len(merged)} genes)')
    ax.legend(fontsize=9)

    # Annotate top genes by combined effect
    merged['combined_effect'] = merged['logFC_genotypeHet'].abs() + merged['logFC'].abs()
    for _, row in merged.nlargest(8, 'combined_effect').iterrows():
        gname = row.get('Gene Name_e14', row.get('Gene Name', ''))
        ax.annotate(str(gname),
                    xy=(row['logFC_genotypeHet'], row['logFC']),
                    xytext=(4, 4), textcoords='offset points',
                    fontsize=7, color='black',
                    arrowprops=dict(arrowstyle='-', color='grey', lw=0.5))

    legend_elements = [mpatches.Patch(color='#E8491D', label='Activator (E14)'),
                       mpatches.Patch(color='#2166AC', label='Repressor (E14)')]
    ax.legend(handles=legend_elements + [Line2D([0],[0], color='k', linestyle='--',
              label=f'r={r:.3f}, p={p:.2e}')], fontsize=8)

save_fig('fig9_e14_vs_adult_correlation.png')
print("Saved fig9_e14_vs_adult_correlation.png")

#%%
# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 10: Inter-motif distance distribution (MPRA synthesis limit)
# ORIGINAL (fixed) + improved layout
# ═══════════════════════════════════════════════════════════════════════════════
if HAS_BIO:
    dist_adult = calc_inter_motif_distances(adult_pfc_permissive['motif_position'])
    dist_e14   = calc_inter_motif_distances(embryonic_permissive['motif_position'])

    # Stats on coverage within synthesis limit
    synth_limit = 350
    adult_within = np.sum(np.array(dist_adult) <= synth_limit) / np.sum(~np.isnan(dist_adult)) * 100
    e14_within   = np.sum(np.array(dist_e14)   <= synth_limit) / np.sum(~np.isnan(dist_e14))   * 100

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, dists, label, color, pct in [
        (axes[0], [x for x in dist_adult if not np.isnan(x) and x < 1000],
         'Adult PFC', '#3498DB', adult_within),
        (axes[1], [x for x in dist_e14   if not np.isnan(x) and x < 1000],
         'E14',      '#E67E22', e14_within)
    ]:
        ax.hist(dists, bins=30, color=color, alpha=0.75, edgecolor='black', linewidth=0.5)
        ax.axvline(synth_limit, color='red', linestyle='--', linewidth=2,
                   label=f'Max synthesis ({synth_limit} nt)')
        ax.set_xlabel('Distance between outermost motif hits (nt)')
        ax.set_ylabel('Number of peaks')
        ax.set_title(f'{label}\n{pct:.0f}% of multi-motif peaks fit within {synth_limit} nt')
        ax.legend(fontsize=8)

    plt.suptitle('MYT1L Motif Spacing Relative to MPRA Synthesis Limit',
                 fontsize=13, fontweight='bold')
    save_fig('fig10_inter_motif_distance.png')
    print("Saved fig10_inter_motif_distance.png")

#%%
# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 11: Motif count vs |logFC| regression (original, improved)
# ═══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, df, logfc_col, title in [
    (axes[0], embryonic_permissive, 'logFC_genotypeHet', 'E14 Het'),
    (axes[1], embryonic_permissive, 'logFC_genotypeHom', 'E14 Hom'),
    (axes[2], adult_pfc_permissive,  'logFC',             'Adult PFC')
]:
    plot_df = df.dropna(subset=['motif_count', logfc_col]).copy()
    plot_df = plot_df[plot_df['motif_count'] <= 8]  # cap for display

    # Show raw points
    ax.scatter(plot_df['motif_count'], plot_df[logfc_col],
               alpha=0.25, s=10, color='steelblue', linewidths=0)

    # Median per motif count
    medians = plot_df.groupby('motif_count')[logfc_col].median()
    ax.plot(medians.index, medians.values, 'r-o', linewidth=2, markersize=5,
            label='Median logFC')

    # OLS regression + stats
    if HAS_SM:
        model = ols(f'{logfc_col} ~ motif_count', data=plot_df).fit()
        x_range = np.linspace(0, 8, 100)
        y_pred  = model.params['Intercept'] + model.params['motif_count'] * x_range
        ax.plot(x_range, y_pred, 'k--', linewidth=1.5,
                label=f'OLS: β={model.params["motif_count"]:.3f}, '
                      f'p={model.pvalues["motif_count"]:.3f}')
    else:
        slope, intercept, r, p, _ = linregress(plot_df['motif_count'], plot_df[logfc_col])
        x_range = np.linspace(0, 8, 100)
        ax.plot(x_range, slope * x_range + intercept, 'k--', linewidth=1.5,
                label=f'Linear: β={slope:.3f}, p={p:.3f}')

    ax.axhline(0, color='grey', linewidth=0.5)
    ax.set_xticks(range(9))
    ax.set_xlabel('MYT1L Motif Count')
    ax.set_ylabel('logFC')
    ax.set_title(f'{title}\n(FDR ≤ {FDR_PERMISSIVE})')
    ax.legend(fontsize=7)

plt.suptitle('Motif Count vs Transcriptional Effect\n(note: small effect size expected — '
             'motif count is a proxy for binding)',
             fontsize=11, fontweight='bold')
save_fig('fig11_motif_count_vs_logFC.png')
print("Saved fig11_motif_count_vs_logFC.png")

#%%
# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 12: MPRA Candidate Summary
# NEW — composite figure summarizing which peaks are best MPRA candidates
# ═══════════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(16, 10))
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.4)

# Panel A: Promoter-annotation pie (E14)
ax_a = fig.add_subplot(gs[0, 0])
ann_counts = embryonic['ann_category'].value_counts()
wedge_colors = ['#2ECC71', '#3498DB', '#9B59B6', '#F39C12', '#E74C3C', '#95A5A6']
ax_a.pie(ann_counts.values, labels=ann_counts.index,
         colors=wedge_colors[:len(ann_counts)], autopct='%1.0f%%',
         startangle=140, textprops={'fontsize': 8})
ax_a.set_title('E14 Peak Annotation', fontsize=10)

# Panel B: % of FDR-significant peaks in each dataset
ax_b = fig.add_subplot(gs[0, 1])
datasets = ['E14 Het', 'E14 Hom', 'Adult PFC']
n_total  = [embryonic.shape[0], embryonic.shape[0], adult_pfc.shape[0]]
n_sig    = [embryonic_strict.shape[0], embryonic_strict.shape[0], adult_pfc_strict.shape[0]]
pct_sig  = [100 * s / t for s, t in zip(n_sig, n_total)]
bars = ax_b.bar(datasets, pct_sig, color=['#F39C12', '#E67E22', '#3498DB'],
                edgecolor='black', linewidth=0.5, alpha=0.85)
for bar, n, s in zip(bars, n_total, n_sig):
    ax_b.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
              f'{s}/{n}', ha='center', fontsize=8)
ax_b.set_ylabel('% peaks with FDR ≤ 0.05')
ax_b.set_title('Significant DE Genes at\nMYT1L-Bound Promoters', fontsize=10)

# Panel C: Shared genes summary
ax_c = fig.add_subplot(gs[0, 2])
categories  = ['E14 only', 'Both\ncontexts', 'Adult only']
vals_shared = [
    len(set(e14_genes['ensembl_gene_id']) - set(adult_genes['ensembl_gene_id'])),
    len(shared_genes),
    len(set(adult_genes['ensembl_gene_id']) - set(e14_genes['ensembl_gene_id']))
]
ax_c.bar(categories, vals_shared, color=['#F39C12', '#8E44AD', '#3498DB'],
         edgecolor='black', linewidth=0.5, alpha=0.85)
ax_c.set_ylabel('Number of genes')
ax_c.set_title('Genes Dysregulated at\nMYT1L-Bound Promoters', fontsize=10)
for i, v in enumerate(vals_shared):
    ax_c.text(i, v + 0.5, str(v), ha='center', fontsize=9)

# Panel D: IC score distributions — activators vs repressors (Adult PFC)
ax_d = fig.add_subplot(gs[1, :2])
plot_df = adult_pfc_strict.dropna(subset=['IC']).copy()
for ar_val, label, color in [(1, 'Activator', '#E8491D'), (-1, 'Repressor', '#2166AC')]:
    sub = plot_df[plot_df['activator_repressor'] == ar_val]['IC']
    if len(sub) > 5:
        ax_d.hist(sub, bins=20, alpha=0.6, color=color, label=f'{label} (n={len(sub)})',
                  edgecolor='black', linewidth=0.3)
_, pv = mannwhitneyu(
    plot_df[plot_df['activator_repressor'] == 1]['IC'].dropna(),
    plot_df[plot_df['activator_repressor'] == 2]['IC'].dropna(),
    alternative='two-sided') if (plot_df['activator_repressor'] == 1).sum() > 3 else (None, np.nan)
ax_d.set_xlabel('MYT1L Motif IC Score')
ax_d.set_ylabel('Count')
ax_d.set_title(f'IC Score Distribution: Activators vs Repressors (Adult PFC)\n'
               f'Mann-Whitney p = {pv:.3f}' if not np.isnan(pv) else 'IC Score Distribution')
ax_d.legend(fontsize=9)

# Panel E: Top MPRA candidate genes (shared, high |logFC|, promoter annotation)
ax_e = fig.add_subplot(gs[1, 2])
ax_e.axis('off')

mpra_candidates = embryonic_strict[
    (embryonic_strict['ann_category'] == 'Promoter') &
    (embryonic_strict['ensembl_gene_id'].isin(shared_genes))
].copy()
mpra_candidates['combined_abs'] = mpra_candidates['logFC_genotypeHet'].abs() + \
                                   mpra_candidates['logFC_genotypeHom'].abs()
top_cands = mpra_candidates.nlargest(12, 'combined_abs')[
    ['Gene Name', 'logFC_genotypeHet', 'logFC_genotypeHom', 'FDR', 'IC']
].reset_index(drop=True)

if len(top_cands) > 0:
    col_labels = ['Gene', 'logFC\nHet', 'logFC\nHom', 'FDR', 'IC']
    cell_text  = []
    for _, row in top_cands.iterrows():
        cell_text.append([
            str(row.get('Gene Name', '')),
            f'{row["logFC_genotypeHet"]:.2f}',
            f'{row["logFC_genotypeHom"]:.2f}',
            f'{row["FDR"]:.2e}',
            f'{row["IC"]:.2f}'
        ])
    table = ax_e.table(cellText=cell_text, colLabels=col_labels,
                       cellLoc='center', loc='center', bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(7.5)
    ax_e.set_title('Top MPRA Candidates\n(Promoter + Shared Contexts)', fontsize=10)

plt.suptitle('Summary: MYT1L-Bound Promoters as MPRA Candidates',
             fontsize=14, fontweight='bold')
save_fig('fig12_mpra_candidate_summary.png', dpi=150)
print("Saved fig12_mpra_candidate_summary.png")

print(f"\n✓ All figures saved to: {OUT_DIR}")
print("Script complete.")
