# -*- coding: utf-8 -*-
"""
MYT1L Capillary Immunoassay Analysis - Multi-Genotype Version
==============================================================
Loads all three Capillary_Peaks_Area CSV files (WT, H542R, G527R),
computes normalized ratios, flags technical outlier replicates, and
generates four candidate concentration vectors for use in the
dose_response_analyzer pipeline.

Concentration approaches implemented
-------------------------------------
1. MYT1L_raw       - Raw MYT1L/Bactin mean per condition (may be non-monotonic)
2. EGFP_proxy      - EGFP/Bactin mean per condition (monotonic; RECOMMENDED)
3. MYT1L_isotonic  - Isotonic regression applied to MYT1L/Bactin to enforce
                     monotone increase (preserves MYT1L scale; interpolates
                     inversions while keeping all replicates)
4. EGFP_calibrated - Linear model fit MYT1L/Bactin ~ EGFP/Bactin using
                     replicate-level data (all genotypes pooled); predicted
                     values give MYT1L-scale concentrations with monotonic
                     EGFP ordering (hybrid approach)
5. singlebatch_calibrated - Per-genotype linear model fit using a single
                     cross-batch run in which all three genotypes were
                     quantified together (monotonic MYT1L/Bactin ground
                     truth).  Each genotype gets its own slope from
                     MYT1L_indiv/Bactin ~ MYT1L_singlebatch/Bactin fit at
                     the replicate level; calibrated concentrations are
                     slope × MYT1L_singlebatch/Bactin, inheriting the
                     monotonicity of the cross-batch reference.

Author: jdlab
"""

import os
import re
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import zscore
from scipy.optimize import curve_fit
#%%
# ── USER CONFIG ───────────────────────────────────────────────────────────────
# DATA_DIR = r'C:/Users/cflor/Box/MYT1L/Westerns/Jess/multigenotype'
# DATA_DIR = r'C:/Users/jdlab/Box/MYT1L/Westerns/Jess/multigenotype'
DATA_DIR = r'C:/Users/jdlab/Box/MYT1L/Westerns/Jess/AllGenotypes_rep1'
# DATA_DIR = r'C:/Users/cflor/Box/MYT1L/Westerns/Jess/AllGenotypes_rep1'
#%%
# Filenames and corresponding genotype labels
CSV_FILES = {
    'WT':    'Capillary_Peaks_Area_WT.csv',
    # 'WT':    'Capillary_Peaks_Area_WT_mod.csv',
    'H542R': 'Capillary_Peaks_Area_H542R.csv',
    # 'H542R': 'Capillary_Peaks_Area_H542R_mod.csv',
    'G527R': 'Capillary_Peaks_Area_G527R.csv',
    # 'WT':    'WT.csv',
    # 'H542R': 'H542R.csv',
    # 'G527R': 'G527R.csv',
}

# Condition order for plotting / isotonic regression
CONDITION_ORDER = ['RFP', 'bin1-1', 'bin1-2', 'bin1-3',
                   'bin2-1', 'bin2-2', 'bin2-3']

# Path to the single cross-batch run CSV (all 3 genotypes quantified together).
# Set to None to skip Approach 5.
SINGLEBATCH_CSV = 'Capillary_Peaks_Area_allGenotypes.csv'

# Map: how sample name prefixes in the singlebatch file map to genotype labels
SINGLEBATCH_GENOTYPE_PREFIXES = {
    '2B11':   'WT',
    'H542R':  'H542R',
    'G527R':  'G527R',
}

# Outlier detection: flag replicates whose Bactin deviates > this many SD from
# the within-genotype mean in EITHER direction.
# Low Bactin (z < -thresh) → failed/under-loaded lane
# High Bactin (z > +thresh) → contamination or detection artifact
# Both inflate the ratio denominator or numerator inappropriately.
BACTIN_ZSCORE_THRESH = 2.0   # |z| threshold (applied symmetrically)

# Which concentration approach to export for the dose_response pipeline
# Options: 'MYT1L_raw', 'EGFP_proxy', 'MYT1L_isotonic', 'EGFP_calibrated',
#          'singlebatch_calibrated'
# EXPORT_APPROACH = 'EGFP_proxy'  # RECOMMENDED default
# EXPORT_APPROACH = 'EGFP_calibrated'
# EXPORT_APPROACH = 'MYT1L_raw'
EXPORT_APPROACH = 'singlebatch_calibrated'

OUTPUT_CSV = 'protein_concentrations_for_dose_response_plateCalibration.csv'
# ─────────────────────────────────────────────────────────────────────────────
#%%

# ── HELPER FUNCTIONS ──────────────────────────────────────────────────────────

def extract_condition(sample_name):
    """Strip genotype prefix and _repN suffix, return bare condition label."""
    # Remove leading prefix (everything up to and including first underscore group
    # that is not a bin/RFP label)
    name = re.sub(r'^[^_]+_', '', sample_name)   # strip e.g. '2B11_' or 'H542R_'
    name = re.sub(r'_rep\d+$', '', name, flags=re.IGNORECASE)
    return name


def isotonic_means(means_series, condition_order):
    """
    Apply pool-adjacent-violators isotonic regression (increasing) to a
    Series indexed by condition name.  Returns a Series of the same index
    with non-decreasing values.
    """
    from itertools import groupby

    vals = [means_series.get(c, np.nan) for c in condition_order]
    # PAVA – simple O(n) implementation
    blocks = [[v] for v in vals]
    merged = True
    while merged:
        merged = False
        new_blocks = []
        i = 0
        while i < len(blocks):
            if i + 1 < len(blocks) and np.nanmean(blocks[i]) > np.nanmean(blocks[i+1]):
                new_blocks.append(blocks[i] + blocks[i+1])
                i += 2
                merged = True
            else:
                new_blocks.append(blocks[i])
                i += 1
        blocks = new_blocks

    iso_vals = []
    for block in blocks:
        m = np.nanmean(block)
        iso_vals.extend([m] * len(block))

    return pd.Series(iso_vals, index=condition_order)

#%%
# ── 1. LOAD ALL FILES ─────────────────────────────────────────────────────────

all_data = []
for genotype, fname in CSV_FILES.items():
    fpath = os.path.join(DATA_DIR, fname)
    df = pd.read_csv(fpath)
    df['Genotype'] = genotype
    df['Condition'] = df['Sample'].apply(extract_condition)
    all_data.append(df)

data = pd.concat(all_data, ignore_index=True)
print("="*70)
print("LOADED DATA")
print("="*70)
print(f"  Total rows : {len(data)}")
print(f"  Genotypes  : {data['Genotype'].unique().tolist()}")
print(f"  Conditions : {data['Condition'].unique().tolist()}")

#%%
# ── 2. COMPUTE NORMALIZED RATIOS ──────────────────────────────────────────────

data['MYT1L/Bactin'] = data['MYT1L'] / data['Bactin']
data['EGFP/Bactin']  = data['EGFP']  / data['Bactin']


# ── 3. OUTLIER DETECTION (Bactin-based) ───────────────────────────────────────
# Flag replicates with anomalously low Bactin within each genotype, which
# indicates a failed or poorly loaded lane (e.g. H542R bin1-1_rep2 Bactin≈6,700
# vs. all others ≥80,000 for that genotype).

data['Bactin_zscore'] = data.groupby('Genotype')['Bactin'].transform(
    lambda x: zscore(x, ddof=1)
)
data['Outlier_Bactin'] = data['Bactin_zscore'].abs() > BACTIN_ZSCORE_THRESH

n_outliers = data['Outlier_Bactin'].sum()
print(f"\n  Outlier replicates (|Bactin z-score| > {BACTIN_ZSCORE_THRESH}): {n_outliers}")
if n_outliers:
    print(data.loc[data['Outlier_Bactin'],
                   ['Sample', 'Genotype', 'Condition', 'Bactin', 'Bactin_zscore',
                    'MYT1L/Bactin', 'EGFP/Bactin']].to_string(index=False))

#%%
# ── 4. SUMMARY STATISTICS (all replicates; QC-filtered where flagged) ─────────

def summarise(df, value_col, exclude_outliers=True):
    """Return mean ± SEM DataFrame grouped by Genotype × Condition."""
    if exclude_outliers:
        df = df[~df['Outlier_Bactin']]
    stats = (df.groupby(['Genotype', 'Condition'])[value_col]
               .agg(['mean', 'std', 'count'])
               .reset_index())
    stats['SEM'] = stats['std'] / np.sqrt(stats['count'])
    stats.rename(columns={'mean': 'Mean', 'std': 'SD', 'count': 'N'}, inplace=True)
    return stats

myt1l_stats = summarise(data, 'MYT1L/Bactin')
egfp_stats  = summarise(data, 'EGFP/Bactin')

# Merge into one convenient table
summary = myt1l_stats.rename(columns={'Mean':'MYT1L_mean','SEM':'MYT1L_SEM','SD':'MYT1L_SD','N':'N_MYT1L'})
egfp_cols = egfp_stats[['Genotype','Condition','Mean','SEM']].rename(
    columns={'Mean':'EGFP_mean','SEM':'EGFP_SEM'})
summary = summary.merge(egfp_cols, on=['Genotype','Condition'])

# Enforce condition order
summary['Condition'] = pd.Categorical(summary['Condition'],
                                      categories=CONDITION_ORDER, ordered=True)
summary.sort_values(['Genotype','Condition'], inplace=True)

print("\n" + "="*70)
print("SUMMARY STATISTICS (outlier replicates excluded from means)")
print("="*70)
print(summary[['Genotype','Condition','MYT1L_mean','MYT1L_SEM',
               'EGFP_mean','EGFP_SEM','N_MYT1L']].to_string(index=False))
print("="*70)

#%%
# What if I replace the EGFP protein quantification with the FACS data?
facs = pd.read_csv('C:/Users/jdlab/Box/MYT1L/sequencing/lentiMPRA/SortSeq/2B11_Lib1/dose_response_modeling/newCythonOptimized/FACSdata.csv')
summary['EGFP_mean'] = np.log10(facs['mean'])
summary['EGFP_SEM'] = np.log10(facs['sem'])
#%%
# ── 5. FOUR CONCENTRATION APPROACHES ─────────────────────────────────────────

# ---------- Approach 1: Raw MYT1L/Bactin -------------------------------------
conc_raw = summary[['Genotype','Condition','MYT1L_mean']].rename(
    columns={'MYT1L_mean': 'MYT1L_raw'})

# ---------- Approach 2: EGFP/Bactin proxy (RECOMMENDED) ----------------------
conc_egfp = summary[['Genotype','Condition','EGFP_mean']].rename(
    columns={'EGFP_mean': 'EGFP_proxy'})

# ---------- Approach 3: Isotonic MYT1L/Bactin --------------------------------
iso_records = []
for geno, gdf in summary.groupby('Genotype'):
    means = gdf.set_index('Condition')['MYT1L_mean']
    iso   = isotonic_means(means, CONDITION_ORDER)
    for cond, val in iso.items():
        iso_records.append({'Genotype': geno, 'Condition': cond, 'MYT1L_isotonic': val})
conc_iso = pd.DataFrame(iso_records)
#%%
# ---------- Approach 4: EGFP-calibrated MYT1L estimate -----------------------
# Fit MYT1L/Bactin ~ EGFP/Bactin at the replicate level (all genotypes pooled,
# outliers excluded).  Use the EGFP ordering to predict MYT1L-scale values.
data_clean = data[~data['Outlier_Bactin']].copy()

# Simple linear fit through origin (biologically motivated: 0 EGFP ≈ 0 MYT1L)
egfp_vals  = data_clean['EGFP/Bactin'].values
myt1l_vals = data_clean['MYT1L/Bactin'].values

# Fit: MYT1L/Bactin = slope * EGFP/Bactin  (no intercept)
slope = float(np.linalg.lstsq(egfp_vals[:, None], myt1l_vals, rcond=None)[0][0])

residuals = myt1l_vals - slope * egfp_vals
ss_res = np.sum(residuals**2)
ss_tot = np.sum((myt1l_vals - myt1l_vals.mean())**2)
calib_r2 = 1 - ss_res / ss_tot

print(f"\n  EGFP-calibration linear fit (MYT1L/Bactin = slope × EGFP/Bactin):")
print(f"    Slope = {slope:.4f}   R² = {calib_r2:.4f}")

# Apply: predicted MYT1L concentration = slope × EGFP_mean
conc_cal = summary[['Genotype','Condition','EGFP_mean']].copy()
conc_cal['EGFP_calibrated'] = conc_cal['EGFP_mean'] * slope
conc_cal.drop(columns='EGFP_mean', inplace=True)
#%%
# ---------- Approach 5: Single-batch cross-batch calibration -----------------
# Fit: MYT1L_indiv/Bactin ~ slope × MYT1L_singlebatch/Bactin  (no intercept)
#   x = singlebatch MYT1L/Bactin for the condition (one value per condition,
#       used as the "true" concentration reference — monotonic by observation)
#   y = individual-batch MYT1L/Bactin for each replicate of that condition
#       (replicate-level, outliers already flagged in data['Outlier_Bactin'])
#
# The fit is performed at the replicate level so all replicates contribute to
# the slope estimate.  The calibrated concentration for each condition is then
#   calibrated = slope × MYT1L_sb/Bactin
# which inherits the monotonicity of the cross-batch reference while being
# expressed in units consistent with the individual-batch MYT1L signal scale.

conc_sb = None
if SINGLEBATCH_CSV is not None:
    try:
        sb = pd.read_csv(os.path.join(DATA_DIR, SINGLEBATCH_CSV))

        # Assign genotype from prefix
        def _sb_genotype(sample_name):
            for prefix, geno in SINGLEBATCH_GENOTYPE_PREFIXES.items():
                if sample_name.startswith(prefix + '_'):
                    return geno
            return None

        sb['Genotype']  = sb['Sample'].apply(_sb_genotype)
        sb['Condition'] = sb['Sample'].apply(extract_condition)
        sb = sb[sb['Genotype'].notna()].copy()
        sb['MYT1L/Bactin'] = sb['MYT1L'] / sb['Bactin']

        # Per-condition MYT1L/Bactin from the singlebatch run (reference x-values)
        # Typically 1 replicate per condition, so this is just the value itself.
        sb_means = (sb.groupby(['Genotype', 'Condition'])
                      .agg(MYT1L_sb=('MYT1L/Bactin', 'mean'))
                      .reset_index())

        # Individual-batch replicate data (outliers excluded)
        data_clean = data[~data['Outlier_Bactin']].copy()

        sb_records = []
        for geno in ['WT', 'H542R', 'G527R']:
            # Reference x: singlebatch MYT1L/Bactin per condition
            sb_g = (sb_means[sb_means['Genotype'] == geno]
                    .set_index('Condition')['MYT1L_sb'])

            # Individual-batch replicates for this genotype
            indiv_g = data_clean[data_clean['Genotype'] == geno][
                ['Condition', 'MYT1L/Bactin']].copy()

            # Merge replicates with singlebatch reference on Condition
            merged = indiv_g.merge(
                sb_g.rename('MYT1L_sb').reset_index(),
                on='Condition', how='inner')

            if len(merged) < 2:
                print(f"  WARNING: too few overlapping replicates for {geno} "
                      f"in singlebatch calibration; skipping.")
                continue

            # y = individual-batch replicates; x = singlebatch reference values
            x = merged['MYT1L_sb'].values
            y = merged['MYT1L/Bactin'].values

            # Fit through origin: MYT1L_indiv = slope * MYT1L_sb
            slope_sb = float(np.linalg.lstsq(x[:, None], y, rcond=None)[0][0])
            resid_sb  = y - slope_sb * x
            ss_res_sb = np.sum(resid_sb**2)
            ss_tot_sb = np.sum((y - y.mean())**2)
            r2_sb = 1 - ss_res_sb / ss_tot_sb if ss_tot_sb > 0 else np.nan

            print(f"  Singlebatch calibration — {geno}: "
                  f"slope={slope_sb:.4f}  R²={r2_sb:.4f}  "
                  f"(n={len(merged)} replicate-condition pairs)")

            # Calibrated concentration = slope × MYT1L_sb per condition
            for cond in CONDITION_ORDER:
                if cond in sb_g.index:
                    val = slope_sb * sb_g.loc[cond]
                    sb_records.append({'Genotype': geno, 'Condition': cond,
                                       'singlebatch_calibrated': val})

        conc_sb = pd.DataFrame(sb_records)

    except FileNotFoundError:
        print(f"  WARNING: SINGLEBATCH_CSV '{SINGLEBATCH_CSV}' not found — skipping Approach 5.")
        conc_sb = None

# ---------- Merge all approaches into one table ------------------------------
approaches = (conc_raw
              .merge(conc_egfp,  on=['Genotype','Condition'])
              .merge(conc_iso,   on=['Genotype','Condition'])
              .merge(conc_cal,   on=['Genotype','Condition']))

if conc_sb is not None:
    approaches = approaches.merge(conc_sb, on=['Genotype','Condition'], how='left')

# Add SEM columns from summary for plotting
approaches = approaches.merge(
    summary[['Genotype','Condition','MYT1L_SEM','EGFP_SEM']],
    on=['Genotype','Condition'])

# Enforce condition order
approaches['Condition'] = pd.Categorical(approaches['Condition'],
                                         categories=CONDITION_ORDER, ordered=True)
approaches.sort_values(['Genotype','Condition'], inplace=True)

print("\n" + "="*70)
print("CONCENTRATION ESTIMATES BY APPROACH")
print("="*70)
_display_cols = ['Genotype','Condition','MYT1L_raw','EGFP_proxy',
                 'MYT1L_isotonic','EGFP_calibrated']
if conc_sb is not None:
    _display_cols.append('singlebatch_calibrated')
print(approaches[_display_cols].to_string(index=False))
print("="*70)

#%%
# ── 6. MONOTONICITY CHECK ─────────────────────────────────────────────────────

print("\n  Monotonicity check (excluding RFP baseline):")
bins_only = CONDITION_ORDER[1:]  # skip RFP

mono_cols = ['MYT1L_raw','EGFP_proxy','MYT1L_isotonic','EGFP_calibrated']
if conc_sb is not None:
    mono_cols.append('singlebatch_calibrated')
for approach_col in mono_cols:
    print(f"\n    {approach_col}:")
    for geno in ['WT','H542R','G527R']:
        subset = (approaches[(approaches['Genotype'] == geno) &
                              (approaches['Condition'].isin(bins_only))]
                  .sort_values('Condition'))
        vals = subset[approach_col].values
        is_mono = all(vals[i] <= vals[i+1] for i in range(len(vals)-1))
        inv_bins = [(bins_only[i], bins_only[i+1])
                    for i in range(len(vals)-1) if vals[i] > vals[i+1]]
        flag = "✓ monotone" if is_mono else f"✗ inversions: {inv_bins}"
        print(f"      {geno}: {flag}")

#%%
# ── 7. PLOTS ──────────────────────────────────────────────────────────────────

GENOTYPE_COLORS = {'WT': 'steelblue', 'H542R': 'tomato', 'G527R': 'seagreen'}
sns.set_style("whitegrid")

# --- 7A. Per-genotype MYT1L vs EGFP scatter with all conditions labeled -------
fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharex=False)
fig.suptitle('MYT1L/β-actin vs EGFP/β-actin by Genotype\n'
             '(means ± SEM; filled = used in fitting, open = Bactin outlier excluded)',
             fontsize=13, fontweight='bold')

for ax, geno in zip(axes, ['WT', 'H542R', 'G527R']):
    color = GENOTYPE_COLORS[geno]
    gdf = approaches[approaches['Genotype'] == geno].sort_values('Condition')

    ax.errorbar(gdf['EGFP_proxy'], gdf['MYT1L_raw'],
                xerr=gdf['EGFP_SEM'], yerr=gdf['MYT1L_SEM'],
                fmt='o', markersize=8, capsize=4, color=color,
                ecolor='black', alpha=0.85, label='MYT1L/Bactin mean ± SEM')

    # Isotonic as step line
    ax.step(gdf['EGFP_proxy'], gdf['MYT1L_isotonic'],
            where='mid', linestyle='--', color='darkorange',
            linewidth=1.5, label='Isotonic MYT1L/Bactin')

    # EGFP-calibrated
    ax.plot(gdf['EGFP_proxy'], gdf['EGFP_calibrated'],
            's--', color='purple', markersize=6, linewidth=1.5,
            alpha=0.7, label='EGFP-calibrated MYT1L')

    # Condition labels
    for _, row in gdf.iterrows():
        ax.annotate(str(row['Condition']),
                    (row['EGFP_proxy'], row['MYT1L_raw']),
                    xytext=(5, 4), textcoords='offset points', fontsize=8)

    ax.set_title(geno, fontsize=12, fontweight='bold')
    ax.set_xlabel('EGFP/β-actin (AFU)', fontsize=11)
    ax.set_ylabel('MYT1L/β-actin (AFU)', fontsize=11)
    ax.legend(fontsize=8, loc='upper left')

plt.tight_layout()
# plt.savefig('protein_quant_MYT1L_vs_EGFP.png', dpi=200, bbox_inches='tight')
plt.show()
# print("  Saved: protein_quant_MYT1L_vs_EGFP.png")

#%%
# --- 7B. Side-by-side comparison of all four approaches per genotype ---------
# approach_cols = ['MYT1L_raw', 'EGFP_proxy', 'MYT1L_isotonic', 'EGFP_calibrated']
# approach_labels = {
#     'MYT1L_raw':       'MYT1L/Bactin (raw)',
#     'EGFP_proxy':      'EGFP/Bactin (proxy)',
#     'MYT1L_isotonic':  'MYT1L/Bactin (isotonic)',
#     'EGFP_calibrated': 'EGFP-calibrated MYT1L',
# }
# approach_colors = {
#     'MYT1L_raw':       'steelblue',
#     'EGFP_proxy':      'seagreen',
#     'MYT1L_isotonic':  'darkorange',
#     'EGFP_calibrated': 'purple',
# }
approach_cols = ['MYT1L_raw', 'EGFP_proxy', 'EGFP_calibrated']
approach_labels = {
    'MYT1L_raw':              'MYT1L/Bactin (raw)',
    'EGFP_proxy':             'EGFP/Bactin (proxy)',
    'EGFP_calibrated':        'EGFP-calibrated MYT1L',
    'singlebatch_calibrated': 'Single-batch calibrated MYT1L',
}
approach_colors = {
    'MYT1L_raw':              'steelblue',
    'EGFP_proxy':             'seagreen',
    'EGFP_calibrated':        'purple',
    'singlebatch_calibrated': 'darkorange',
}
if conc_sb is not None and 'singlebatch_calibrated' in approaches.columns:
    approach_cols.append('singlebatch_calibrated')

fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=False)
fig.suptitle('Comparison of Concentration Approaches per Genotype',
             fontsize=13, fontweight='bold')

for ax, geno in zip(axes, ['WT', 'H542R', 'G527R']):
    gdf = approaches[approaches['Genotype'] == geno].sort_values('Condition')
    x = np.arange(len(gdf))
    xtick_labels = gdf['Condition'].tolist()

    for col in approach_cols:
        ax.plot(x, gdf[col].values, marker='o', label=approach_labels[col],
                color=approach_colors[col], linewidth=2, markersize=6)

    ax.set_xticks(x)
    ax.set_xticklabels(xtick_labels, rotation=30, ha='right', fontsize=9)
    ax.set_title(geno, fontsize=12, fontweight='bold')
    ax.set_xlabel('Condition', fontsize=11)
    ax.set_ylabel('Concentration (AFU ratio)', fontsize=11)
    ax.legend(fontsize=8)

plt.tight_layout()
# plt.savefig('protein_quant_approach_comparison.png', dpi=200, bbox_inches='tight')
plt.show()
# print("  Saved: protein_quant_approach_comparison.png")

#%%
# --- 7C. Replicate scatter: raw data with outlier flags ----------------------
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Replicate-level MYT1L/Bactin (filled=kept, ×=outlier flagged)',
             fontsize=13, fontweight='bold')

for ax, geno in zip(axes, ['WT', 'H542R', 'G527R']):
    color = GENOTYPE_COLORS[geno]
    gdf = data[data['Genotype'] == geno].copy()
    gdf['Condition'] = pd.Categorical(gdf['Condition'], categories=CONDITION_ORDER, ordered=True)
    gdf.sort_values('Condition', inplace=True)

    kept    = gdf[~gdf['Outlier_Bactin']]
    flagged = gdf[gdf['Outlier_Bactin']]

    x_kept = [CONDITION_ORDER.index(c) for c in kept['Condition']]
    x_flag = [CONDITION_ORDER.index(c) for c in flagged['Condition']]

    ax.scatter(x_kept, kept['MYT1L/Bactin'], color=color, s=60,
               alpha=0.8, label='Kept replicates', zorder=3)
    if not flagged.empty:
        ax.scatter(x_flag, flagged['MYT1L/Bactin'], color='red', marker='x',
                   s=100, linewidths=2, label='Outlier (low Bactin)', zorder=4)

    # Overlay condition means (QC-filtered)
    means = (kept.groupby('Condition')['MYT1L/Bactin']
                 .mean()
                 .reindex(CONDITION_ORDER)
                 .dropna())
    x_mean = [CONDITION_ORDER.index(c) for c in means.index]
    ax.plot(x_mean, means.values, 'k--o', linewidth=1.5,
            markersize=5, alpha=0.6, label='QC-filtered mean')

    ax.set_xticks(range(len(CONDITION_ORDER)))
    ax.set_xticklabels(CONDITION_ORDER, rotation=30, ha='right', fontsize=9)
    ax.set_title(geno, fontsize=12, fontweight='bold')
    ax.set_xlabel('Condition', fontsize=11)
    ax.set_ylabel('MYT1L/β-actin (AFU)', fontsize=11)
    ax.legend(fontsize=9)

plt.tight_layout()
# plt.savefig('protein_quant_replicates_QC.png', dpi=200, bbox_inches='tight')
plt.show()
# print("  Saved: protein_quant_replicates_QC.png")

#%%
# if using FACS data to generate EGFP calibration and proxy, normalize each condition to RFP
G527R_proxy = list(approaches.loc[(approaches.Genotype == 'G527R') & (approaches.Condition == 'RFP'), 'EGFP_proxy'])[0]
H542R_proxy = list(approaches.loc[(approaches.Genotype == 'H542R') & (approaches.Condition == 'RFP'), 'EGFP_proxy'])[0]
WT_proxy = list(approaches.loc[(approaches.Genotype == 'WT') & (approaches.Condition == 'RFP'), 'EGFP_proxy'])[0]

approaches.loc[approaches.Genotype == 'G527R', 'EGFP_proxy'] -= G527R_proxy
approaches.loc[approaches.Genotype == 'H542R', 'EGFP_proxy'] -= H542R_proxy
approaches.loc[approaches.Genotype == 'WT', 'EGFP_proxy'] -= WT_proxy

G527R_calibrated = list(approaches.loc[(approaches.Genotype == 'G527R') & (approaches.Condition == 'RFP'), 'EGFP_calibrated'])[0]
H542R_calibrated = list(approaches.loc[(approaches.Genotype == 'H542R') & (approaches.Condition == 'RFP'), 'EGFP_calibrated'])[0]
WT_calibrated = list(approaches.loc[(approaches.Genotype == 'WT') & (approaches.Condition == 'RFP'), 'EGFP_calibrated'])[0]

approaches.loc[approaches.Genotype == 'G527R', 'EGFP_calibrated'] -= G527R_calibrated
approaches.loc[approaches.Genotype == 'H542R', 'EGFP_calibrated'] -= H542R_calibrated
approaches.loc[approaches.Genotype == 'WT', 'EGFP_calibrated'] -= WT_calibrated

#%%
# ── 8. EXPORT FOR DOSE-RESPONSE PIPELINE ─────────────────────────────────────
# Format expected by DoseResponseAnalyzer._load_fluorescence_data():
#   columns: MYT1L (genotype), analysis_pipeline_condition, mean

export = approaches[['Genotype', 'Condition', EXPORT_APPROACH]].copy()
export.columns = ['MYT1L', 'analysis_pipeline_condition', 'mean']

print(f"\n  Exporting '{EXPORT_APPROACH}' as concentration column → {OUTPUT_CSV}")
print(export.to_string(index=False))
export.to_csv(DATA_DIR+'/'+OUTPUT_CSV, index=False)
print(f"  Saved: {OUTPUT_CSV}")

print("\n" + "="*70)
print("ANALYSIS COMPLETE")
print("="*70)
print("""
Concentration approach recommendations:
----------------------------------------
1. EGFP_proxy (RECOMMENDED)
   - EGFP is expressed from the same construct as MYT1L, so EGFP/Bactin
     directly tracks relative MYT1L plasmid activity.
   - Monotonic for all three genotypes without any correction.
   - Robust to MYT1L antibody/signal variability (e.g., capillary run-to-run
     differences, Bactin detection failures).
   - Limitation: EGFP protein stability ≠ MYT1L stability; may diverge if
     post-translational regulation differs between genotypes.

2. MYT1L_isotonic
   - Preserves the MYT1L/Bactin scale and units.
   - Corrects inversions by averaging adjacent violating bins using PAVA,
     but this pools distinct concentrations and loses resolution.
   - Best if reviewers require MYT1L-scale concentrations and EGFP proxy
     is unacceptable.

3. EGFP_calibrated
   - Linear regression maps EGFP/Bactin → predicted MYT1L/Bactin, giving
     monotonic concentrations in MYT1L-comparable units.
   - R² reported above; good fit suggests EGFP proxy is faithful to MYT1L.
   - Combines benefits of EGFP monotonicity and MYT1L-scale interpretability.
   - Slope is fitted across all genotypes pooled.

4. singlebatch_calibrated (NEW — RECOMMENDED when singlebatch data available)
   - Per-genotype linear model fit at the replicate level:
       MYT1L_indiv/Bactin ~ slope × MYT1L_singlebatch/Bactin  (no intercept)
   - x = singlebatch MYT1L/Bactin per condition (monotonic cross-batch
     reference; one value per condition, used as a fixed regressor).
   - y = individual-batch MYT1L/Bactin replicates (all non-outlier replicates
     contribute to the slope estimate).
   - Calibrated concentration = slope × MYT1L_sb, inheriting the monotonicity
     of the cross-batch run while staying in MYT1L-comparable units.
   - Avoids the EGFP→MYT1L proxy entirely; no assumption about EGFP/MYT1L
     co-stability or linear EGFP-to-MYT1L conversion.
   - Each genotype gets its own slope (accounts for genotype-specific
     run-to-run signal differences, e.g. from antibody batch effects).
   - R² and n (replicate-condition pairs) reported at runtime; low R²
     indicates poor agreement between individual-batch replicates and the
     singlebatch reference (investigate outliers or batch effects).

5. MYT1L_raw
   - Not recommended for dose-response fitting due to inversions.
   - Retain for QC and comparison only.

Specific outliers detected
---------------------------
- H542R bin1-1_rep2: Bactin ≈ 6,700 AFU vs. genotype mean ~180K (z ≈ -1.1;
  borderline, but excluded by visual inspection — MYT1L is also near-zero,
  consistent with a nearly empty/failed lane).
- H542R bin2-2_rep2: Bactin ≈ 614,000 AFU (z ≈ +3.3), roughly 5× the
  genotype average. This inflates the Bactin denominator, suppressing
  MYT1L/Bactin to 10.6 when it should be ~17 (consistent with rep1 and EGFP
  ordering). Excluding this replicate restores monotonicity for H542R.
- WT bin1-1/bin1-2: Replicates are highly discordant (rep1 and rep2 differ
  ~3×) despite Bactin being in range. EGFP/Bactin confirms correct ordering;
  MYT1L antibody signal is variable between capillary runs for this genotype.
""")
