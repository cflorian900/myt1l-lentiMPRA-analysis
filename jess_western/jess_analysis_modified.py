# -*- coding: utf-8 -*-
"""
MYT1L Analysis - Modified for Capillary_Peaks_Area_mod.csv
Created on Tue Sep  9 15:03:44 2025

@author: jdlab
"""

import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
import matplotlib.pyplot as plt

#%%
# Set working directory (modify as needed)
os.chdir('C:/Users/jdlab/Desktop/myt1l/lentiMPRA/sortSeq_all/2B11_Lib2/claude_code/jess_western')

#%% Load data
wt_data = pd.read_csv('Capillary_Peaks_Area_WT.csv')
g527r_data = pd.read_csv('Capillary_Peaks_Area_G527R.csv')
combo_data = pd.read_csv('Capillary_Peaks_Area_allGenotypes.csv')

# Biological replicates (WT and G527R each on their own plate) form the main dataset
data = pd.concat([wt_data, g527r_data], ignore_index=True)

# Genotype from sample prefix (2B11 = WT); bin = middle token (RFP, bin1-1, ...)
GENOTYPE_MAP = {'2B11': 'WT', 'G527R': 'G527R', 'H542R': 'H542R'}
for df in (data, combo_data):
    df['Genotype'] = df['Sample'].str.split('_').str[0].map(GENOTYPE_MAP)
    df['Bin'] = df['Sample'].str.split('_').str[1]

# Genotype colours used by every plot: solid = biological replicates (separate
# plates), lighter shade of the same hue = parallel allGenotypes plate
GENOTYPES = ['WT', 'G527R']
GENOTYPE_COLORS = dict(zip(GENOTYPES, sns.color_palette('colorblind', 2)))
LIGHTEN = 0.55   # fraction mixed with white for the parallel-plate shade
GENOTYPE_COLORS_LIGHT = {g: tuple(np.array(c) * (1 - LIGHTEN) + LIGHTEN)
                         for g, c in GENOTYPE_COLORS.items()}

print("Data shape:", data.shape)
print("Columns:", data.columns.tolist())
print("\nFirst few rows:")
print(data.head())

#%% Calculate normalized ratios
# Calculate EGFP/Bactin and MYT1L/Bactin ratios
data['EGFP/Bactin'] = data['EGFP'] / data['Bactin']
data['MYT1L/Bactin'] = data['MYT1L'] / data['Bactin']

# Extract condition name (remove _rep1 or _rep2 suffix)
data['Condition'] = data['Sample'].str.replace('_rep[12]$', '', regex=True)

print("\nData with ratios:")
print(data[['Sample', 'Condition', 'EGFP/Bactin', 'MYT1L/Bactin']].head())
print("\nUnique conditions:", data['Condition'].unique())

#%% Calculate means and SEM by condition
# Group by condition and calculate statistics
summary_stats = data.groupby('Condition').agg({
    'EGFP/Bactin': ['mean', 'std', 'count'],
    'MYT1L/Bactin': ['mean', 'std', 'count']
}).round(6)

# Flatten column names
summary_stats.columns = ['_'.join(col).strip() for col in summary_stats.columns]

# Calculate SEM (Standard Error of the Mean)
# SEM = std / sqrt(n)
summary_stats['GFP_SEM'] = summary_stats['EGFP/Bactin_std'] / np.sqrt(summary_stats['EGFP/Bactin_count'])
summary_stats['MYT1L_SEM'] = summary_stats['MYT1L/Bactin_std'] / np.sqrt(summary_stats['MYT1L/Bactin_count'])

# Create clean summary dataframe
meanData = pd.DataFrame({
    'Sample': summary_stats.index,
    'GFP_mean': summary_stats['EGFP/Bactin_mean'],
    'GFP_SEM': summary_stats['GFP_SEM'],
    'MYT1L_mean': summary_stats['MYT1L/Bactin_mean'],
    'MYT1L_SEM': summary_stats['MYT1L_SEM'],
    'n_replicates': summary_stats['EGFP/Bactin_count']
}).reset_index(drop=True)
meanData['Genotype'] = meanData['Sample'].str.split('_').str[0].map(GENOTYPE_MAP)
meanData['Bin'] = meanData['Sample'].str.split('_').str[1]

print("\n" + "="*70)
print("SUMMARY STATISTICS:")
print("="*70)
print(meanData.to_string(index=False))
print("="*70)

#%% Create improved plot
plt.figure(figsize=(10, 8))

# Create scatter plot with error bars
for g in GENOTYPES:
    m = meanData[meanData['Genotype'] == g]
    plt.errorbar(m['GFP_mean'], m['MYT1L_mean'],
                 xerr=m['GFP_SEM'], yerr=m['MYT1L_SEM'],
                 fmt='o', markersize=8, capsize=5, capthick=2,
                 color=GENOTYPE_COLORS[g], ecolor='black', label=f'{g} (replicate)')
plt.legend(loc='lower right')

# Add sample labels to points
for i, row in meanData.iterrows():
    plt.annotate(row['Sample'], 
                (row['GFP_mean'], row['MYT1L_mean']),
                xytext=(5, 5), textcoords='offset points',
                fontsize=9, alpha=0.8)

# Customize plot
plt.xlabel('GFP/β-actin (AFU)', fontsize=12)
plt.ylabel('MYT1L/β-actin (AFU)', fontsize=12)
plt.title('MYT1L vs GFP Expression (Mean ± SEM)', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)

# Add correlation if desired
correlation = np.corrcoef(meanData['GFP_mean'], meanData['MYT1L_mean'])[0,1]
plt.text(0.05, 0.95, f'R = {correlation:.3f}', 
         transform=plt.gca().transAxes, fontsize=11,
         bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

plt.tight_layout()
plt.savefig('MYT1L_vs_GFP_plot1.png', dpi=300, bbox_inches='tight')
plt.show()

#%% Alternative plot with seaborn styling
# Single panel: replicate means +/- SEM (separate plates) and the single-replicate
# allGenotypes plate (WT + G527R on one plate). Same hue per genotype; the
# allGenotypes points use the lighter shade (GENOTYPE_COLORS_LIGHT).
plt.style.use('default')  # Reset style
sns.set_style("whitegrid")

# Sort condition -> plot label, in plotting order
BIN_ORDER = {'RFP': 'no MYT1L',
             'bin1-1': 'MYT1L bin1', 'bin1-2': 'MYT1L bin2', 'bin1-3': 'MYT1L bin3',
             'bin2-1': 'MYT1L bin4', 'bin2-2': 'MYT1L bin5', 'bin2-3': 'MYT1L bin6'}

# allGenotypes plate: ratios for WT and G527R only (H542R ignored)
combo_plot = combo_data[combo_data['Genotype'].isin(GENOTYPES)].copy()
combo_plot['EGFP/Bactin'] = combo_plot['EGFP'] / combo_plot['Bactin']
combo_plot['MYT1L/Bactin'] = combo_plot['MYT1L'] / combo_plot['Bactin']

def order_bins(df):
    return df.assign(_o=df['Bin'].map(list(BIN_ORDER).index)).sort_values('_o')

fig, ax = plt.subplots(figsize=(10, 8))

for g in GENOTYPES:
    color = GENOTYPE_COLORS[g]

    # 1) Biological replicate mean +/- SEM
    rep = order_bins(meanData[meanData['Genotype'] == g])
    ax.errorbar(rep['GFP_mean'], rep['MYT1L_mean'],
                xerr=rep['GFP_SEM'], yerr=rep['MYT1L_SEM'],
                fmt='o-', markersize=9, linewidth=1.5, capsize=4, capthick=1.5,
                color=color, ecolor=color, markeredgecolor='black',
                label=f'{g} (replicate)')
    for _, row in rep.iterrows():
        ax.annotate(BIN_ORDER[row['Bin']], (row['GFP_mean'], row['MYT1L_mean']),
                    xytext=(6, 6), textcoords='offset points',
                    fontsize=8, color=color)

    # 2) allGenotypes plate (single replicate, lighter shade of the same hue)
    light = GENOTYPE_COLORS_LIGHT[g]
    combo = order_bins(combo_plot[combo_plot['Genotype'] == g])
    ax.plot(combo['EGFP/Bactin'], combo['MYT1L/Bactin'], 'o-',
            markersize=9, linewidth=1.5, color=light, markeredgecolor='black',
            label=f'{g} (parallel)')
    for _, row in combo.iterrows():
        ax.annotate(BIN_ORDER[row['Bin']], (row['EGFP/Bactin'], row['MYT1L/Bactin']),
                    xytext=(6, -10), textcoords='offset points',
                    fontsize=8, color=light)

ax.set_xlabel('GFP/β-actin (AFU)', fontsize=14)
ax.set_ylabel('MYT1L/β-actin (AFU)', fontsize=14)
ax.set_title('MYT1L vs GFP Expression Analysis', fontsize=16, fontweight='bold', pad=20)
# Legend: replicate means first, then allGenotypes plate
handles, labels = ax.get_legend_handles_labels()
legend_order = sorted(range(len(labels)), key=lambda i: ('(parallel)' in labels[i], i))
ax.legend([handles[i] for i in legend_order], [labels[i] for i in legend_order],
          loc='upper left', fontsize=10, frameon=True)

# Correlation across replicate-mean conditions (used in the summary below)
correlation = np.corrcoef(meanData['GFP_mean'], meanData['MYT1L_mean'])[0,1]

plt.tight_layout()
plt.savefig('MYT1L_vs_GFP_plot2.pdf', dpi=300, bbox_inches='tight')
plt.show()

#%% Bar plots: MYT1L/β-actin per sort bin, one panel per genotype
# Biological replicates only (separate plates): bar = mean ± SEM, dots = replicates
# Axes are placed in absolute inches so each plot area is exactly AX_W_IN wide
# with GAP_IN between them (tick labels/ylabel sit in the margins, outside these).
BAR_W_IN = 0.12      # width of each bar
BAR_GAP_IN = 0.05    # space between neighbouring bars
N_BARS = len(BIN_ORDER)
BAR_PITCH_IN = BAR_W_IN + BAR_GAP_IN
# Each bar sits centred in a BAR_PITCH_IN-wide slot, so half a gap
# pads each end of the axes and bar centres fall at (i + 0.5) * BAR_PITCH_IN
AX_W_IN = N_BARS * BAR_PITCH_IN
GAP_IN = 1.1       # space between the two plot areas
AX_H_IN = 1.5        # height of each plot area (adjust to fit your figure)
MARGIN_L, MARGIN_R, MARGIN_B, MARGIN_T = 1.0, 0.2, 0.2, 1.4   # room for labels (x labels on top)

fig_w = MARGIN_L + 2 * AX_W_IN + GAP_IN + MARGIN_R
fig_h = MARGIN_B + AX_H_IN + MARGIN_T
fig = plt.figure(figsize=(fig_w, fig_h))
ax0 = fig.add_axes([MARGIN_L / fig_w, MARGIN_B / fig_h, AX_W_IN / fig_w, AX_H_IN / fig_h])
ax1 = fig.add_axes([(MARGIN_L + AX_W_IN + GAP_IN) / fig_w, MARGIN_B / fig_h,
                    AX_W_IN / fig_w, AX_H_IN / fig_h], sharey=ax0)
#ax1.tick_params(labelleft=False)
axes = [ax0, ax1]

for ax, g in zip(axes, GENOTYPES):
    color = GENOTYPE_COLORS[g]
    rep = order_bins(meanData[meanData['Genotype'] == g])
    x = np.arange(len(rep))
    ax.bar(x, rep['MYT1L_mean'], width=BAR_W_IN / BAR_PITCH_IN,   # 1 x-unit = 1 pitch
           yerr=rep['MYT1L_SEM'], capsize=2,
           color=color, edgecolor='black', linewidth=0.8,
           error_kw=dict(ecolor='black', elinewidth=1.2, capthick=1.2))

    # Individual replicates
    reps = data[data['Genotype'] == g]
    for xi, b in zip(x, rep['Bin']):
        y = reps.loc[reps['Bin'] == b, 'MYT1L/Bactin']
        ax.scatter(np.full(len(y), xi), y, s=25, color='white',
                   edgecolors='black', linewidths=0.8, zorder=3)

    ax.set_xlim(-0.5, N_BARS - 0.5)   # fixed: keeps the inch geometry exact
    ax.set_xticks(x)
    ax.xaxis.tick_top()   # x tick labels above the plot (shared with panels above)
    ax.set_xticklabels([BIN_ORDER[b] for b in rep['Bin']], rotation=90, ha='center',
                       va='bottom', fontsize=7)
    ax.tick_params(axis='y', labelsize=7)
    # ax.set_title(f'{g} (mean ± SEM, n={int(rep["n_replicates"].min())})',
    #              fontsize=13, fontweight='bold')
    ax.grid(axis='x', visible=False)

axes[0].set_ylabel('MYT1L/β-actin (AFU)', fontsize=8)
axes[1].set_ylabel('MYT1L/β-actin (AFU)', fontsize=8)

# No tight_layout: it would move the axes off their fixed inch positions
plt.savefig('MYT1L_Bactin_bars_byGenotype.pdf', dpi=300, bbox_inches='tight')
plt.savefig('MYT1L_Bactin_bars_byGenotype.png', dpi=300, bbox_inches='tight')
plt.show()

#%% Eight-panel bar figure: MYT1L/β-actin (top row) and GFP/β-actin (bottom row)
# Columns: A/E = WT replicates, B/F = G527R replicates (mean ± SEM, dots = reps),
#          C/G = WT + G527R side by side from the allGenotypes plate (n=1, no error),
#          D = MYT1L/GFP replicates, WT + G527R side by side (mean ± SEM, dots = reps),
#          H = MYT1L/GFP allGenotypes plate, WT + G527R side by side (n=1).
# MYT1L/GFP = MYT1L / EGFP per sample (β-actin cancels). The 'no MYT1L' slot is left
# empty in D/H: GFP is ~0 there (WT rep2 0.14, allGenotypes WT 0.12), so the ratio
# blows up to 1e5-1e6.
# Reuses the inch geometry above (BAR_W_IN, BAR_PITCH_IN, AX_W_IN, GAP_IN, AX_H_IN).
# In C/F each sort bin keeps the same BAR_PITCH_IN slot as A/B, holding a WT/G527R
# pair of COMBO_BAR_W_IN-wide bars, so tick positions line up across all columns.
COMBO_BAR_W_IN = BAR_W_IN / 2   # each genotype bar in C/F (pair spans BAR_W_IN)
ROW_GAP_IN = 0.25               # vertical space between the two rows
METRICS = [  # (mean col, SEM col, per-replicate col, y label)
    ('MYT1L_mean', 'MYT1L_SEM', 'MYT1L/Bactin', 'MYT1L/β-actin (AFU)'),
    ('GFP_mean',   'GFP_SEM',   'EGFP/Bactin',  'GFP/β-actin (AFU)'),
]

RATIO_EXCLUDE_BINS = ['RFP']    # bins left blank in the MYT1L/GFP panels

fig_w = MARGIN_L + 4 * AX_W_IN + 3 * GAP_IN + MARGIN_R
fig_h = MARGIN_B + 2 * AX_H_IN + ROW_GAP_IN + MARGIN_T
fig = plt.figure(figsize=(fig_w, fig_h))

# MYT1L/GFP per sample, then mean ± SEM across biological replicates
data['MYT1L/GFP'] = data['MYT1L'] / data['EGFP']
combo_plot['MYT1L/GFP'] = combo_plot['MYT1L'] / combo_plot['EGFP']
ratio_stats = (data.groupby(['Genotype', 'Bin'])['MYT1L/GFP']
               .agg(['mean', 'std', 'count']).reset_index())
ratio_stats['SEM'] = ratio_stats['std'] / np.sqrt(ratio_stats['count'])

def add_ax_in(col, row, sharey=None):
    """Axes at a fixed inch position; row 0 = top."""
    x0 = MARGIN_L + col * (AX_W_IN + GAP_IN)
    y0 = MARGIN_B + (1 - row) * (AX_H_IN + ROW_GAP_IN)
    return fig.add_axes([x0 / fig_w, y0 / fig_h, AX_W_IN / fig_w, AX_H_IN / fig_h],
                        sharey=sharey)

x = np.arange(N_BARS)
bins = list(BIN_ORDER)
w = COMBO_BAR_W_IN / BAR_PITCH_IN   # paired-bar width in x units (C/D/G/H)
for row, (mean_col, sem_col, rep_col, ylabel) in enumerate(METRICS):
    ax_a = add_ax_in(0, row)
    ax_b = add_ax_in(1, row, sharey=ax_a)   # A/B share y (replicate plates)
    ax_c = add_ax_in(2, row)                # C own y (allGenotypes plate scale)
    ax_d = add_ax_in(3, row)                # D/H MYT1L/GFP, own y

    # A/B: biological replicates
    for ax, g in zip([ax_a, ax_b], GENOTYPES):
        rep = order_bins(meanData[meanData['Genotype'] == g])
        ax.bar(x, rep[mean_col], width=BAR_W_IN / BAR_PITCH_IN,
               yerr=rep[sem_col], capsize=2,
               color=GENOTYPE_COLORS[g], edgecolor='black', linewidth=0.8,
               error_kw=dict(ecolor='black', elinewidth=1.2, capthick=1.2))
        reps = data[data['Genotype'] == g]
        for xi, b in zip(x, rep['Bin']):
            y = reps.loc[reps['Bin'] == b, rep_col]
            ax.scatter(np.full(len(y), xi), y, s=25, color='white',
                       edgecolors='black', linewidths=0.8, zorder=3)

    # C: allGenotypes plate, WT and G527R abutting within each bin slot
    for k, g in enumerate(GENOTYPES):
        combo = order_bins(combo_plot[combo_plot['Genotype'] == g])
        ax_c.bar(x + (k - 0.5) * w, combo[rep_col].values, width=w,
                 color=GENOTYPE_COLORS_LIGHT[g], edgecolor='black', linewidth=0.8,
                 label=f'{g} (parallel)')
    if row == 0:
        ax_c.legend(fontsize=6, frameon=False, loc='upper left',
                    handlelength=1, borderaxespad=0.3)

    # D (top): MYT1L/GFP replicates; H (bottom): MYT1L/GFP allGenotypes plate
    for k, g in enumerate(GENOTYPES):
        xk = x + (k - 0.5) * w
        keep = np.array([b not in RATIO_EXCLUDE_BINS for b in bins])
        if row == 0:
            st = order_bins(ratio_stats[ratio_stats['Genotype'] == g])
            ax_d.bar(xk[keep], st['mean'].values[keep], width=w,
                     yerr=st['SEM'].values[keep], capsize=1,
                     color=GENOTYPE_COLORS[g], edgecolor='black', linewidth=0.8,
                     error_kw=dict(ecolor='black', elinewidth=0.8, capthick=0.8),
                     label=f'{g} (replicate)')
            reps = data[data['Genotype'] == g]
            for xi, b in zip(xk[keep], np.array(bins)[keep]):
                y = reps.loc[reps['Bin'] == b, 'MYT1L/GFP']
                ax_d.scatter(np.full(len(y), xi), y, s=10, color='white',
                             edgecolors='black', linewidths=0.6, zorder=3)
        else:
            combo = order_bins(combo_plot[combo_plot['Genotype'] == g])
            ax_d.bar(xk[keep], combo['MYT1L/GFP'].values[keep], width=w,
                     color=GENOTYPE_COLORS_LIGHT[g], edgecolor='black', linewidth=0.8,
                     label=f'{g} (parallel)')
    ax_d.set_ylim(0, ax_d.get_ylim()[1] * 1.3)   # headroom so the legend clears the bars
    ax_d.legend(fontsize=6, frameon=False, loc='upper right',
                handlelength=1, borderaxespad=0.3)

    for ax in (ax_a, ax_b, ax_c, ax_d):
        ax.set_xlim(-0.5, N_BARS - 0.5)   # fixed: keeps the inch geometry exact
        ax.set_xticks(x)
        ax.xaxis.tick_top()
        if row == 0:   # bin labels only above the top row
            ax.set_xticklabels([BIN_ORDER[b] for b in bins], rotation=90,
                               ha='center', va='bottom', fontsize=7)
                               
        else:
            ax.tick_params(axis='x', labeltop=False)
        ax.tick_params(axis='y', labelsize=7)
        ax.grid(axis='x', visible=False)
        ax.set_ylabel(ylabel, fontsize=8)
    ax_d.set_ylabel('MYT1L/GFP (AFU)', fontsize=8)

# No tight_layout: it would move the axes off their fixed inch positions
plt.savefig('MYT1L_GFP_Bactin_bars_8panel.pdf', dpi=600, bbox_inches='tight')
plt.savefig('MYT1L_GFP_Bactin_bars_8panel.png', dpi=600, bbox_inches='tight')
plt.show()

#%% Standalone panel: MYT1L/β-actin, parallel allGenotypes plate (WT + G527R)
# Same geometry as panel C above (AX_W_IN x AX_H_IN axes, COMBO_BAR_W_IN bars in
# BAR_PITCH_IN slots), but x tick labels on the bottom and the solid genotype
# colours since it stands alone.
fig_w = MARGIN_L + AX_W_IN + MARGIN_R
fig_h = MARGIN_T + AX_H_IN + MARGIN_B   # MARGIN_T (label room) now used at the bottom
fig = plt.figure(figsize=(fig_w, fig_h))
ax = fig.add_axes([MARGIN_L / fig_w, MARGIN_T / fig_h, AX_W_IN / fig_w, AX_H_IN / fig_h])

x = np.arange(N_BARS)
w = COMBO_BAR_W_IN / BAR_PITCH_IN
for k, g in enumerate(GENOTYPES):
    combo = order_bins(combo_plot[combo_plot['Genotype'] == g])
    ax.bar(x + (k - 0.5) * w, combo['MYT1L/Bactin'].values, width=w,
           color=GENOTYPE_COLORS[g], edgecolor='black', linewidth=0.8, label=g)
ax.legend(fontsize=6, frameon=False, loc='upper left',
          handlelength=1, borderaxespad=0.3)

ax.set_xlim(-0.5, N_BARS - 0.5)   # fixed: keeps the inch geometry exact
ax.set_xticks(x)
ax.set_xticklabels([BIN_ORDER[b] for b in BIN_ORDER], rotation=90,
                   ha='center', va='top', fontsize=7)
ax.tick_params(axis='y', labelsize=7)
ax.grid(axis='x', visible=False)
ax.set_ylabel('MYT1L/β-actin (AFU)', fontsize=8)

# No tight_layout: it would move the axes off their fixed inch positions
plt.savefig('MYT1L_Bactin_bars_parallel.pdf', dpi=600, bbox_inches='tight')
plt.savefig('MYT1L_Bactin_bars_parallel.png', dpi=600, bbox_inches='tight')
plt.show()

#%% Four-panel figure (2 x 2), x tick labels on the bottom, solid genotype colours
#   Top:    A = WT replicate MYT1L/β-actin, B = G527R replicate MYT1L/β-actin
#   Bottom: C = replicate MYT1L/GFP (WT + G527R, mean ± SEM, dots = reps),
#           D = parallel-plate MYT1L/GFP (WT + G527R, n=1)
# Same inch geometry as the 8-panel figure (AX_W_IN x AX_H_IN axes, GAP_IN apart,
# ROW_GAP_IN between rows). Bin labels only under the bottom row.
fig_w = MARGIN_L + 2 * AX_W_IN + GAP_IN + MARGIN_R
fig_h = MARGIN_T + 2 * AX_H_IN + ROW_GAP_IN + MARGIN_B   # MARGIN_T (label room) at the bottom
fig = plt.figure(figsize=(fig_w, fig_h))

def add_ax_grid(col, row, sharey=None):
    """Axes at a fixed inch position; row 0 = top."""
    x0 = MARGIN_L + col * (AX_W_IN + GAP_IN)
    y0 = MARGIN_T + (1 - row) * (AX_H_IN + ROW_GAP_IN)
    return fig.add_axes([x0 / fig_w, y0 / fig_h, AX_W_IN / fig_w, AX_H_IN / fig_h],
                        sharey=sharey)

ax_a = add_ax_grid(0, 0)
ax_b = add_ax_grid(1, 0, sharey=ax_a)   # A/B share y (replicate plates)
ax_c = add_ax_grid(0, 1)                # replicate MYT1L/GFP, own y
ax_d = add_ax_grid(1, 1)                # parallel MYT1L/GFP, own y

x = np.arange(N_BARS)
bins = list(BIN_ORDER)
w = COMBO_BAR_W_IN / BAR_PITCH_IN
keep = np.array([b not in RATIO_EXCLUDE_BINS for b in bins])   # 'no MYT1L' left blank

# A/B: biological replicates, mean ± SEM with replicate dots
for ax, g in zip([ax_a, ax_b], GENOTYPES):
    rep = order_bins(meanData[meanData['Genotype'] == g])
    ax.bar(x, rep['MYT1L_mean'], width=BAR_W_IN / BAR_PITCH_IN,
           yerr=rep['MYT1L_SEM'], capsize=2,
           color=GENOTYPE_COLORS[g], edgecolor='black', linewidth=0.8,
           error_kw=dict(ecolor='black', elinewidth=1.2, capthick=1.2))
    reps = data[data['Genotype'] == g]
    for xi, b in zip(x, rep['Bin']):
        y = reps.loc[reps['Bin'] == b, 'MYT1L/Bactin']
        ax.scatter(np.full(len(y), xi), y, s=25, color='white',
                   edgecolors='black', linewidths=0.8, zorder=3)

# C: replicate MYT1L/GFP; D: parallel MYT1L/GFP (WT and G527R abutting per bin slot)
for k, g in enumerate(GENOTYPES):
    xk = x + (k - 0.5) * w
    st = order_bins(ratio_stats[ratio_stats['Genotype'] == g])
    ax_c.bar(xk[keep], st['mean'].values[keep], width=w,
             yerr=st['SEM'].values[keep], capsize=1,
             color=GENOTYPE_COLORS[g], edgecolor='black', linewidth=0.8,
             error_kw=dict(ecolor='black', elinewidth=0.8, capthick=0.8), label=g)
    reps = data[data['Genotype'] == g]
    for xi, b in zip(xk[keep], np.array(bins)[keep]):
        y = reps.loc[reps['Bin'] == b, 'MYT1L/GFP']
        ax_c.scatter(np.full(len(y), xi), y, s=10, color='white',
                     edgecolors='black', linewidths=0.6, zorder=3)

    combo = order_bins(combo_plot[combo_plot['Genotype'] == g])
    ax_d.bar(xk[keep], combo['MYT1L/GFP'].values[keep], width=w,
             color=GENOTYPE_COLORS[g], edgecolor='black', linewidth=0.8, label=g)
for ax in (ax_c, ax_d):
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)   # headroom so the legend clears the bars
    ax.legend(fontsize=6, frameon=False, loc='upper right',
              handlelength=1, borderaxespad=0.3)

for ax, ylabel in zip((ax_a, ax_b, ax_c, ax_d),
                      ['MYT1L/β-actin (AFU)'] * 2 + ['MYT1L/GFP (AFU)'] * 2):
    ax.set_xlim(-0.5, N_BARS - 0.5)   # fixed: keeps the inch geometry exact
    ax.set_xticks(x)
    if ax in (ax_c, ax_d):   # bin labels only under the bottom row
        ax.set_xticklabels([BIN_ORDER[b] for b in bins], rotation=90,
                           ha='center', va='top', fontsize=7)
    else:
        ax.tick_params(axis='x', labelbottom=False)
    ax.tick_params(axis='y', labelsize=7)
    ax.grid(axis='x', visible=False)
    ax.set_ylabel(ylabel, fontsize=8)

# No tight_layout: it would move the axes off their fixed inch positions
plt.savefig('MYT1L_bars_4panel.pdf', dpi=600, bbox_inches='tight')
plt.savefig('MYT1L_bars_4panel.png', dpi=600, bbox_inches='tight')
plt.show()

#%% Print final summary
print("\n" + "="*70)
print("ANALYSIS SUMMARY")
print("="*70)
print(f"Number of conditions: {len(meanData)}")
print(f"Total samples: {len(data)}")
print(f"Correlation coefficient: {correlation:.4f}")
print(f"\nGFP/β-actin range: {meanData['GFP_mean'].min():.6f} - {meanData['GFP_mean'].max():.6f}")
print(f"MYT1L/β-actin range: {meanData['MYT1L_mean'].min():.6f} - {meanData['MYT1L_mean'].max():.6f}")
print("="*70)

#%% Additional plot: Individual replicates with condition means overlaid
fig, ax = plt.subplots(figsize=(12, 8))

# Plot individual replicates as smaller points
for g in GENOTYPES:
    d = data[data['Genotype'] == g]
    ax.scatter(d['EGFP/Bactin'], d['MYT1L/Bactin'],
               s=50, color=GENOTYPE_COLORS[g], edgecolors='black', alpha=0.4,
               linewidths=0.5, label=f'{g} (replicate) – individual')

# Plot means as larger points with error bars
for g in GENOTYPES:
    m = meanData[meanData['Genotype'] == g]
    ax.errorbar(m['GFP_mean'], m['MYT1L_mean'],
                xerr=m['GFP_SEM'], yerr=m['MYT1L_SEM'],
                fmt='o', markersize=10, capsize=6, capthick=2,
                color=GENOTYPE_COLORS[g], ecolor='black',
                label=f'{g} (replicate) – mean ± SEM')

# Labels for means
for i, row in meanData.iterrows():
    ax.annotate(row['Sample'], 
               (row['GFP_mean'], row['MYT1L_mean']),
               xytext=(10, 10), textcoords='offset points',
               fontsize=9, fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))

ax.set_xlabel('GFP/β-actin (AFU)', fontsize=14)
ax.set_ylabel('MYT1L/β-actin (AFU)', fontsize=14)
ax.set_title('MYT1L vs GFP: Individual Replicates and Condition Means', 
            fontsize=16, fontweight='bold', pad=20)
ax.legend(loc='best', fontsize=11)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('MYT1L_vs_GFP_replicates.png', dpi=300, bbox_inches='tight')
plt.show()

print("\nPlots saved:")
print("  - MYT1L_vs_GFP_plot1.png")
print("  - MYT1L_vs_GFP_plot2.png")
print("  - MYT1L_vs_GFP_replicates.png")
