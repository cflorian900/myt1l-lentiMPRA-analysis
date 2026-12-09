# -*- coding: utf-8 -*-
"""
Modified analysis.py — Library 2 MPRA barcode coverage heatmaps.

Key changes vs. original
─────────────────────────
1. motifCount for unperturbed (no-semicolon) elements is now looked up from
   ref_seqs.intactMotifs instead of being hard-coded to 4. This is required
   because Library 2 parents can have 1–6 intact motifs.

2. parentMotifCount (= N, the total intact-motif count of each parent) is
   computed and added to data_df. All downstream functions use it to sort
   parents on the heatmap y-axis: N=1 parents at top → N=6 at bottom,
   producing contiguous blocks of white space rather than interspersed gaps.

3. Column combinatorics in all heatmap functions are now dynamic (math.comb)
   for any N up to max_N. Column names follow the format 'N{N}_{k}_{pos}',
   e.g. 'N4_2_3' = parent has 4 total motifs, 2 intact, 3rd such combination.
   Total columns = sum_{N=1}^{max_N} 2^N.

4. create_motif_grid_heatmap produces a single unified heatmap with parents
   sorted by N, giving a staircase-shaped block of white space (parents with
   fewer motifs have NaN in the higher-N columns).

5. create_per_N_heatmaps (new) produces a cleaner multi-panel layout with one
   subplot per parent N value. Recommended for large max_N values.

6. Log-scale colormap option (log_scale=True) added to both heatmap functions.

7. create_focused_motif_grid gains the missing count_threshold parameter.

@author: jdlab (modified)
"""

# ─── IMPORTS ─────────────────────────────────────────────────────────────────
import os
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from math import comb
from scipy.stats import pearsonr
from Bio.Seq import Seq
from Bio import SeqUtils
import concurrent.futures
from itertools import repeat, chain, groupby
import time
from typing import Tuple, List, Optional

# ─── HELPER FUNCTIONS (defined early; used throughout) ───────────────────────

def _count_from_intact_str(s: str) -> int:
    """
    Parse an intactMotifs string from ref_seqs into an integer motif count.

    Examples
    --------
    '(86_101_166_508)' → 4
    '(279_517)'        → 2
    '()'               → 0
    ''  / 'nan' / '0'  → 0
    """
    s = str(s).strip()
    if s in ('', '()', 'nan', '0'):
        return 0
    inner = s.strip('()')
    return len(inner.split('_')) if inner else 0


def _col_names_for_N(N: int) -> List[str]:
    """
    Return all grid column names for a parent element with N total intact motifs,
    ordered k = 0, 1, …, N; positions 1..C(N,k) within each k-group.

    Format: 'N{N}_{k}_{pos}'  e.g. 'N4_2_3'
    Total columns returned = 2^N  (== sum_{k=0}^{N} C(N,k))
    """
    cols = []
    for k in range(N + 1):
        for pos in range(1, comb(N, k) + 1):
            cols.append(f"N{N}_{k}_{pos}")
    return cols


# ─── UTILITY ─────────────────────────────────────────────────────────────────

def cpm(df):
    total = sum(df['count'])
    cpm_val = (10**6) * df['count'] / total
    df['cpm'] = cpm_val
    return df


# ─── DATA LOADING ────────────────────────────────────────────────────────────

#%%
# os.chdir('C:/Users/cflor/Desktop/pacbio/Lib2/gt5dup_atLeast1noDup_count')
# os.chdir('C:/Users/jdlab/Desktop/PacBio_Lib2/5and6_BC/gt5_count')
# os.chdir('C:/Users/jdlab/Desktop/PacBio_Lib2')
os.chdir('C:/Users/jdlab/Desktop/PacBio_Lib2/recount2')
# os.chdir('C:/Users/jdlab/Desktop/pacbio/rerun/subset')
# os.chdir('C:/Users/jdlab/Desktop/pacbio/minimap_alignments/full_fq')
# os.chdir('D:/myt1l/minimap2/BC')
# os.chdir('C:/Users/cflor/Desktop/pacbio/rnd2/split1_counts/BC')
# read in counts files for all runs merged for PacBio run (Jan 2025)
# count_data_fwd = pd.read_csv('hifi_forward.txt', sep='\t')
# count_data_rev = pd.read_csv('hifi_reverse.txt', sep='\t')
# count_data_fwd = pd.read_csv('filtered_forward.txt', sep='\t')
# count_data_rev = pd.read_csv('filtered_reverse.txt', sep='\t')
# data = pd.read_csv('summary_filtered_noLengthFilter.txt', sep='\t')
# data = pd.read_csv('sharedPlusUnique_all.txt', sep='\t')
data = pd.read_csv('BC_ID_final.txt', sep='\t')
# counts = pd.read_csv('counts_final.txt', sep='\t')

#%%
# run only if looking at duplicates_rescued
dataSub = data.loc[(data['ratio_to_second'] > 10) & (data['ratio_to_second'] == data['count'])]

#%%
# uniqueID = pd.unique(dataSub.ID)
uniqueID = pd.unique(data.ID)
BCid = []
BCseq = []
for i in uniqueID:
    # tmp = dataSub.loc[dataSub.ID == i]
    tmp = data.loc[data.ID == i]
    for i1 in range(len(tmp.ID)):
        if len(str(i1)) == 1:
            BCid.append(tmp.ID.iloc[i1] + '_000' + str(i1))
            BCseq.append(tmp.BC.iloc[i1])
        elif len(str(i1)) == 2:
            BCid.append(tmp.ID.iloc[i1] + '_00' + str(i1))
            BCseq.append(tmp.BC.iloc[i1])
        elif len(str(i1)) == 3:
            BCid.append(tmp.ID.iloc[i1] + '_0' + str(i1))
            BCseq.append(tmp.BC.iloc[i1])
        elif len(str(i1)) == 4:
            BCid.append(tmp.ID.iloc[i1] + '_' + str(i1))
            BCseq.append(tmp.BC.iloc[i1])

#%%
seqs = [
    'CGTCCTAACTCGTCCT' + str(Seq(x).reverse_complement()) +
    'GAGGTCAACTATCAGACAACAAACGTGCCCTTCACTGTAGCTTTCTCATGCGTCTAATCTGTTTCCACGCACTTACAT'
    'GCCTGATACTTAGCACAAACCAGCTATCTAAAATGGCTGGGA'
    for x in BCseq
]
refseqs = pd.DataFrame({'ID': BCid, 'seq': seqs})
refseqs.to_csv('Lib2_BC_refseqs_final.txt', sep='\t', index=False)

#%%
data_dict = {}
for BC, ID in zip(data.BC, data.ID):
    if ID not in data_dict:
        data_dict[ID] = [BC]
    else:
        data_dict[ID].append(BC)

BCcount = {k: len(v) for k, v in data_dict.items()}

#%%
data_df = pd.DataFrame.from_dict(BCcount, orient='index').sort_index().reset_index()
data_df = data_df.rename(columns={'index': 'ID', 0: 'count'})
#%%
print("len(uniqueID):", len(uniqueID))
print("len(data_df) after BCcount:", len(data_df))
print(f"Mean BC: {np.mean(data_df['count'])}")
print(f"Median BC: {np.median(data_df['count'])}")
#%%
# dataSub = data_df.loc[data_df['count'] < 15000]
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111)
ax1 = sns.histplot(
    data=data_df, bins=100, color='darkred', edgecolor='k',
    label='295,041 unique BCs representing 2276 CREs\nmean = 130\nmedian = 42\n'
          '390 elements with <8 BCs\n160 elements not represented'
)
ax.legend(fontsize=15)

#%%
dataSub = data_df.loc[data_df['count'] < 100]
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111)
ax1 = sns.histplot(data=dataSub['count'], bins=100, color='darkred', edgecolor='k', label='Counts')
ax.legend(fontsize=15)

#%%
data_df['count'].sum()
(data_df['count'] == 0).sum()
(data_df['count'] == 1).sum()
(data_df['count'] == 2).sum()
(data_df['count'] == 3).sum()
(data_df['count'] == 4).sum()
(data_df['count'] == 5).sum()
(data_df['count'] == 6).sum()
(data_df['count'] < 8).sum()
(data_df['count'] < 10).sum()
np.mean(data_df['count'])
np.median(data_df['count'])

#%%
# how many elements are represented in the BC data?
uniqueElements = data.ID.unique()
uniqueElements.shape[0]

#%%
# read in ref_seqs to see which elements are missing / have low BC counts
ref_seqs = pd.read_csv('Lib2_refseqs_v2.txt', sep='\t')

count = 0
for i in uniqueID:  # from makeRefSeq.py
    if i not in ref_seqs.ID:
        count += 1
count

#%%
countDF = pd.read_csv('counts_noLengthFilter.txt', sep='\t')

#%%
(countDF['count'] < 5).sum()

#%%
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111)
ax1 = sns.histplot(data=countDF['count'], bins=100, color='darkred', edgecolor='k', label='Counts')
ax.legend(fontsize=15)

#%%
# add missing elements to df after modifying ref_seqs ID
ref_seqs['IDmod'] = [x[1:] for x in ref_seqs.ID]
missing = ref_seqs[~ref_seqs['IDmod'].isin(data_df.ID)]
missing_df = pd.DataFrame({'ID': missing.IDmod, 'count': [0] * missing.shape[0]})
data_df = pd.concat([data_df, missing_df])

# ─── Build ref_seqs motif-count lookup ───────────────────────────────────────
# Keyed by IDmod (the ID without the leading '>').
# Must come after ref_seqs['IDmod'] is created above.
ref_motif_count = {
    row['IDmod']: _count_from_intact_str(row['intactMotifs'])
    for _, row in ref_seqs.iterrows()
}

#%%
unperturbed = pd.read_csv('unperturbed.txt', header=None)

# group elements by "parent" element
data_df['parent'] = [''] * len(data_df)
for elem in data_df.ID:
    elemBase = elem.split(';')[0]
    for parentID in unperturbed[0]:
        if elemBase in parentID:
            data_df.loc[data_df['ID'] == elem, 'parent'] = parentID

#%%
# ─── motifCount: corrected for Library 2 variable-N parents ──────────────────
#
# Original code hard-coded 4 for unperturbed (no-semicolon) elements.
# Library 2 parents can have 1–6 intact motifs, so we look up the actual
# count from ref_seqs.intactMotifs via ref_motif_count.
#
# Parsing rules for element IDs:
#   no ';'        → unperturbed element (N intact), look up from ref_seqs
#   ';0'          → all motifs perturbed (0 intact)
#   ';pos'        → 1 intact motif at position pos
#   ';(p1_p2)'    → 2 intact motifs
#   ';(p1_p2_p3)' → 3 intact motifs, etc.
motifCount = []
for i in data_df.ID:
    if 'shuffled' in i.split(';')[0]:
        motifCount.append('shuffled')
    elif len(i.split(';')) == 1:
        # Unperturbed element: look up actual N from ref_seqs
        motifCount.append(ref_motif_count.get(i, np.nan))
    elif i.split(';')[1] == '0':
        motifCount.append(0)
    else:
        # Strip optional parentheses, then count underscore-delimited positions
        suffix = i.split(';')[1].strip('()')
        motifCount.append(len(suffix.split('_')))

data_df['motifCount'] = motifCount

# ─── parentMotifCount: N for each parent (max k across all of its variants) ──
# This equals the total intact-motif count of the unperturbed parent sequence.
numeric_mask = data_df['motifCount'] != 'shuffled'
parent_N_series = (
    data_df[numeric_mask]
    .assign(mc=lambda d: pd.to_numeric(d['motifCount']))
    .groupby('parent')['mc'].max()
)
data_df['parentMotifCount'] = data_df['parent'].map(parent_N_series)

# Sort by parent N first so downstream groupby preserves the desired order
data_df = data_df.sort_values(by=['parentMotifCount', 'parent', 'motifCount'])

#%%
# ─────────────────────────────────────────────────────────────────────────────
# HEATMAP FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def process_dataframe_for_motif_grid(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """
    Filter and annotate df for use in any motif-grid heatmap.

    Changes from original
    ─────────────────────
    • parentMotifCount is recomputed defensively if not present in df.
    • Column names are dynamic: 'N{N}_{k}_{pos}' for all N values present,
      rather than the original hard-coded 16-column C(4,k) structure.

    Parameters
    ----------
    df : DataFrame
        Must have columns: 'ID', 'count', 'parent', 'motifCount'.
        'parentMotifCount' is used if present; otherwise recomputed.

    Returns
    -------
    processed_df : DataFrame
        Filtered copy with numeric 'motifCount' and 'parentMotifCount'.
    column_names : list of str
        All grid column names ordered by N-group then k-group then position.
    """
    processed_df = df.copy()

    # Drop shuffled elements
    processed_df = processed_df[processed_df['motifCount'] != 'shuffled']

    # Convert motifCount and parentMotifCount to numeric
    processed_df['motifCount'] = pd.to_numeric(processed_df['motifCount'], errors='coerce')

    # Recompute parentMotifCount if missing or all-NaN
    if ('parentMotifCount' not in processed_df.columns or
            processed_df['parentMotifCount'].isna().all()):
        pn = processed_df.groupby('parent')['motifCount'].max()
        processed_df['parentMotifCount'] = processed_df['parent'].map(pn)
    processed_df['parentMotifCount'] = pd.to_numeric(
        processed_df['parentMotifCount'], errors='coerce'
    )

    # Keep only parents that have more than just their own unperturbed entry
    parent_groups = processed_df.groupby('parent')['ID'].apply(list).to_dict()
    valid_parents = [
        p for p, ids in parent_groups.items()
        if len(ids) > 1 or (len(ids) == 1 and ids[0] != p)
    ]
    processed_df = processed_df[processed_df['parent'].isin(valid_parents)]

    if processed_df.empty:
        return processed_df, []

    # Determine the range of parent N values present in the data
    min_N = int(processed_df['parentMotifCount'].min())
    max_N = int(processed_df['parentMotifCount'].max())

    # Build column names: grouped by N (outer), then k (0..N), then position
    column_names = []
    for N in range(min_N, max_N + 1):
        column_names.extend(_col_names_for_N(N))

    n_total = sum(2**N for N in range(min_N, max_N + 1))
    print(f"Column structure: N={min_N}..{max_N}, total columns = {n_total}")
    for N in range(min_N, max_N + 1):
        parts = ' + '.join(f'C({N},{k})={comb(N,k)}' for k in range(N+1))
        print(f"  N={N}: {parts} = {2**N} columns")

    return processed_df, column_names


def create_motif_grid_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the parent × variant count grid, with parents sorted by
    parentMotifCount (N=1 at top → max N at bottom).

    Rows    : unique parent elements, sorted by parentMotifCount then name.
    Columns : 'N{N}_{k}_{pos}' for all N values present.

    A cell is NaN when the column belongs to a different N-group than the row's
    parent, or when the variant was not observed in the data.
    """
    processed_df, column_names = process_dataframe_for_motif_grid(df)

    if processed_df.empty or not column_names:
        print("No valid data to build grid.")
        return pd.DataFrame()

    # Sorted parent list: primary key = parentMotifCount, secondary = name
    parent_order = (
        processed_df[['parent', 'parentMotifCount']]
        .drop_duplicates()
        .sort_values(['parentMotifCount', 'parent'])
        ['parent'].tolist()
    )

    # Build parent → N lookup for filling the correct columns
    parent_to_N = (
        processed_df[['parent', 'parentMotifCount']]
        .drop_duplicates()
        .set_index('parent')['parentMotifCount']
        .astype(int)
        .to_dict()
    )

    grid_data = pd.DataFrame(np.nan, index=parent_order, columns=column_names, dtype=float)

    print(f"Processing {len(parent_order)} parents...")

    for parent in parent_order:
        N = parent_to_N[parent]
        parent_data = processed_df[processed_df['parent'] == parent]

        for k in range(N + 1):
            k_data = parent_data[parent_data['motifCount'] == k].sort_values('ID')
            for pos, (_, row) in enumerate(k_data.iterrows(), 1):
                col = f"N{N}_{k}_{pos}"
                if col in grid_data.columns:
                    grid_data.loc[parent, col] = row['count']

    return grid_data


def create_motif_grid_heatmap(
    df: pd.DataFrame,
    figsize: Tuple[int, int] = (20, 12),
    save_path: Optional[str] = None,
    show_plot: bool = True,
    count_threshold: Optional[float] = None,
    log_scale: bool = False,
) -> plt.Figure:
    """
    Unified heatmap of BC counts for all parent N values in a single figure.

    Parents are sorted N=1 → max_N on the y-axis. Columns are grouped by N on
    the x-axis. The resulting white-space pattern forms a staircase: parents
    with fewer motifs have NaN in the higher-N column groups.

    Parameters
    ----------
    df              : Input dataframe (must have 'ID','count','parent','motifCount').
    figsize         : (width, height) in inches.  Widen for many columns.
    save_path       : Optional output file path.
    show_plot       : Whether to call plt.show().
    count_threshold : Cap values above this before plotting (preserves NaN / zero).
    log_scale       : Apply log1p transform to counts before plotting.
                      Colorbar ticks are back-transformed to original scale.
    """
    # ── build grid ──────────────────────────────────────────────────────────
    grid_data = create_motif_grid_data(df)
    if grid_data.empty:
        print("No valid data to display.")
        return None

    # ── derive N-group metadata from the column names ────────────────────────
    processed_df, _ = process_dataframe_for_motif_grid(df)
    min_N = int(processed_df['parentMotifCount'].min())
    max_N = int(processed_df['parentMotifCount'].max())

    # Columns per N-group and their cumulative x-axis boundaries
    cols_per_N = {N: 2**N for N in range(min_N, max_N + 1)}
    col_boundaries = []   # x positions for vertical dividers (after each N-group)
    col_centers    = []   # x centre of each N-group (for labels)
    offset = 0
    for N in range(min_N, max_N + 1):
        col_centers.append(offset + cols_per_N[N] / 2)
        offset += cols_per_N[N]
        col_boundaries.append(offset)
    col_boundaries = col_boundaries[:-1]  # no divider after the last group

    # Row boundaries (y) between parent N-groups
    parent_to_N = (
        processed_df[['parent', 'parentMotifCount']]
        .drop_duplicates()
        .set_index('parent')['parentMotifCount']
        .astype(int)
        .to_dict()
    )
    rows_per_N    = {N: sum(1 for p in grid_data.index if parent_to_N.get(p) == N)
                     for N in range(min_N, max_N + 1)}
    row_boundaries = []
    r_offset = 0
    for N in range(min_N, max_N):
        r_offset += rows_per_N[N]
        row_boundaries.append(r_offset)

    # ── apply threshold ──────────────────────────────────────────────────────
    above_threshold = 0
    if count_threshold is not None:
        above_threshold = int((grid_data > count_threshold).sum().sum())
        if above_threshold:
            print(f"Capping {above_threshold} values at threshold={count_threshold}")
            grid_data = grid_data.clip(upper=count_threshold)

    # ── optional log1p transform ─────────────────────────────────────────────
    if log_scale:
        plot_data = grid_data.copy()
        plot_data = plot_data.where(plot_data.isna(), np.log1p(plot_data))
    else:
        plot_data = grid_data.copy()

    print(f"Heatmap dimensions: {len(grid_data.index)} rows × {len(grid_data.columns)} columns")
    total_cells  = grid_data.size
    filled_cells = int(grid_data.notna().sum().sum())
    print(f"Data coverage: {filled_cells}/{total_cells} cells "
          f"({100*filled_cells/total_cells:.1f}%)")

    # ── create figure ────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=figsize)

    has_zeros = bool((grid_data == 0).any().any())

    if has_zeros:
        # Black for zero; viridis for positive values
        viridis = plt.cm.get_cmap('viridis')
        colors  = ['black'] + [viridis(i) for i in np.linspace(0, 1, 256)]
        custom_cmap = ListedColormap(colors)

        shifted = plot_data.copy()
        shifted = shifted.where(shifted.isna(), shifted + 1)   # shift positives up
        shifted = shifted.where(grid_data != 0, 0)              # keep zeros at 0

        heatmap = sns.heatmap(
            shifted,
            annot=False,
            cmap=custom_cmap,
            cbar_kws={'label': 'log1p(count)' if log_scale else 'Count'},
            ax=ax,
            mask=grid_data.isna(),
            linewidths=0.05,
            vmin=0,
            vmax=float(shifted.max().max()),
        )

        # Fix colorbar labels back to original (or log1p) scale
        cbar = heatmap.collections[0].colorbar
        tick_locs = cbar.get_ticks()
        tick_labels = []
        for loc in tick_locs:
            if loc == 0:
                tick_labels.append('0')
            else:
                val = max(0, loc - 1)  # undo the +1 shift
                if log_scale:
                    tick_labels.append(f'{val:.2f}')
                else:
                    tick_labels.append(str(int(val)))
        if count_threshold is not None and above_threshold:
            # Mark the top tick with ≥ to show it is capped
            try:
                if float(tick_labels[-1]) >= (
                    np.log1p(count_threshold) if log_scale else count_threshold
                ):
                    tick_labels[-1] = f'≥{int(count_threshold)}'
            except (ValueError, IndexError):
                pass
        cbar.set_ticklabels(tick_labels)

    else:
        heatmap = sns.heatmap(
            plot_data,
            annot=False,
            cmap='viridis',
            cbar_kws={'label': 'log1p(count)' if log_scale else 'Count'},
            ax=ax,
            mask=grid_data.isna(),
            linewidths=0.05,
        )

        if count_threshold is not None and above_threshold:
            cbar = heatmap.collections[0].colorbar
            ticks = cbar.get_ticks()
            labels = [f'{int(v):.0f}' for v in ticks]
            for i, v in enumerate(ticks):
                if v >= (np.log1p(count_threshold) if log_scale else count_threshold):
                    labels[i] = f'≥{int(count_threshold)}'
                    break
            cbar.set_ticklabels(labels)

    # ── dividers ─────────────────────────────────────────────────────────────
    for x in col_boundaries:
        ax.axvline(x=x, color='white', linewidth=2.5, zorder=3)
    for y in row_boundaries:
        ax.axhline(y=y, color='white', linewidth=2.5, zorder=3)

    # ── axis formatting ───────────────────────────────────────────────────────
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position('top')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=90, ha='center', fontsize=5)
    
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=5)
    ax.set_xlabel('Motif variants  [column format: N{total}_{intact}_{pos}]', fontsize=10)
    ax.set_ylabel('Parent element  (sorted by N = total intact motifs)', fontsize=10)

    # ── N-group labels below heatmap ─────────────────────────────────────────
    n_rows = len(grid_data.index)
    for N, center in zip(range(min_N, max_N + 1), col_centers):
        n_cols = cols_per_N[N]
        ax.text(
            center, n_rows + 0.6,
            f"N={N}\n({n_cols} variants\n2^{N}={n_cols})",
            ha='center', va='top', fontsize=8, fontweight='bold',
            transform=ax.transData,
        )

    # ── N-group labels on y-axis (left margin) ────────────────────────────────
    r_offset = 0
    for N in range(min_N, max_N + 1):
        n_r = rows_per_N[N]
        if n_r:
            ax.text(
                -0.5, r_offset + n_r / 2,
                f"N={N}",
                ha='right', va='center', fontsize=8, fontweight='bold',
                color='dimgrey', transform=ax.transData,
            )
        r_offset += n_r

    # ── title ────────────────────────────────────────────────────────────────
    thresh_note = f'  (values capped at {count_threshold})' if count_threshold else ''
    log_note    = '  [log₁p scale]' if log_scale else ''
    ax.set_title(
        f'Combinatorial Motif Grid Heatmap — Library 2{thresh_note}{log_note}\n'
        f'Parents sorted by N (total intact motifs); '
        f'columns grouped by N-group ({min_N}–{max_N})',
        fontsize=13, fontweight='bold', pad=70,
    )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Heatmap saved to: {save_path}")
    if show_plot:
        plt.show()

    return fig


def _build_N_grid(
    processed_df: pd.DataFrame,
    N: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[int], List[float], List[str]]:
    """
    Internal helper: build the count grid and k-group geometry for a single N.

    Parameters
    ----------
    processed_df : Already-filtered DataFrame from process_dataframe_for_motif_grid.
    N            : Parent motif count (total intact motifs).

    Returns
    -------
    grid         : DataFrame  (parents × variant columns, values = BC counts).
    plot_grid    : grid — threshold / log transform applied later by the caller.
    k_boundaries : x positions for vertical k-group dividers.
    k_centers    : x centre of each k-group (for bottom labels).
    k_labels     : Display label for each k-group.
    """
    sub = processed_df[processed_df['parentMotifCount'] == N].copy()
    parent_order = sorted(sub['parent'].unique())

    # Column names: one column per combinatorial slot, ordered k=0..N
    cols = [
        f"{k}i_{pos}"
        for k in range(N + 1)
        for pos in range(1, comb(N, k) + 1)
    ]

    # k-group geometry
    k_boundaries: List[int]   = []
    k_centers:    List[float] = []
    k_labels:     List[str]   = []
    x_off = 0
    for k in range(N + 1):
        nc = comb(N, k)
        k_centers.append(x_off + nc / 2)
        k_labels.append(f"k={k}\nC({N},{k})={nc}")
        x_off += nc
        if k < N:
            k_boundaries.append(x_off)

    # Fill grid
    grid = pd.DataFrame(np.nan, index=parent_order, columns=cols, dtype=float)
    for parent in parent_order:
        pdata = sub[sub['parent'] == parent]
        for k in range(N + 1):
            kdata = pdata[pdata['motifCount'] == k].sort_values('ID')
            for pos, (_, row) in enumerate(kdata.iterrows(), 1):
                col = f"{k}i_{pos}"
                if col in grid.columns:
                    grid.loc[parent, col] = row['count']

    return grid, parent_order, k_boundaries, k_centers, k_labels


def _build_N_grid_transposed(
    processed_df: pd.DataFrame,
    N: int,
) -> Tuple[pd.DataFrame, List[str], List[int], List[float]]:
    """
    Internal helper: build a TRANSPOSED count grid for a single N.

    Unlike ``_build_N_grid`` (parents × variant columns), this returns
    variant-rows × parent-columns, intended for ``create_combined_heatmap``'s
    transposed layout where each parent occupies one column and each
    combinatorial variant (k = 0..N intact motifs) occupies one row.

    Parameters
    ----------
    processed_df : Already-filtered DataFrame from process_dataframe_for_motif_grid.
    N            : Parent motif count (total intact motifs).

    Returns
    -------
    grid         : DataFrame (index = '{k}i_{pos}' variant rows, columns = parent IDs).
    parent_order : Sorted list of parent IDs (column order).
    k_boundaries : y positions for horizontal k-group dividers.
    k_centers    : y centre of each k-group (for y-tick placement).
    """
    sub = processed_df[processed_df['parentMotifCount'] == N].copy()
    parent_order = sorted(sub['parent'].unique())

    rows = [
        f"{k}i_{pos}"
        for k in range(N + 1)
        for pos in range(1, comb(N, k) + 1)
    ]

    k_boundaries: List[int]   = []
    k_centers:    List[float] = []
    y_off = 0
    for k in range(N + 1):
        nc = comb(N, k)
        k_centers.append(y_off + nc / 2)
        y_off += nc
        if k < N:
            k_boundaries.append(y_off)

    grid = pd.DataFrame(np.nan, index=rows, columns=parent_order, dtype=float)
    for parent in parent_order:
        pdata = sub[sub['parent'] == parent]
        for k in range(N + 1):
            kdata = pdata[pdata['motifCount'] == k].sort_values('ID')
            for pos, (_, row) in enumerate(kdata.iterrows(), 1):
                rname = f"{k}i_{pos}"
                if rname in grid.index:
                    grid.loc[rname, parent] = row['count']

    return grid, parent_order, k_boundaries, k_centers


def _draw_N_heatmap(
    grid: pd.DataFrame,
    N: int,
    parent_order: List[str],
    k_boundaries: List[int],
    k_centers: List[float],
    k_labels: List[str],
    count_threshold: Optional[float],
    log_scale: bool,
    col_width_in: float,
    row_height_in: float,
) -> plt.Figure:
    """
    Internal helper: render a single heatmap figure for one N-group.

    Figure dimensions scale automatically with the number of columns (2^N)
    and the number of parent rows, subject to minimum sizes.
    """
    n_cols = 2 ** N
    n_rows = len(parent_order)

    # Auto-size: each column gets col_width_in inches, each row row_height_in,
    # plus a fixed margin for the colorbar and labels.
    # fig_w = max(6.0, n_cols * col_width_in + 3.0)
    # fig_h = max(4.0, n_rows * row_height_in + 2.5)
    # fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    
    # ── 1. Initial figure: generous starting size so tight_layout has room ──
    fig, ax = plt.subplots(figsize=(n_cols * col_width_in + 4.0,
                                    n_rows * row_height_in + 3.5))

    # Apply threshold
    plot_grid = grid.copy()
    if count_threshold is not None:
        plot_grid = plot_grid.clip(upper=count_threshold)

    # Optional log1p transform
    if log_scale:
        plot_grid = plot_grid.where(plot_grid.isna(), np.log1p(plot_grid))

    cbar_label = ('log1p(count)' if log_scale else 'Count')

    # Zero-value highlighting: zeros → black, positives → viridis
    has_zeros = bool((grid == 0).any().any())
    if has_zeros:
        viridis = plt.cm.get_cmap('viridis')
        colors  = ['black'] + [viridis(i) for i in np.linspace(0, 1, 256)]
        cmap    = ListedColormap(colors)
        # Shift all non-NaN values up by 1 so 0 maps to the black entry
        shifted = plot_grid.copy()
        shifted = shifted.where(shifted.isna(), shifted + 1)
        shifted = shifted.where(grid != 0, 0)
        hm = sns.heatmap(
            shifted, ax=ax, cmap=cmap, annot=False,
            mask=grid.isna(), linewidths=0.05,
            cbar_kws={'label': cbar_label, 'shrink': 0.6},
            vmin=0, vmax=float(shifted.max().max()),
        )
        # Fix colorbar tick labels back to the untransformed scale
        cbar = hm.collections[0].colorbar
        ticks = cbar.get_ticks()
        tick_labels = []
        for t in ticks:
            if t == 0:
                tick_labels.append('0')
            else:
                val = max(0.0, t - 1)  # undo +1 shift
                if log_scale:
                    tick_labels.append(f'{val:.2f}')
                else:
                    tick_labels.append(str(int(round(val))))
        if count_threshold is not None and tick_labels:
            try:
                top = np.log1p(count_threshold) if log_scale else count_threshold
                if float(tick_labels[-1]) >= top:
                    tick_labels[-1] = f'≥{int(count_threshold)}'
            except (ValueError, IndexError):
                pass
        cbar.set_ticklabels(tick_labels)
    else:
        hm = sns.heatmap(
            plot_grid, ax=ax, cmap='viridis', annot=False,
            mask=grid.isna(), linewidths=0.05,
            cbar_kws={'label': cbar_label, 'shrink': 0.6},
        )
        if count_threshold is not None:
            cbar = hm.collections[0].colorbar
            ticks = cbar.get_ticks()
            labels = [f'{int(t)}' for t in ticks]
            top = np.log1p(count_threshold) if log_scale else count_threshold
            for i, t in enumerate(ticks):
                if t >= top:
                    labels[i] = f'≥{int(count_threshold)}'
                    break
            cbar.set_ticklabels(labels)

    # Vertical dividers between k-groups
    for x in k_boundaries:
        ax.axvline(x=x, color='white', linewidth=1.5, zorder=3)

    # Suppress the individual column tick labels (too many for large N)
    # ax.xaxis.tick_top()
    # ax.xaxis.set_label_position('top')
    # ax.set_xticklabels([], fontsize=0)
    k_tick_labels = [col.split('i_')[0] for col in grid.columns]
    tick_fontsize = max(4, min(8, int(180 / len(grid.columns))))
    
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position('top')
    ax.set_xticklabels(k_tick_labels, fontsize=tick_fontsize, rotation=0, ha='center')
    ax.tick_params(axis='y', labelsize=max(3, min(8, int(120 / n_rows))))

    # k-group labels below the heatmap body
    for center, label in zip(k_centers, k_labels):
        ax.text(
            center, n_rows + 0.4, label,
            ha='center', va='top', fontsize=8, fontweight='bold',
            transform=ax.transData,
        )

    thresh_note = f'  |  values capped at {count_threshold}' if count_threshold else ''
    log_note    = '  [log₁p scale]' if log_scale else ''
    ax.set_title(
        f'Library 2 barcode counts  —  N={N} parents\n'
        f'{n_rows} parent elements  ×  {n_cols} variants  '
        f'(k = 0 → {N} intact motifs)'
        f'{thresh_note}{log_note}',
        fontsize=11, fontweight='bold', pad=14,
    )
    ax.set_ylabel('Parent element', fontsize=9)
    ax.set_xlabel('← all perturbed (k=0)       intact motifs (k) →       unperturbed (k=N) →',
                  fontsize=8, labelpad=4)
    ax.xaxis.set_label_position('bottom')

    plt.tight_layout()
    
    ax_pos   = ax.get_position()                          # axes bbox in figure fraction
    ax_w_in  = fig.get_figwidth()  * ax_pos.width         # current axes width  (inches)
    ax_h_in  = fig.get_figheight() * ax_pos.height        # current axes height (inches)

    desired_ax_w = n_cols * col_width_in                  # target axes width
    desired_ax_h = n_rows * row_height_in                 # target axes height

    fig.set_size_inches(
        fig.get_figwidth()  * (desired_ax_w / ax_w_in),
        fig.get_figheight() * (desired_ax_h / ax_h_in),
    )
    
    return fig


def create_per_N_heatmaps(
    df: pd.DataFrame,
    count_threshold: Optional[float] = None,
    log_scale: bool = False,
    col_width_in: float = 0.35,
    row_height_in: float = 0.18,
    save_dir: Optional[str] = None,
    save_prefix: str = 'motif_heatmap',
    save_ext: str = 'png',
    show_plots: bool = True,
) -> dict:
    """
    Produce one independent figure per parent N value (N = total intact motifs).

    Each figure contains a single heatmap whose rows are the parent elements for
    that N and whose columns are all 2^N perturbation variants (k = 0..N intact
    motifs), separated by vertical white dividers between k-groups.

    Figure dimensions auto-scale with the number of columns (2^N) and the
    number of parent rows, so each N-group is independently legible.

    Parameters
    ----------
    df             : Input DataFrame (must have 'ID', 'count', 'parent',
                     'motifCount', 'parentMotifCount').
    count_threshold: Cap values above this before colouring (NaN / zero kept).
    log_scale      : Apply log1p transform; colorbar ticks back-transformed.
    col_width_in   : Inches per heatmap column (default 0.35).
    row_height_in  : Inches per heatmap row    (default 0.18).
    save_dir       : Directory to save figures.  None = do not save.
    save_prefix    : File name prefix  (saved as  <prefix>_N<N>.<ext>).
    save_ext       : File extension: 'png', 'pdf', 'svg', etc.
    show_plots     : Whether to call plt.show() for each figure.

    Returns
    -------
    figs : dict  {N (int): matplotlib Figure}
        One entry per N value present in the data.
    """
    processed_df, _ = process_dataframe_for_motif_grid(df)
    if processed_df.empty:
        print("No valid data.")
        return {}

    min_N = int(processed_df['parentMotifCount'].min())
    max_N = int(processed_df['parentMotifCount'].max())
    N_values = [
        N for N in range(min_N, max_N + 1)
        if not processed_df[processed_df['parentMotifCount'] == N].empty
    ]

    figs = {}
    for N in N_values:
        print(f"\n── Building heatmap for N={N} ──────────────────────────────")
        grid, parent_order, k_boundaries, k_centers, k_labels = _build_N_grid(
            processed_df, N
        )
        n_parents = len(parent_order)
        print(f"   {n_parents} parents  ×  {2**N} variant columns")

        fig = _draw_N_heatmap(
            grid=grid,
            N=N,
            parent_order=parent_order,
            k_boundaries=k_boundaries,
            k_centers=k_centers,
            k_labels=k_labels,
            count_threshold=count_threshold,
            log_scale=log_scale,
            col_width_in=col_width_in,
            row_height_in=row_height_in,
        )
        figs[N] = fig

        if save_dir is not None:
            out_path = os.path.join(save_dir, f"{save_prefix}_N{N}.{save_ext}")
            fig.savefig(out_path, dpi=300, bbox_inches='tight')
            print(f"   Saved → {out_path}")

        if show_plots:
            plt.show()
        else:
            plt.close(fig)

    return figs


def print_motif_grid_summary(df: pd.DataFrame) -> None:
    """
    Print a comprehensive summary of the combinatorial grid analysis,
    adapted for variable parent N (1 through max_N).
    """
    processed_df, column_names = process_dataframe_for_motif_grid(df)

    if processed_df.empty:
        print("No valid data after filtering.")
        return

    min_N = int(processed_df['parentMotifCount'].min())
    max_N = int(processed_df['parentMotifCount'].max())

    print("\n=== Combinatorial Motif Grid Analysis Summary ===")
    print(f"Total entries after filtering : {len(processed_df)}")
    print(f"Unique parents                : {processed_df['parent'].nunique()}")
    print(f"Parent N range                : {min_N}–{max_N}")
    print(f"Total grid columns            : {len(column_names)}")

    print("\nEntries by motif count (k = intact motifs in variant):")
    motif_dist = processed_df['motifCount'].value_counts().sort_index()
    for k, cnt in motif_dist.items():
        print(f"  k={k}: {cnt} entries")

    print("\nColumn structure per parent N:")
    for N in range(min_N, max_N + 1):
        parts = ' + '.join(
            f'C({N},{k})={comb(N,k)}' for k in range(N + 1)
        )
        print(f"  N={N}: {parts} = {2**N} columns")

    print("\nParents and data completeness by N:")
    grid_data = create_motif_grid_data(df)
    for N in range(min_N, max_N + 1):
        n_parents = (processed_df['parentMotifCount'] == N).sum()
        n_parents //= (N + 1)   # approximate (each parent has ≤ N+1 k-groups)
        n_parents_actual = int(
            processed_df[processed_df['parentMotifCount'] == N]['parent'].nunique()
        )
        n_cols_N = 2**N
        N_cols = [c for c in grid_data.columns if c.startswith(f'N{N}_')]
        N_rows = [p for p in grid_data.index
                  if processed_df[processed_df['parent'] == p]['parentMotifCount'].iloc[0] == N]
        if N_rows and N_cols:
            filled  = int(grid_data.loc[N_rows, N_cols].notna().sum().sum())
            total   = len(N_rows) * len(N_cols)
            pct     = 100 * filled / total if total else 0.0
            print(f"  N={N}: {n_parents_actual} parents, "
                  f"{n_cols_N} columns/parent, "
                  f"{filled}/{total} cells filled ({pct:.1f}%)")

    print("\nPer-k completeness within each N:")
    for N in range(min_N, max_N + 1):
        N_rows = [p for p in grid_data.index
                  if processed_df[processed_df['parent'] == p]['parentMotifCount'].iloc[0] == N]
        if not N_rows:
            continue
        for k in range(N + 1):
            k_cols = [f"N{N}_{k}_{pos}" for pos in range(1, comb(N, k) + 1)
                      if f"N{N}_{k}_{pos}" in grid_data.columns]
            if k_cols:
                filled  = int(grid_data.loc[N_rows, k_cols].notna().sum().sum())
                total   = len(N_rows) * len(k_cols)
                pct     = 100 * filled / total if total else 0.0
                print(f"    N={N}, k={k}: {filled}/{total} ({pct:.1f}%)")


def create_focused_motif_grid(
    df: pd.DataFrame,
    motif_counts: Optional[List[int]] = None,
    max_parents: Optional[int] = None,
    figsize: Tuple[int, int] = (12, 8),
    count_threshold: Optional[float] = None,
    log_scale: bool = False,
) -> Optional[plt.Figure]:
    """
    Focused heatmap for specific k values (intact-motif counts) and/or a
    subset of parents.

    Parameters
    ----------
    df             : Input dataframe.
    motif_counts   : List of k values to include (e.g. [0, 1]).  None = all k.
    max_parents    : If set, keep only the top-N parents by total BC count.
    figsize        : (width, height).
    count_threshold: Cap values above this.
    log_scale      : Apply log1p transform.

    Notes
    -----
    With variable parent N, columns are still N-prefixed (e.g. 'N3_1_2') so
    that the same k for different N parents occupies separate column groups.
    White-space blocks therefore appear between N-groups (x) and parent N-groups
    (y) in exactly the same way as in create_motif_grid_heatmap, just with
    fewer columns.
    """
    processed_df, _ = process_dataframe_for_motif_grid(df)

    if processed_df.empty:
        print("No valid data after filtering.")
        return None

    # Filter to requested k values
    if motif_counts is not None:
        processed_df = processed_df[processed_df['motifCount'].isin(motif_counts)]

    # Filter to top parents by total count (across all variants)
    if max_parents is not None:
        parent_totals = (
            processed_df.groupby('parent')['count'].sum()
            .nlargest(max_parents)
        )
        processed_df = processed_df[processed_df['parent'].isin(parent_totals.index)]

    if processed_df.empty:
        print("No data matches the specified criteria.")
        return None

    min_N = int(processed_df['parentMotifCount'].min())
    max_N = int(processed_df['parentMotifCount'].max())

    # Build focused column list: only columns for the requested k values
    k_set = set(motif_counts) if motif_counts is not None else None
    column_names = []
    for N in range(min_N, max_N + 1):
        for k in range(N + 1):
            if k_set is None or k in k_set:
                for pos in range(1, comb(N, k) + 1):
                    column_names.append(f"N{N}_{k}_{pos}")

    if not column_names:
        print("No columns match the requested motif_counts for the data present.")
        return None

    # Sorted parent list
    parent_order = (
        processed_df[['parent', 'parentMotifCount']]
        .drop_duplicates()
        .sort_values(['parentMotifCount', 'parent'])
        ['parent'].tolist()
    )
    parent_to_N = (
        processed_df[['parent', 'parentMotifCount']]
        .drop_duplicates()
        .set_index('parent')['parentMotifCount']
        .astype(int)
        .to_dict()
    )

    # Build grid
    grid_data = pd.DataFrame(np.nan, index=parent_order, columns=column_names, dtype=float)
    for parent in parent_order:
        N = parent_to_N[parent]
        pdata = processed_df[processed_df['parent'] == parent]
        for k in range(N + 1):
            if k_set is not None and k not in k_set:
                continue
            kdata = pdata[pdata['motifCount'] == k].sort_values('ID')
            for pos, (_, row) in enumerate(kdata.iterrows(), 1):
                col = f"N{N}_{k}_{pos}"
                if col in grid_data.columns:
                    grid_data.loc[parent, col] = row['count']

    # Apply threshold
    if count_threshold is not None:
        grid_data = grid_data.clip(upper=count_threshold)

    # Optional log1p
    plot_data = np.log1p(grid_data) if log_scale else grid_data

    # ── plot ─────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=figsize)

    has_zeros = bool((grid_data == 0).any().any())
    if has_zeros:
        viridis = plt.cm.get_cmap('viridis')
        colors  = ['black'] + [viridis(i) for i in np.linspace(0, 1, 256)]
        cmap    = ListedColormap(colors)
        shifted = plot_data.copy()
        shifted = shifted.where(shifted.isna(), shifted + 1)
        shifted = shifted.where(grid_data != 0, 0)
        sns.heatmap(
            shifted, ax=ax, cmap=cmap, annot=False,
            mask=grid_data.isna(), linewidths=0.1,
            cbar_kws={'label': 'log1p(count)' if log_scale else 'Count'},
            vmin=0, vmax=float(shifted.max().max()),
        )
    else:
        sns.heatmap(
            plot_data, ax=ax, cmap='viridis', annot=False,
            mask=grid_data.isna(), linewidths=0.1,
            cbar_kws={'label': 'log1p(count)' if log_scale else 'Count'},
        )

    # N-group dividers
    offset = 0
    for N in range(min_N, max_N + 1):
        n_cols = sum(
            comb(N, k) for k in range(N + 1)
            if (k_set is None or k in k_set)
        )
        offset += n_cols
        if N < max_N:
            ax.axvline(x=offset, color='white', linewidth=2, zorder=3)

    # Parent N-group row dividers
    rows_per_N = {
        N: sum(1 for p in parent_order if parent_to_N.get(p) == N)
        for N in range(min_N, max_N + 1)
    }
    r_off = 0
    for N in range(min_N, max_N):
        r_off += rows_per_N[N]
        ax.axhline(y=r_off, color='white', linewidth=2, zorder=3)

    ax.xaxis.tick_top()
    ax.xaxis.set_label_position('top')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=90, ha='center', fontsize=6)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=6)

    title = 'Focused Motif Grid'
    if motif_counts:
        title += f'  (k ∈ {motif_counts})'
    if max_parents:
        title += f'  (top {max_parents} parents by total count)'
    if count_threshold:
        title += f'  [capped at {count_threshold}]'
    if log_scale:
        title += '  [log₁p scale]'
    ax.set_title(title, fontsize=13, fontweight='bold', pad=50)
    ax.set_xlabel('Variants  [N{total}_{k}_{pos}]', fontsize=10)
    ax.set_ylabel('Parent element  (sorted by N)', fontsize=10)

    plt.tight_layout()
    plt.show()
    return fig


def analyze_count_distribution(df: pd.DataFrame) -> None:
    """
    Analyze the distribution of count values to help choose an appropriate
    threshold.  Unchanged from original.
    """
    processed_df, _ = process_dataframe_for_motif_grid(df)

    if processed_df.empty:
        print("No valid data after filtering.")
        return

    counts = processed_df['count'].dropna()

    print("=== Count Distribution Analysis ===")
    print(f"Total count values : {len(counts)}")
    print(f"Min                : {counts.min()}")
    print(f"Max                : {counts.max()}")
    print(f"Mean               : {counts.mean():.1f}")
    print(f"Median             : {counts.median():.1f}")
    print(f"Std dev            : {counts.std():.1f}")

    print("\nPercentiles:")
    for p in [50, 75, 90, 95, 99, 99.5, 99.9]:
        print(f"  {p:5}th : {counts.quantile(p/100):.1f}")

    print("\nSuggested threshold values:")
    print(f"  Conservative (95th) : {counts.quantile(0.95):.0f}")
    print(f"  Moderate     (99th) : {counts.quantile(0.99):.0f}")
    print(f"  Liberal    (99.5th) : {counts.quantile(0.995):.0f}")

    print("\nValues affected by threshold:")
    for name, q in [("Conservative", 0.95), ("Moderate", 0.99), ("Liberal", 0.995)]:
        threshold = counts.quantile(q)
        affected  = int((counts > threshold).sum())
        pct       = 100 * affected / len(counts)
        print(f"  {name} ({threshold:.0f}) : {affected} values ({pct:.1f}%)")


def get_motif_grid_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return the processed grid DataFrame for further analysis.
    Rows = parents (sorted by parentMotifCount); columns = 'N{N}_{k}_{pos}'.
    """
    return create_motif_grid_data(df)


def create_combined_heatmap(
    df: pd.DataFrame,
    count_threshold: Optional[float] = 50,
    log_scale: bool = True,
    col_width_in: float = 0.15,
    row_height_in: float = 0.13,
    min_panel_height_in: float = 0.55,
    min_parents_per_panel: int = 2,
    save_path: Optional[str] = None,
    show_plot: bool = True,
    dpi: int = 150,
) -> Optional[plt.Figure]:
    """
    Single combined figure containing one heatmap panel per parent N value,
    stacked vertically, with parent elements as COLUMNS and combinatorial
    variants (k = intact-motif count) as ROWS.

    This is the recommended function when all N-groups must appear in one
    figure (e.g. for publication or QC). It differs from
    ``create_per_N_heatmaps`` (one *separate* figure per N) and from
    ``create_motif_grid_heatmap`` (fuses all N-groups into one wide
    parents-as-rows panel, wasting space in lower-N rows).

    Layout
    ------
    • Each subplot panel spans exactly `len(parents)` grid columns out of a
      shared `max_parents`-wide GridSpec, giving a consistent column width
      (= one parent element) across all N-groups.
    • Each panel has 2^N rows (one per combinatorial variant), grouped by
      k = 0..N intact motifs, separated by horizontal white dividers.
    • Row heights use a shared `row_height_in`, with a floor of
      `min_panel_height_in` so low-N panels (e.g. N=1 → 2 rows) remain
      legible.
    • Small white-space gaps separate each N-group panel from its
      neighbours.
    • x-axis: no tick labels (genomic coordinates / element names removed).
    • y-axis: tick labels show the intact-motif count k for each row-group;
      the bottom-most row (k = N, the fully-intact "unperturbed" element)
      is explicitly labelled "N (unperturbed)".
    • A single shared colorbar spans the data panels on the right.
    • N-groups with fewer than `min_parents_per_panel` parents are too
      sparse to render as a meaningful grid (e.g. a single parent with
      2^6 = 64 variant rows and 1 column). These are excluded from the
      heatmap and instead summarised in a small table below the panels.

    Column naming inside each panel
    --------------------------------
    Uses the same ``{k}i_{pos}`` convention as ``create_per_N_heatmaps`` /
    ``_build_N_grid``, where k = intact-motif count and pos = 1-indexed rank
    within that k-group for the parent — transposed here so these become
    row labels.

    Parameters
    ----------
    df                    : Input dataframe (must have 'ID', 'count',
                            'parent', 'motifCount', 'parentMotifCount').
    count_threshold       : Cap raw counts above this value before colouring.
                            Prevents outlier elements from dominating the
                            colour scale. None disables capping.
                            Default 50 (≈99th pctile for Library 2 data).
    log_scale             : Apply log₁p transform after thresholding.
                            Colorbar ticks are back-transformed to raw-count
                            space.
    col_width_in          : Target width in inches per parent-element column.
    row_height_in         : Target height in inches per variant row.
    min_panel_height_in   : Minimum panel height in inches, regardless of
                            2^N, so low-N panels (2-4 rows) have room for
                            y-tick labels.
    min_parents_per_panel : N-groups with fewer parents than this are
                            excluded from the heatmap grid and listed in a
                            summary table instead. Default 2 (drops singleton
                            N-groups such as N=5/N=6 with 1 parent each).
    save_path             : Optional output path (e.g. 'combined_heatmap.png').
    show_plot             : Call plt.show() after rendering.
    dpi                   : Dots-per-inch for saving.

    Returns
    -------
    fig : matplotlib Figure, or None if no valid data.

    Example
    -------
    >>> fig = create_combined_heatmap(
    ...     data_df,
    ...     count_threshold=50,
    ...     log_scale=True,
    ...     save_path='combined_heatmap_allN.png',
    ... )
    """
    processed_df, _ = process_dataframe_for_motif_grid(df)
    if processed_df.empty:
        print("No valid data after filtering.")
        return None

    N_values_all = sorted(
        N for N in processed_df['parentMotifCount'].dropna().unique()
        if int(N) > 0
        and not processed_df[processed_df['parentMotifCount'] == N].empty
    )
    if not N_values_all:
        print("No N-groups with parentMotifCount > 0.")
        return None

    # ── build per-N transposed grids; split into panel vs. table groups ──────
    N_grids = {}
    panel_Ns, table_Ns = [], []
    for N_raw in N_values_all:
        N = int(N_raw)
        grid, parents, k_bounds, k_cents = _build_N_grid_transposed(processed_df, N)
        N_grids[N] = (grid, parents, k_bounds, k_cents)
        if len(parents) >= min_parents_per_panel:
            panel_Ns.append(N)
        else:
            table_Ns.append(N)
        print(f"  N={N:d}: {len(parents)} parents × {2**N} variant rows"
              f"{'  [-> summary table]' if len(parents) < min_parents_per_panel else ''}")

    if not panel_Ns:
        print("No N-groups meet min_parents_per_panel; nothing to plot.")
        return None

    # ── build summary-table rows for excluded N-groups ────────────────────────
    table_rows: List[List[str]] = []
    for N in table_Ns:
        _, parents, _, _ = N_grids[N]
        for p in parents:
            sub = processed_df[
                (processed_df['parentMotifCount'] == N) & (processed_df['parent'] == p)
            ]
            counts = sub['count'].values
            if len(counts) == 0:
                continue
            table_rows.append([
                str(p), str(N), f"{len(counts)}",
                f"{int(counts.min())}\u2013{int(counts.max())}",
                f"{np.median(counts):.1f}",
            ])

    # ── global colour scale (panel N-groups only) ─────────────────────────────
    all_vals = np.concatenate([N_grids[N][0].values.ravel() for N in panel_Ns])
    finite   = all_vals[np.isfinite(all_vals) & (all_vals >= 0)]
    if count_threshold is not None:
        finite = np.clip(finite, 0, count_threshold)
    global_vmax = float(np.log1p(finite.max())) if log_scale else float(finite.max())
    cmap = plt.cm.viridis

    # ── figure geometry ──────────────────────────────────────────────────────
    SPACER_GS = 1.0   # blank-row gap (in row_height_in units) between panels
    SPACER_W  = 1.0   # column gap (in col_width_in units) before colorbar
    CBAR_W    = 4.0   # colorbar width (in col_width_in units)

    max_parents = max(len(N_grids[N][1]) for N in panel_Ns)
    n_gs_cols   = max_parents + 2
    width_ratios = [1.0] * max_parents + [SPACER_W, CBAR_W]

    n_panels = len(panel_Ns)
    gs_rows: List[Tuple[str, Optional[int]]] = []
    height_ratios: List[float] = []
    for i, N in enumerate(panel_Ns):
        gs_rows.append(('data', N))
        height_ratios.append(max(min_panel_height_in, (2 ** N) * row_height_in))
        if i < n_panels - 1:
            gs_rows.append(('spacer', None))
            height_ratios.append(SPACER_GS)

    if table_rows:
        gs_rows.append(('spacer', None))
        height_ratios.append(SPACER_GS * 1.5)
        gs_rows.append(('table', None))
        height_ratios.append(0.45 * (len(table_rows) + 1) + 0.4)

    fig_w = (max_parents + SPACER_W + CBAR_W) * col_width_in + 1.0
    fig_h = sum(height_ratios) + 1.2

    print(f"\nCombined figure: {fig_w:.1f}\" × {fig_h:.1f}\" "
          f"({int(fig_w * dpi)}×{int(fig_h * dpi)} px at {dpi} dpi)")

    fig = plt.figure(figsize=(fig_w, fig_h))
    gs  = gridspec.GridSpec(
        nrows=len(gs_rows), ncols=n_gs_cols,
        figure=fig,
        height_ratios=height_ratios,
        width_ratios=width_ratios,
        hspace=0.15, wspace=0.0,
    )

    # ── draw each N-group panel (transposed) ──────────────────────────────────
    data_gi = [i for i, (kind, _) in enumerate(gs_rows) if kind == 'data']

    for gi, N in zip(data_gi, panel_Ns):
        grid, parents, k_bounds, k_cents = N_grids[N]
        n_rows = 2 ** N
        n_cols = len(parents)

        ax = fig.add_subplot(gs[gi, 0:n_cols])

        # Threshold + optional log transform
        plot_grid = grid.copy()
        if count_threshold is not None:
            plot_grid = plot_grid.clip(upper=count_threshold)
        if log_scale:
            plot_grid = plot_grid.where(plot_grid.isna(), np.log1p(plot_grid))

        # Distinguish zero-count (element present, 0 BCs) from NaN (absent)
        has_zeros = bool((grid == 0).any().any())
        if has_zeros:
            viridis = plt.cm.get_cmap('viridis')
            colors  = ['black'] + [viridis(j) for j in np.linspace(0, 1, 256)]
            panel_cmap = ListedColormap(colors)
            shifted = plot_grid.copy()
            shifted = shifted.where(shifted.isna(), shifted + 1)
            shifted = shifted.where(grid != 0, 0)
            sns.heatmap(
                shifted, ax=ax, cmap=panel_cmap,
                vmin=0, vmax=global_vmax + 1,
                annot=False, mask=grid.isna(),
                linewidths=0.05, linecolor='#444444',
                cbar=False, xticklabels=False, yticklabels=False,
            )
        else:
            sns.heatmap(
                plot_grid, ax=ax, cmap=cmap,
                vmin=0.0, vmax=global_vmax,
                annot=False, mask=grid.isna(),
                linewidths=0.05, linecolor='#444444',
                cbar=False, xticklabels=False, yticklabels=False,
            )

        # Remove element-name ticks entirely on x; keep small y ticks
        ax.tick_params(axis='x', length=0)
        ax.tick_params(axis='y', length=2)

        # k-group horizontal dividers
        for yb in k_bounds:
            ax.axhline(y=yb, color='white', linewidth=1.8, zorder=4)

        # y-axis tick labels = k (intact-motif count); k=N row = "unperturbed"
        ax.set_yticks(k_cents)
        y_labels = [str(k) for k in range(N + 1)]
        y_labels[-1] = f"{N} (unperturbed)"
        fs = max(5, min(8, int(70 // max(N + 1, 3))))
        ax.set_yticklabels(y_labels, fontsize=fs, rotation=0, va='center')

        ax.set_title(
            f'N = {N}   ·   {n_cols} parent CREs   ×   {n_rows} variant combinations',
            fontsize=9, fontweight='bold', pad=6,
        )
        ax.set_ylabel('Intact motifs (k)', fontsize=7, labelpad=2)

    # ── inset summary table for excluded (sparse) N-groups ────────────────────
    if table_rows:
        table_gi = [i for i, (kind, _) in enumerate(gs_rows) if kind == 'table'][0]
        ax_t = fig.add_subplot(gs[table_gi, 0:max_parents])
        ax_t.axis('off')

        col_labels = ['Parent', 'N\n(intact motifs)', '# variant\nelements',
                       'BC count\nrange', 'Median\nBC count']
        tbl = ax_t.table(
            cellText=table_rows,
            colLabels=col_labels,
            loc='center',
            cellLoc='center',
            colWidths=[0.18, 0.16, 0.16, 0.16, 0.16],
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(8)
        tbl.scale(1, 2.0)
        for (r, c), cell in tbl.get_celld().items():
            if r == 0:
                cell.set_text_props(fontweight='bold')
                cell.set_facecolor('#e0e0e0')
            cell.set_edgecolor('#999999')

        ax_t.set_title(
            f'Additional motif families excluded from grid '
            f'(< {min_parents_per_panel} parents per N-group)',
            fontsize=9, fontweight='bold', pad=10, loc='left',
        )

    # ── shared colorbar spanning the data panels ──────────────────────────────
    panel_span = slice(min(data_gi), max(data_gi) + 1)
    cbar_ax = fig.add_subplot(gs[panel_span, max_parents + 1])
    from matplotlib.colors import Normalize as _Norm
    from matplotlib.cm import ScalarMappable as _SM
    norm = _Norm(vmin=0, vmax=global_vmax)
    sm   = _SM(cmap=cmap, norm=norm); sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation='vertical')

    ticks = np.linspace(0, global_vmax, 7)
    if log_scale:
        raw      = [int(round(np.expm1(t))) for t in ticks]
        tick_lbl = [str(v) for v in raw]
        if count_threshold is not None:
            tick_lbl[-1] = f'≥{int(count_threshold)}'
        cbar.set_label('Barcode count  (log₁p scale)', fontsize=9, labelpad=6)
    else:
        tick_lbl = [str(int(t)) for t in ticks]
        cbar.set_label('Barcode count', fontsize=9, labelpad=6)
    cbar.set_ticks(ticks)
    cbar.set_ticklabels(tick_lbl, fontsize=8)
    cbar.ax.tick_params(labelsize=8, length=3)

    # ── super-title ────────────────────────────────────────────────────────────
    total_p  = sum(len(N_grids[N][1]) for N in N_values_all)
    panel_p  = sum(len(N_grids[N][1]) for N in panel_Ns)
    log_note = 'log₁p scale' if log_scale else 'linear scale'
    cap_note = f'  ·  capped at {int(count_threshold)} BCs' if count_threshold else ''
    excl_note = (
        f'  ·  {total_p - panel_p} additional element(s) in table below'
        if table_rows else ''
    )
    fig.suptitle(
        f'Library 2  —  barcode coverage across combinatorial motif families\n'
        f'{panel_p} parent CREs shown  (N = {min(panel_Ns)}\u2013{max(panel_Ns)} intact motifs)'
        f'{excl_note}  ·  {log_note}{cap_note}',
        fontsize=11, fontweight='bold', y=1.005,
    )

    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight', facecolor='white')
        print(f"Saved → {save_path}")
    if show_plot:
        plt.show()

    return fig


# ─────────────────────────────────────────────────────────────────────────────
# EXAMPLE USAGE
# ─────────────────────────────────────────────────────────────────────────────
#%%
# data_df is already in memory from the loading section above.

# 1. Inspect count distribution to pick a threshold
analyze_count_distribution(data_df)
#%%
# 2. Unified heatmap — all N values in one figure, parents sorted N=1→max_N.
#    Best for an overview; can be wide with large max_N.
fig = create_motif_grid_heatmap(data_df, save_path='motif_heatmap_original.png')
#%%
# With count threshold (caps top outliers so the color scale is not dominated
# by a handful of extremely high-count elements)
fig = create_motif_grid_heatmap(data_df, count_threshold=550,
                                save_path='motif_heatmap_thresh550.png')
#%%
fig = create_motif_grid_heatmap(data_df, count_threshold=1000,
                                save_path='motif_heatmap_thresh1000.png')
#%%
# Log-scale variant — useful when counts span several orders of magnitude
fig = create_motif_grid_heatmap(data_df, log_scale=True,
                                save_path='motif_heatmap_log.png')
#%%
# 3. Per-N heatmaps (primary recommended approach) ───────────────────────────
#    One independent figure per parent N value.  Figures auto-size to their
#    number of rows (parents) and columns (2^N variants).
#    Returns a dict {N: Figure} so individual figures can be inspected later.

# Default: display all N-group figures sequentially, no saving
figs = create_per_N_heatmaps(data_df)
#%%
# With a count threshold to prevent outlier elements from washing out the scale
figs = create_per_N_heatmaps(data_df, count_threshold=600)
#%%
# Log-scale + threshold (recommended when BC counts span multiple orders)
figs = create_per_N_heatmaps(data_df, count_threshold=1000, log_scale=True)
#%%
# Save every N-group figure; files named motif_heatmap_N1.png, _N2.png, etc.
figs = create_per_N_heatmaps(
    data_df,
    count_threshold=1000,
    save_dir='.',            # directory to write into
    save_prefix='motif_heatmap',
    save_ext='png',
    show_plots=False,        # suppress interactive display when batch-saving
)
#%%
# Access a specific N-group figure afterwards:
fig_N4 = figs.get(4)        # Figure for N=4 parents, or None if N=4 absent

# 4. Print the full combinatorial summary
print_motif_grid_summary(data_df)

# 5. Focused views
# Only variants with 0 or 1 intact motifs (all parents)
create_focused_motif_grid(data_df, motif_counts=[0, 1], count_threshold=1000)

# Only fully perturbed variants
create_focused_motif_grid(data_df, motif_counts=[0], figsize=(4, 10))

# Top 20 parents by total BC count, all k values
create_focused_motif_grid(data_df, max_parents=20, figsize=(20, 8),
                          count_threshold=800)

# k=2 and k=3, log scale, top 10 parents
create_focused_motif_grid(data_df, motif_counts=[2, 3], max_parents=10,
                          count_threshold=1200, log_scale=True)

# 6. Raw grid data for downstream analysis
grid_data = get_motif_grid_data(data_df)
print("Grid shape :", grid_data.shape)
print("Columns    :", grid_data.columns.tolist()[:10], "...")
print(grid_data.head())

#%%
# 7. Combined single-figure heatmap — ALL N-groups in one figure ─────────────
#    Parent elements are columns, combinatorial variants (k = intact motifs)
#    are rows. Each N-group gets its own panel, stacked vertically with a
#    small white-space gap between panels; column widths are kept consistent
#    across all N values via a shared GridSpec. N-groups with too few
#    parents to form a meaningful grid (default: <2) are excluded from the
#    panels and summarised in a small table below instead.
#
#    Recommended when you need a single deliverable covering the full
#    combinatorial space (e.g. a supplement figure or QC report).

# Default: log1p scale, cap at 50 BCs, drop N-groups with <2 parents
fig = create_combined_heatmap(data_df, save_path='combined_heatmap_allN.png')
#%%
# Linear scale (no log transform) with a higher cap
fig = create_combined_heatmap(data_df, count_threshold=200, log_scale=False,
                               save_path='combined_heatmap_linear.png')
#%%
# No threshold — show full dynamic range (log scale still recommended)
fig = create_combined_heatmap(data_df, count_threshold=None, log_scale=True,
                               save_path='combined_heatmap_no_cap.png')
#%%
# Custom cell sizing, and a stricter cutoff for the summary table
# (e.g. require at least 3 parents per N-group to get its own panel)
fig = create_combined_heatmap(
    data_df,
    count_threshold=50,
    log_scale=True,
    col_width_in=0.15,        # width per parent-element column
    row_height_in=0.13,       # height per variant row
    min_parents_per_panel=3,
    save_path='combined_heatmap_compact.png',
    show_plot=False,
)

# ─────────────────────────────────────────────────────────────────────────────
# COLUMN NAMING REFERENCE
# ─────────────────────────────────────────────────────────────────────────────
# Columns are named  'N{N}_{k}_{pos}'  where:
#   N   = total intact motifs in the parent element  (1–6 for Library 2)
#   k   = intact motifs in this variant              (0 = all perturbed, N = unperturbed)
#   pos = arbitrary rank within this N/k combination (1-indexed, sorted by element ID)
#
# Column counts per N-group  = 2^N  (sum_{k=0}^{N} C(N,k))
#   N=1 → 2  columns   (1+1)
#   N=2 → 4  columns   (1+2+1)
#   N=3 → 8  columns   (1+3+3+1)
#   N=4 → 16 columns   (1+4+6+4+1)
#   N=5 → 32 columns   (1+5+10+10+5+1)
#   N=6 → 64 columns   (1+6+15+20+15+6+1)
#
# Zero-count cells (element present in ref_seqs but detected by 0 barcodes)
# are rendered in BLACK to distinguish them from NaN cells (structurally absent
# combinations, shown as white / masked).
