# -*- coding: utf-8 -*-
"""
completeWorkflow_v9 — MERGED PREPROCESSING HEAD
================================================
Replaces lines 1–318 of completeWorkflow_v8_2.py.

This block merges the independent preprocessing implementation from
validate_pipeline_element_family_v3.py (CELL 0 → CELL 6 (ALT)) into the
completeWorkflow object model, so that no manual patching of
`elementExp` / `collapsedID` / `tmpExp.cpm_val` is required.

USAGE
-----
Paste completeWorkflow_v8_2.py lines 319 → EOF immediately after CELL 8
below (i.e. starting at the line `# Add the motif-based subsetting:`).
Everything downstream of that point runs unmodified.

PROCESSING ORDER (validate_pipeline_element_family_v3, CELL 6 ALT path)
----------------------------------------------------------------------
  1. Load count files                        (STEP 1)
  2. minBC filter        → NaN               (STEP 2)
  3. pDNA count filter   → row drop          (STEP 3)
  4. CPM                                     (STEP 4)
  5. Per-barcode log2(RNA/DNA)               (STEP 5/6 ALT-a..c)
  6. Median collapse barcodes → elements     (STEP 5/6 ALT-d)

  NOTE: the shuffled normalisation (validate STEP 7) is deliberately NOT
  performed here.  completeWorkflow performs it itself downstream via
  tmpExp.normalize_test_to_shuffled_by_condition().  Running it here as
  well would subtract the shuffled mean twice.

OBJECTS HANDED OFF TO THE DOWNSTREAM WORKFLOW (see CELL 8)
----------------------------------------------------------
  tmp           TDM_lib_setup.TDMlibrary
                  .dataList  = rna_sample_names   (pDNA removed)
                  .dataIDs   = surviving barcode IDs, shape (n_bc, 1)
                  .mergedData, .countsFilter populated for QC methods
  tmpExp        TDM_expression_v3.libraryExpression
                  .cpm_val   = rna_cpm_per_bc     (barcode-level RNA CPM)
  elementExp    (n_elements × n_RNA)  log2(RNA/DNA), median-collapsed
  collapsedID   element IDs, shuffled controls INCLUDED
  conditions    unique condition labels, first-occurrence order
  samples       full sample-name array, pDNA INCLUDED
  unique_no_sort helper function

Spyder usage: run each #%% cell with Ctrl+Enter / F9.
"""

# =============================================================================
#%% CELL 0 — IMPORTS & CONFIGURATION
# =============================================================================
import os
import sys
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import statsmodels.api as sm                # lowess for the CV plot
import concurrent.futures
from scipy import stats
from collections import Counter, defaultdict
from Bio.Seq import Seq
from Bio import SeqUtils
from itertools import combinations

# ---- USER-EDITABLE PARAMETERS ----------------------------------------------

# Directory containing one .txt count file per sample (named <sample>.txt)
# COUNTS_DIR = r'C:/Users/cflor/Desktop/Myt1l/sequencing/sortSeq/2B11_Lib2/merged_counts'
COUNTS_DIR = r'C:/Users/jdlab/Desktop/myt1l/lentiMPRA/sortSeq_all/2B11_Lib2/merged_counts'

# Text file listing sample names (one per line, no extension)
# SAMPLE_NAMES_FILE = 'sampleNames_bin2-1_filtered.txt'
SAMPLE_NAMES_FILE = 'sampleNames_updated_bin2-1_rep3_5_filtered.txt'
# SAMPLE_NAMES_FILE = 'sampleNames_updated_bin2-1_rep3_5_filtered_noRep7.txt'
# SAMPLE_NAMES_FILE = 'sampleNames_updated_bin1-3_2-1_rep3_5_filtered.txt'
# SAMPLE_NAMES_FILE = 'sampleNames.txt'
# SAMPLE_NAMES_FILE = 'sampleNames_pDNA.txt'

# DNA keyword used in sample names
DNA_KEYWORD = 'pDNA'

# STEP 2 — minBC filter threshold.  Barcodes-with-count>0 must be > MIN_BC
#          per element per sample, else that element-sample is NaN'd.
MIN_BC = 7

# STEP 3 — pDNA raw-count minimum.  See PDNA_FILTER_MODE below.
MIN_PDNA_COUNTS = 25

# 'any'  : keep barcode if ANY pDNA replicate has count >= MIN_PDNA_COUNTS
# 'all'  : keep barcode only if ALL pDNA replicates do (original pipeline)
PDNA_FILTER_MODE = 'any'

# ---- QC toggles -------------------------------------------------------------
RUN_COUNT_DISTRIBUTION_QC = True
RUN_CV_QC                 = True
RUN_CORRELATION_QC        = True
RUN_PCA_QC                = True

# ---- END USER PARAMETERS ----------------------------------------------------

os.chdir(COUNTS_DIR)

import TDM_expression_v3_naming
import TDM_lib_setup

print("=== completeWorkflow_v9 — merged preprocessing head ===")
print(f"Counts directory : {COUNTS_DIR}")
print(f"Sample names file: {SAMPLE_NAMES_FILE}")


# =============================================================================
#%% CELL 1 — HELPER FUNCTIONS
# =============================================================================

def unique_no_sort(arr):
    """Return unique elements in first-occurrence order (no alphabetical sort)."""
    arr = np.asarray(arr)
    _, idx = np.unique(arr, return_index=True)
    return arr[np.sort(idx)]


def parse_element_base(barcode_id):
    """
    Strip the trailing _<bcIdx> token to recover the element name.

    'chr7:45718079-45718673_3'            -> 'chr7:45718079-45718673'
    'chr7:45718079-45718673;(123_456)_2'  -> 'chr7:45718079-45718673;(123_456)'
    'chr7:45718079-45718673_shuffled_1'   -> 'chr7:45718079-45718673_shuffled'

    Identical to the pipeline convention: '_'.join(x.split('_')[:-1])
    """
    parts = barcode_id.split('_')
    return '_'.join(parts[:-1])


def element_family_base(element_id):
    """Genomic-coordinate base of an element ID (everything before the first ';')."""
    return element_id.split(';')[0]


def corrSub(val, dNames, names):
    """
    Subset columns of `val` whose sample name contains any substring in `names`.
    Returns (subset_matrix, matched_sample_names).
    `names` must be a list.
    """
    dataIdx = []
    sample  = []
    for idx in range(len(dNames)):
        for name in names:
            if name in dNames[idx]:
                dataIdx.append(idx)
                sample.append(dNames[idx])
    subData = np.take(val, dataIdx, axis=1)
    return subData, sample


print("Helper functions defined.")


# =============================================================================
#%% CELL 2 — STEP 1: LOAD COUNT FILES  →  populate TDMlibrary
# =============================================================================
"""
Each sample has one tab-separated file named <sample>.txt with a header row:
    <barcode_id>  <count>
All files must share identical barcode ordering (asserted below).
"""

print("\n" + "="*70)
print("STEP 1 — LOAD COUNT FILES")
print("="*70)

samples = np.loadtxt(SAMPLE_NAMES_FILE, dtype=object)
if samples.ndim == 0:                       # single-sample edge case
    samples = samples.reshape(1)
sample_names = list(samples.astype(str))
n_samples    = len(sample_names)

print(f"\nSamples ({n_samples}):")
for s in sample_names:
    print(f"  {s}")

# Load first file to establish barcode order
fname0 = f"{sample_names[0]}.txt"
df0 = pd.read_csv(fname0, sep='\t', header=0, names=['id', 'count'])
barcode_ids_raw = df0['id'].values.astype(str)
n_barcodes = len(barcode_ids_raw)
print(f"\nBarcodes in first file: {n_barcodes}")

raw_counts = np.zeros((n_barcodes, n_samples), dtype=float)
raw_counts[:, 0] = df0['count'].values.astype(float)

for col_i in range(1, n_samples):
    fname = f"{sample_names[col_i]}.txt"
    dfi   = pd.read_csv(fname, sep='\t', header=0, names=['id', 'count'])
    ids_i = dfi['id'].values.astype(str)
    assert np.all(ids_i == barcode_ids_raw), \
        f"Barcode ID mismatch in sample '{sample_names[col_i]}': check file order."
    raw_counts[:, col_i] = dfi['count'].values.astype(float)

print(f"Raw counts matrix shape: {raw_counts.shape}  (barcodes × samples)")
print(f"Count range: {raw_counts.min():.0f} – {raw_counts.max():.0f}")

# Element base name for every barcode
element_bases_raw = np.array([parse_element_base(bid) for bid in barcode_ids_raw])
unique_elems_raw  = unique_no_sort(element_bases_raw)
print(f"Unique elements (raw): {len(unique_elems_raw)}")

# pDNA / RNA column indices
pdna_col_idx     = [i for i, s in enumerate(sample_names) if DNA_KEYWORD in s]
rna_col_idx      = [i for i, s in enumerate(sample_names) if DNA_KEYWORD not in s]
rna_sample_names = [sample_names[i] for i in rna_col_idx]

print(f"pDNA columns ({len(pdna_col_idx)}): {[sample_names[i] for i in pdna_col_idx]}")
print(f"RNA columns  ({len(rna_col_idx)}):  {rna_sample_names}")

# ---- Populate TDMlibrary so its QC methods operate on this data -------------
# TDMlibrary is a plain container; we bypass load_data() and set the attributes
# it would have produced.  dataIDs is shape (n_bc, 1) to match the pipeline.
tmp = TDM_lib_setup.TDMlibrary(os.getcwd())
tmp.dataList   = list(sample_names)                       # ALL samples for now
tmp.dataIDs    = barcode_ids_raw.reshape(-1, 1).astype(object)
tmp.mergedData = raw_counts

print(f"\ntmp.mergedData : {tmp.mergedData.shape}")
print(f"tmp.dataIDs    : {tmp.dataIDs.shape}")
print(f"tmp.dataList   : {len(tmp.dataList)} samples (pDNA still included)")


# =============================================================================
#%% CELL 2b — QC: COUNT DISTRIBUTION ANALYSIS
# =============================================================================
"""
Ported from completeWorkflow_v8_2.py lines 54–90.
Operates on the raw (pre-filter) count matrix, exactly as before.
"""

if RUN_COUNT_DISTRIBUTION_QC:
    from count_distribution_analysis import CountDistributionAnalyzer

    countAnalyzer = CountDistributionAnalyzer(
        merged_data=tmp.mergedData,
        data_ids=tmp.dataIDs,
        data_list=tmp.dataList
    )

    print("\n1. Generating barcode-level count distributions...")
    countDist = countAnalyzer.plot_barcode_count_distributions(
        dna_keyword=DNA_KEYWORD,
        plot_type='histogram'   # 'both'
        # save_path='barcode_count_distributions.png'
    )

    print("\n2. Generating element-level count distributions...")
    elemDist = countAnalyzer.plot_element_count_distributions(
        dna_keyword=DNA_KEYWORD,
        plot_type='histogram'   # 'both'
        # save_path='element_count_distributions.png'
    )

    print("\n3. Generating barcode correlation plot...")
    fig, corr_df = countAnalyzer.plot_barcode_correlation(
        # save_path='barcode_correlation.png'
    )

    print("\n4. Generating summary statistics...")
    summary_df = countAnalyzer.generate_summary_statistics(
        dna_keyword=DNA_KEYWORD,
        target_counts=[10, 20, 30, 40, 50],
        alignment_rate=0.6
    )


# =============================================================================
#%% CELL 2c — QC: COEFFICIENT OF VARIATION (read-depth cutoff diagnostic)
# =============================================================================
"""
Ported from completeWorkflow_v8_2.py lines 96–110.
tmp.getFilterMetric() reads tmp.mergedData, which was populated in CELL 2.
The dashed line marks the mean-count-per-BC threshold under consideration.
"""

if RUN_CV_QC:
    CV, BCmean = tmp.getFilterMetric()
    coefVar = pd.DataFrame({'CV': CV, 'BCmean': BCmean})
    lowess  = sm.nonparametric.lowess(coefVar.CV, coefVar.BCmean, frac=0.1)

    fig = plt.figure(figsize=(10, 7))
    ax  = fig.add_subplot(111)
    ax1 = sns.scatterplot(data=coefVar, x='BCmean', y='CV', color='blue')
    ax1.axvline(x=MIN_PDNA_COUNTS, color="red", linestyle="dashed")
    ax2 = plt.plot(lowess[:, 0], lowess[:, 1], 'r-')
    plt.xlabel('Mean Count per BC')
    plt.ylabel('CV')
    plt.xlim(0, 200)
    plt.show()


# =============================================================================
#%% CELL 3 — STEP 2: minBC FILTER
# =============================================================================
"""
For each element and each sample:
  if (number of barcodes with raw count > 0) <= MIN_BC
  → set those barcode entries for that sample column to NaN.

Matches TDM_lib_setup.TDMlibrary.minBC(): strict '>' comparison, so MIN_BC = 7
keeps elements with at least 8 detected barcodes in that sample.
"""

print("\n" + "="*70)
print(f"STEP 2 — minBC FILTER  (barcodes with count > 0 must be > {MIN_BC})")
print("="*70)

minbc_filtered = raw_counts.copy()

n_nan_set        = 0
n_elems_any_drop = 0

for elem in unique_elems_raw:
    bc_idx = np.where(element_bases_raw == elem)[0]
    subset = raw_counts[bc_idx, :]

    elem_dropped = False
    for col_i in range(n_samples):
        n_pos = (subset[:, col_i] > 0).sum()
        if n_pos <= MIN_BC:
            minbc_filtered[bc_idx, col_i] = np.nan
            n_nan_set += len(bc_idx)
            elem_dropped = True

    if elem_dropped:
        n_elems_any_drop += 1

print(f"  NaN entries set by minBC filter : {n_nan_set}")
print(f"  Elements with ≥1 sample NaN'd   : {n_elems_any_drop}")
print(f"  Fraction of values NaN          : "
      f"{np.isnan(minbc_filtered).sum() / minbc_filtered.size:.3f}")


# =============================================================================
#%% CELL 4 — STEP 3: pDNA MINIMUM COUNT FILTER
# =============================================================================
"""
Row-level drop based on ORIGINAL raw counts (matching filterBCmetric_pDNA,
which reads mergedData rather than the minBC-NaN'd matrix).

Outputs:
  counts_work     post-drop count matrix (minBC NaNs preserved)
  barcode_ids     barcode IDs for kept rows
  element_bases   element base names for kept rows
  unique_elems    unique element IDs after filtering  (shuffled INCLUDED)
"""

print("\n" + "="*70)
print(f"STEP 3 — pDNA COUNT FILTER  (mode='{PDNA_FILTER_MODE}', "
      f"threshold ≥ {MIN_PDNA_COUNTS})")
print("="*70)

pdna_raw = raw_counts[:, pdna_col_idx]
if PDNA_FILTER_MODE == 'any':
    pass_pdna = np.any(pdna_raw >= MIN_PDNA_COUNTS, axis=1)
elif PDNA_FILTER_MODE == 'all':
    pass_pdna = np.all(pdna_raw >= MIN_PDNA_COUNTS, axis=1)
else:
    raise ValueError("PDNA_FILTER_MODE must be 'any' or 'all'")

print(f"  Barcodes before pDNA filter: {len(pass_pdna)}")
print(f"  Barcodes passing           : {pass_pdna.sum()}")
print(f"  Barcodes dropped           : {(~pass_pdna).sum()}")

counts_work     = minbc_filtered[pass_pdna, :].copy()
barcode_ids     = barcode_ids_raw[pass_pdna]
element_bases   = element_bases_raw[pass_pdna]
raw_counts_kept = raw_counts[pass_pdna, :]

unique_elems = unique_no_sort(element_bases)
print(f"  Unique elements after pDNA filter: {len(unique_elems)}")

# ---- Sync TDMlibrary to the surviving barcode set ---------------------------
tmp.dataIDs     = barcode_ids.reshape(-1, 1).astype(object)
tmp.countsFilter = counts_work
print(f"\n  tmp.dataIDs     resynced: {tmp.dataIDs.shape}")
print(f"  tmp.countsFilter set    : {tmp.countsFilter.shape}")


# =============================================================================
#%% CELL 5 — STEP 4: CPM  →  populate libraryExpression
# =============================================================================
"""
Library-size denominator uses only strictly positive, non-NaN entries per
column, so zeros and minBC flags do not inflate the effective library size.

  count > 0, not NaN  →  CPM = (count / col_sum_positive_nonNaN) × 1e6
  count == 0, not NaN →  CPM = 0
  NaN (minBC flag)    →  CPM = NaN

No barcode-level pseudocount: in the ALT path, zero-CPM entries become NaN
before the log and are excluded from the nanmedian collapse.
"""

print("\n" + "="*70)
print("STEP 4 — CPM  (library size from positive, non-NaN counts only)")
print("="*70)

cond_labels  = np.array(['_'.join(s.split('_')[:-1]) for s in sample_names])
unique_conds = unique_no_sort(cond_labels)
cond_col_map = {c: [i for i, cl in enumerate(cond_labels) if cl == c]
                for c in unique_conds}

print(f"\n  Condition groups derived from sample names:")
for cond, cols in cond_col_map.items():
    print(f"    '{cond}' → columns {cols}")

cpm_matrix = np.full(counts_work.shape, np.nan, dtype=float)

for col_i in range(counts_work.shape[1]):
    col       = counts_work[:, col_i]
    pos_mask  = (~np.isnan(col)) & (col > 0)
    zero_mask = (~np.isnan(col)) & (col == 0)
    col_sum   = float(np.sum(col[pos_mask]))
    if col_sum > 0:
        cpm_matrix[pos_mask,  col_i] = (col[pos_mask] / col_sum) * 1e6
        cpm_matrix[zero_mask, col_i] = 0.0
    else:
        cpm_matrix[:, col_i] = np.nan

print(f"\n  CPM matrix shape   : {cpm_matrix.shape}")
print(f"  CPM NaN count      : {int(np.isnan(cpm_matrix).sum())}")
print(f"  CPM zero count     : {int(np.sum(cpm_matrix == 0))}")
print(f"  CPM positive count : {int(np.sum(cpm_matrix > 0))}")
print(f"  CPM range (positive): "
      f"{cpm_matrix[cpm_matrix > 0].min():.4f} – {np.nanmax(cpm_matrix):.2f}")

# ---- Construct libraryExpression --------------------------------------------
# Downstream methods take their data as arguments and never read instance
# state, so this instance functions as a method handle.  cpm_val is set for
# the QC cells below and is reassigned to barcode-level RNA CPM in CELL 8.
tmpExp = TDM_expression_v3_naming.libraryExpression(sample_names, counts_work)
tmpExp.cpm_val = cpm_matrix
print(f"\n  tmpExp constructed; tmpExp.cpm_val = {tmpExp.cpm_val.shape}")


# =============================================================================
#%% CELL 5b — QC: ALL PAIRWISE CORRELATIONS PER CONDITION
# =============================================================================
"""
Ported from completeWorkflow_v8_2.py lines 149–167.
condition_map is built programmatically from the sample names rather than
hardcoded, so it adapts to whichever SAMPLE_NAMES_FILE is in use.
Correlations here are computed on barcode-level CPM across all samples.
"""

if RUN_CORRELATION_QC:
    condition_map = {}
    for idx, s in enumerate(sample_names):
        cond = s.split('_')[0]
        condition_map.setdefault(cond, []).append(idx)

    print("\n  condition_map (barcode-level CPM):")
    for cond, cols in condition_map.items():
        print(f"    {cond:<12s} → columns {cols}")

    corr_dict = tmpExp.correlation_boxplot(
        x=tmpExp.cpm_val,
        sample_names=sample_names,
        condition_map=condition_map,
    )


# =============================================================================
#%% CELL 5c — QC: PAIRWISE CORRELATION MATRIX FOR A SAMPLE SUBSET
# =============================================================================
"""
Ported from completeWorkflow_v8_2.py lines 182–206, reduced to one example.
Change the substring list to inspect any condition; corrSub matches on
substring, so ['pDNA'] or ['pDNA', 'bin1-1'] both work.
"""

if RUN_CORRELATION_QC:
    subData, subNames = corrSub(tmp.mergedData, tmp.dataList, ['pDNA'])
    tmpExp.correlation(subData, subNames)
    plt.show()

    # Additional examples — uncomment as needed:
    # subData, subNames = corrSub(tmp.mergedData, tmp.dataList, ['RFP'])
    # tmpExp.correlation(subData, subNames); plt.show()
    # subData, subNames = corrSub(tmp.mergedData, tmp.dataList, ['bin1-1'])
    # tmpExp.correlation(subData, subNames); plt.show()


# =============================================================================
#%% CELL 5d — QC: PCA ON BARCODE-LEVEL CPM
# =============================================================================
"""
Ported from completeWorkflow_v8_2.py lines 209–212.
tmp.dataList still contains all samples (pDNA included) at this point, which
matches the original call.
"""

if RUN_PCA_QC:
    pcaDF = tmp.calculatePCA(tmpExp.cpm_val, tmp.dataList, 2, 'PC1', 'PC2')
    tmp.PCplus(10, pcaDF)


# =============================================================================
#%% CELL 6 — STEP 5/6 (ALT): PER-BARCODE log2(RNA/DNA)  +  MEDIAN COLLAPSE
# =============================================================================
"""
Compute log2(RNA/DNA) per barcode, then median-collapse to one row per element.

Versus collapse-then-log2, this preserves barcode-level variation in the
expression ratio before reduction and avoids the median-of-ratios vs
ratio-of-medians asymmetry.

  a) Per-barcode mean pDNA CPM (nanmean across pDNA replicates)
  b) Zero/NaN pDNA mean → NaN  (no valid ratio)
  c) Per-barcode log2(RNA_CPM / mean_pDNA_CPM); zero RNA CPM → NaN
  d) nanmedian across barcodes → (n_elements, n_RNA)

No element-level pseudocount is required: zero-CPM barcodes become NaN in (c)
and are excluded from the nanmedian.  An element-sample is NaN only when ALL
its surviving barcodes are NaN, which is the intended behaviour.
"""

print("\n" + "="*70)
print("STEP 5/6 (ALT) — PER-BARCODE log2(RNA/DNA)  +  MEDIAN COLLAPSE")
print("="*70)

# a) Per-barcode mean pDNA CPM
pdna_cpm_per_bc  = cpm_matrix[:, pdna_col_idx].copy()
mean_pdna_per_bc = np.nanmean(pdna_cpm_per_bc, axis=1)

# b) Zero pDNA mean → NaN
n_zero_pdna_bc = int((mean_pdna_per_bc == 0).sum())
mean_pdna_per_bc[mean_pdna_per_bc == 0] = np.nan
print(f"\n  Barcodes with zero mean pDNA CPM : {n_zero_pdna_bc}  (→ NaN log2)")
print(f"  Barcodes with NaN mean pDNA CPM  : {int(np.isnan(mean_pdna_per_bc).sum())}")

# c) Per-barcode log2(RNA/DNA)
rna_cpm_per_bc = cpm_matrix[:, rna_col_idx].copy()
rna_cpm_per_bc[rna_cpm_per_bc == 0] = np.nan

log2_per_bc = np.log2(rna_cpm_per_bc / mean_pdna_per_bc[:, np.newaxis])
log2_per_bc[np.isinf(log2_per_bc)] = np.nan

print(f"\n  Per-barcode log2 shape       : {log2_per_bc.shape}")
print(f"  Per-barcode log2 NaN count   : {int(np.isnan(log2_per_bc).sum())}")
n_finite = int(np.isfinite(log2_per_bc).sum())
print(f"  Per-barcode log2 finite count: {n_finite}")
if n_finite > 0:
    print(f"  Per-barcode log2 range       : "
          f"{np.nanmin(log2_per_bc):.3f} – {np.nanmax(log2_per_bc):.3f}")

# d) Median collapse
n_unique   = len(unique_elems)
n_rna_cols = len(rna_col_idx)
expression = np.full((n_unique, n_rna_cols), np.nan)

for ei, elem in enumerate(unique_elems):
    bc_idx = np.where(element_bases == elem)[0]
    expression[ei, :] = np.nanmedian(log2_per_bc[bc_idx, :], axis=0)

print(f"\n  Collapsed log2 expression shape : {expression.shape}")
print(f"  NaN count after collapse        : {int(np.isnan(expression).sum())}")
print(f"  Expression range                : "
      f"{np.nanmin(expression):.3f} – {np.nanmax(expression):.3f}")


# =============================================================================
#%% CELL 5b — QC: ALL PAIRWISE CORRELATIONS PER CONDITION
# =============================================================================
"""
Ported from completeWorkflow_v8_2.py lines 149–167.
condition_map is built programmatically from the sample names rather than
hardcoded, so it adapts to whichever SAMPLE_NAMES_FILE is in use.
Correlations here are computed on barcode-level CPM across all samples.
"""

if RUN_CORRELATION_QC:
    condition_map = {}
    for idx, s in enumerate(sample_names[:-3]):
        cond = s.split('_')[0]
        condition_map.setdefault(cond, []).append(idx)

    print("\n  condition_map (barcode-level CPM):")
    for cond, cols in condition_map.items():
        print(f"    {cond:<12s} → columns {cols}")

    corr_dict = tmpExp.correlation_boxplot(
        x=expression,
        sample_names=sample_names[:-3],
        condition_map=condition_map,
    )


# =============================================================================
#%% CELL 7 — CONSISTENCY CHECKS
# =============================================================================
"""
Guards against the failure modes that silently corrupt downstream analysis.
All are cheap; leave them enabled.
"""

print("\n" + "="*70)
print("CONSISTENCY CHECKS")
print("="*70)

# --- 1. Shape / ordering -----------------------------------------------------
assert expression.shape[0] == len(unique_elems), \
    "Row count of expression does not match unique_elems."
assert expression.shape[1] == len(rna_sample_names), \
    "Column count of expression does not match rna_sample_names."
assert not any(DNA_KEYWORD in s for s in rna_sample_names), \
    "pDNA sample leaked into rna_sample_names."
print("  [OK] Shapes and RNA column identity.")

# --- 2. Shuffled-control mask agreement --------------------------------------
# The validate pipeline uses  'shuffled' in id
# TDM_expression_v3.separate_test_shuffled_elements uses  id.endswith('_shuffled')
# These agree only if shuffled IDs are exactly <base>_shuffled_<bcIdx>.
mask_contains = np.array(['shuffled' in e for e in unique_elems])
mask_endswith = np.array([e.endswith('_shuffled') for e in unique_elems])

if not np.array_equal(mask_contains, mask_endswith):
    mismatched = [e for e, a, b in zip(unique_elems, mask_contains, mask_endswith)
                  if a != b]
    raise AssertionError(
        "Shuffled-control mask disagreement between the validate pipeline "
        "('shuffled' in id) and TDM_expression_v3 (id.endswith('_shuffled')). "
        f"{len(mismatched)} mismatching IDs, first 5: {mismatched[:5]}"
    )
print(f"  [OK] Shuffled mask agreement — {int(mask_contains.sum())} shuffled controls.")

if mask_contains.sum() == 0:
    raise AssertionError(
        "No shuffled controls survived filtering. "
        "normalize_test_to_shuffled_by_condition() downstream will fail."
    )

# --- 3. Element-ID / barcode reconciliation ----------------------------------
n_bc_per_elem = pd.Series(element_bases).value_counts()
print(f"  [OK] Barcodes per element — min {n_bc_per_elem.min()}, "
      f"median {int(n_bc_per_elem.median())}, max {n_bc_per_elem.max()}")

# --- 4. Fully-NaN element-conditions -----------------------------------------
all_nan_rows = int(np.isnan(expression).all(axis=1).sum())
print(f"  [INFO] Elements with all-NaN expression: {all_nan_rows}")


# =============================================================================
#%% CELL 8 — HANDOFF TO completeWorkflow
# =============================================================================
"""
Bind the merged-pipeline outputs to the names the downstream workflow expects.

IMPORTANT: the shuffled normalisation is NOT applied here.  The workflow
performs it itself via tmpExp.normalize_test_to_shuffled_by_condition(),
which requires elementExp/collapsedID to still contain the shuffled controls.

PASTE completeWorkflow_v8_2.py lines 319 → EOF DIRECTLY BELOW THIS CELL,
starting with the line:  # Add the motif-based subsetting:
"""

print("\n" + "="*70)
print("HANDOFF TO completeWorkflow")
print("="*70)

# Element-level expression matrix (elements × RNA samples), shuffled INCLUDED
elementExp  = expression
collapsedID = list(unique_elems)

# Sample bookkeeping: from here on, dataList is RNA-only.
# (Do NOT re-run the `[x for x in tmp.dataList if 'DNA' not in x]` filter.)
tmp.dataList = list(rna_sample_names)

# Barcode-level RNA CPM, retained for post-hoc diagnostics
tmpExp.cpm_val = rna_cpm_per_bc

# Condition labels, first-occurrence order
conditions = unique_no_sort([x.split('_')[0] for x in tmp.dataList])

print(f"  elementExp   : {elementExp.shape}  (elements × RNA samples)")
print(f"  collapsedID  : {len(collapsedID)} element IDs")
print(f"  tmp.dataList : {len(tmp.dataList)} RNA samples → {tmp.dataList}")
print(f"  conditions   : {list(conditions)}")
print(f"  tmpExp.cpm_val: {tmpExp.cpm_val.shape}  (barcodes × RNA samples)")
print(f"  samples      : {len(samples)} entries (pDNA included)")

# Optional: regenerate shuffledElements.txt from the surviving barcode set
# (was completeWorkflow_v8_2.py lines 262–272)
# shuffledIDs = [ '_'.join(ID[0].split('_')[:2]) for ID in tmp.dataIDs
#                 if 'shuffled' in ID[0] ]
# with open('shuffledElements.txt', 'w') as f:
#     for i in unique_no_sort(shuffledIDs):
#         f.write(i + '\n')

print("\n=== Merged preprocessing complete. "
      "Paste completeWorkflow_v8_2.py lines 319+ below. ===")


# =============================================================================
#%% ↓↓↓  PASTE completeWorkflow_v8_2.py LINES 319 → EOF BELOW THIS LINE  ↓↓↓
# =============================================================================
# The first pasted line should be:
#     # Add the motif-based subsetting:
# Add the motif-based subsetting:
motif_results = tmpExp.integrated_motif_analysis(
    elementExp,
    collapsedID, 
    tmp.dataList,  # All your sample names
    conditions,  # NEW parameter
    'Lib2_refseqs.txt',
    # ref_seqs_file='ref_seqs_w_controls.txt', # for miniLibs
    target_motif_counts=[0,1,2,3,4,5,6,7]
)
   
#%%
# Access the results:
if motif_results:
    motif_filtered_exp = motif_results['expression_data']      # Numpy array (elements x samples)
    motif_filtered_ids = motif_results['element_ids']          # List of element IDs  
    motif_info = motif_results['motif_info']                   # Dict with motif details
    exp_dataframe = motif_results['expression_dataframe']     # Pandas DataFrame for analysis

#%%
# use this block with TDM_expression_v3
conditions = unique_no_sort([x.split('_')[0] for x in tmp.dataList])

# STEP 1: Normalize motif-filtered test elements to shuffled controls
# This preserves replicate-level information for proper error calculation
print("\n" + "="*80)
print("STEP 1: NORMALIZING TEST ELEMENTS TO SHUFFLED CONTROLS")
print("="*80)

normalization_results = tmpExp.normalize_test_to_shuffled_by_condition(
    # filtered_expression,      # CORRECTED: Use filtered_expression (has shuffled controls)
    # filtered_ids,             # CORRECTED: Use filtered_ids (has shuffled control IDs)
    elementExp, # full library analysis
    collapsedID, # full library analysis
    tmp.dataList,
    conditions
)

# Extract normalized expression data
normalized_motif_exp = normalization_results['normalized_expression']
normalized_element_ids = normalization_results['test_element_ids']

# CRITICAL: Subset normalized data to match motif_filtered_ids
# normalized_element_ids contains all test elements from filtered_expression
# motif_filtered_ids contains only elements with specific motif counts
print(f"\n✓ Subsetting normalized data to match motif filtering:")
print(f"  Normalized elements (before subset): {len(normalized_element_ids)}")
print(f"  Motif-filtered elements (target): {len(motif_filtered_ids)}")

# Create set for faster lookup
motif_filtered_set = set(motif_filtered_ids)

# Find indices of normalized elements that are in motif_filtered_ids
normalized_to_motif_indices = []
final_element_ids = []

for i, norm_id in enumerate(normalized_element_ids):
    if norm_id in motif_filtered_set:
        normalized_to_motif_indices.append(i)
        final_element_ids.append(norm_id)

# Subset normalized expression to match motif filtering
normalized_motif_exp = normalized_motif_exp[normalized_to_motif_indices, :]
normalized_element_ids = final_element_ids

print(f"  Normalized elements (after subset): {len(normalized_element_ids)}")
print(f"  Elements excluded (no matching motif count): {len(normalization_results['test_element_ids']) - len(normalized_element_ids)}")

# Verify dimensions
print(f"\n✓ Normalization and subsetting complete:")
print(f"  Original motif_filtered_exp shape: {motif_filtered_exp.shape}")
print(f"  Normalized expression shape: {normalized_motif_exp.shape}")
print(f"  Match: {normalized_motif_exp.shape == motif_filtered_exp.shape}")
#%%
tmpExp.plot_normalized_test_shuffled_kde_by_condition(normalization_results, conditions)
#%%
# OPTIONAL: Still run the diagnostic test vs shuffled analysis for visualization
# This uses the filtered_expression (before motif filtering) for broader diagnostics
# TestVsShuf_results = tmpExp.analyze_test_shuffled_with_conditions(
#     filtered_expression,
#     filtered_ids, 
#     tmp.dataList,
#     conditions
# )

# or all elements using elementExp and collapsedID
TestVsShuf_results = tmpExp.analyze_test_shuffled_with_conditions(
    elementExp,
    collapsedID, 
    tmp.dataList,
    conditions
)

#%%
# STEP 2: Calculate mean expression and errors on NORMALIZED data
print("\n" + "="*80)
print("STEP 2: CALCULATING CONDITION AVERAGES AND ERRORS ON NORMALIZED DATA")
print("="*80)

# Calculate mean expression per condition using NORMALIZED data
meanNorm, conditionNames = tmpExp.average_replicates_by_condition(
    normalized_motif_exp, tmp.dataList, conditions)

# Calculate standard errors per condition using NORMALIZED data
meanNorm_check, semNorm, nReplicates = tmpExp.calculate_replicate_errors(
    normalized_motif_exp, tmp.dataList, conditions)

# Verify that both methods give same means (sanity check)
assert np.allclose(meanNorm, meanNorm_check, equal_nan=True), \
    "Mismatch between average_replicates and calculate_replicate_errors means!"
print("✓ Mean calculations verified - both methods agree")

# STEP 3: Verify element ID consistency between normalization and motif filtering
print("\n" + "="*80)
print("STEP 3: VERIFYING ELEMENT ID CONSISTENCY")
print("="*80)

# Check if normalized_element_ids match motif_filtered_ids (they should, since we normalized motif_filtered_exp)
id_match = set(normalized_element_ids) == set(motif_filtered_ids)
print(f"Element IDs match between normalization and motif filtering: {id_match}")

if not id_match:
    print("WARNING: Element ID mismatch detected!")
    print(f"  Normalized IDs: {len(normalized_element_ids)}")
    print(f"  Motif filtered IDs: {len(motif_filtered_ids)}")
    # Find differences
    only_in_norm = set(normalized_element_ids) - set(motif_filtered_ids)
    only_in_motif = set(motif_filtered_ids) - set(normalized_element_ids)
    if only_in_norm:
        print(f"  IDs only in normalized: {len(only_in_norm)}")
    if only_in_motif:
        print(f"  IDs only in motif_filtered: {len(only_in_motif)}")
else:
    print("✓ Element IDs are consistent")

# Use normalized_element_ids for downstream analysis
# (they should be identical to motif_filtered_ids, but normalized_element_ids is more explicit)
normMotifAnalysis = tmpExp.analyze_motif_condition_data(
    meanNorm, normalized_element_ids, motif_info, conditionNames)

# STEP 4: Diagnostic output for normalized data
print("\n" + "="*80)
print("STEP 4: NORMALIZATION DIAGNOSTICS")
print("="*80)

# Store error information as separate variables (not in the DataFrame)
# These will be passed directly to the trend analysis function
print(f"\nError metrics calculated:")
print(f"  semNorm shape: {semNorm.shape}")
print(f"  nReplicates shape: {nReplicates.shape}")
print(f"  Elements with errors: {np.sum(~np.isnan(semNorm))}")
print(f"  Mean SEM (excluding NaN): {np.nanmean(semNorm):.4f}")

# Verify normalization worked correctly
print(f"\nNormalized expression statistics:")
print(f"  meanNorm shape: {meanNorm.shape}")
print(f"  meanNorm range: [{np.nanmin(meanNorm):.4f}, {np.nanmax(meanNorm):.4f}]")
print(f"  meanNorm per condition:")
for i, cond in enumerate(conditionNames):
    cond_mean = np.nanmean(meanNorm[:, i])
    cond_std = np.nanstd(meanNorm[:, i])
    print(f"    {cond}: mean={cond_mean:.4f}, std={cond_std:.4f}")

print("\n✓ Step 1 Complete: Test elements normalized to shuffled controls with preserved replicates")
print("="*80)


#conditions = unique_no_sort([x.split('_')[0] for x in tmp.dataList])
# motifExp, motifIDs, motifInfo = tmpExp.subset_by_motif_count(
# 			normTestExp, TestVsShuf_results['all_test_ids'], 
#             'ref_seqs_w_controls.txt', target_motif_counts=[0, 1, 2, 3, 4, 5, 6, 7]) # for miniLibs
#             # 'ref_seqs_v4.txt', target_motif_counts=[0, 1, 2, 3, 4]) #target_motif_counts=[0, 4]) #target_motif_counts=[0, 1, 2, 3, 4, 5, 6])

# meanNorm, conditionNames = tmpExp.average_replicates_by_condition(
#     motifExp, tmp.dataList, conditions)



# normMotifAnalysis = tmpExp.analyze_motif_condition_data(meanNorm, motifIDs, motifInfo, conditionNames)
#%%
# BASIC MYT1L RESPONSE ANALYSIS -- runs on the same normalized matrix that
# WTexpDF is built from, before any Hill / TDM modelling.
# Kruskal-Wallis across the GFP-sorted bins only (RFP excluded), for the
# parental unperturbed motif-containing elements, with negative-control
# calibration.  Writes results/ and figures/ into basic_repsonse_analysis/.
# See basic_response_analysis.py and BASIC_RESPONSE_README.md.
import os, sys
_BRA_DIR = r'C:/Users/jdlab/Desktop/myt1l/lentiMPRA/sortSeq_all/2B11_Lib2/merged_counts'
if _BRA_DIR not in sys.path:
    sys.path.insert(0, _BRA_DIR)
from basic_response_analysis import run_basic_response_analysis

basicResp = run_basic_response_analysis(
    normalized_motif_exp,          # elements x replicate columns
    tmp.dataList,                  # column labels ('RFP_rep1', 'bin1-1_rep1', ...)
    normalized_element_ids,        # row labels
    ref_dir=_BRA_DIR,              # unperturbed_with_motif.txt etc.
    out_dir=_BRA_DIR,              # results/ and figures/ land here
    genotype='WT',
    hit_p_threshold=0.1,
    # The REAL shuffled controls, straight from this run (exact provenance).
    # NB: unperturbed_shuffled_controls.txt is NOT a control list -- it
    # contains the test elements themselves.
    shuffled_expression=normalization_results['normalized_shuffled_expression'],
    shuffled_ids=normalization_results['shuffled_ids'],
    # Optional: append the moment-matched Library 1 replicates.  OFF by
    # default -- Lib1 coverage runs 0% at 1 motif to 98% at 4 motifs, which
    # confounds the motif-dosage trend.  See BASIC_RESPONSE_README.md.
    # extra_replicate_csv=os.path.join(_BRA_DIR,
    #                                  'WT_Lib2_v9_plusLib1cal.csv'), #'WT_Lib2_v9_unperturbed_plusLib1cal.csv'),
    )

# basicResp['per_element']            per-element KW table (also written to CSV)
# basicResp['global']                 omnibus tests on the test set
# basicResp['global_controls']        the same tests on the control sets
# basicResp['responder_loci']         null-calibrated responsive parent loci
# basicResp['responder_loci_fdr_only'] BH-FDR-only parent loci
#%%
WTexpDF = pd.DataFrame(normalized_motif_exp, columns=tmp.dataList, index=normalized_element_ids)
# run next line if you want to export all expression values
# WTexpDF.to_csv('../dose_response/WT_Lib2_recount2.csv')
#%%
# ---------------------------------------------------------------------------
# RESPONSIVE-FAMILY SUBSET
# Keep every parental element whose UNCORRECTED Kruskal-Wallis p is below
# KW_P_THRESHOLD, together with every perturbation child generated from it
# (same base locus, id.split(';')[0]): the motif-subset elements and locus;0.
# Children come along regardless of their own p -- the perturbation series is
# the signal for Hill / TDM, so it must not be broken up.
#
# Deliberately UNCORRECTED and user-tunable: this is a recall filter feeding
# models that do the real discrimination via dose-response shape and
# hierarchical pooling, not a discovery threshold.  Run the scan first and pick
# a threshold that leaves enough families to fit.
# ---------------------------------------------------------------------------
from basic_response_analysis import (scan_p_thresholds,
                                     subset_responsive_families,
                                     NULL_POOL_SETS)

KW_P_THRESHOLD = 0.1      # <-- tune me (0.01 strict ... 0.30 permissive)
KW_P_COLUMN    = 'p'       # 'p' = asymptotic KW; 'p_perm' = exact permutation

# Pooled negative-control p-values, so the scan can report a CONTROL-CALIBRATED
# false-parent count.  The nominal thr x n count assumes a uniform null; the
# per-element null here is ~4x inflated, so the nominal figure is far too
# optimistic and should not be used to pick a threshold.
_ctrlP = pd.concat([basicResp['controls'][k] for k in NULL_POOL_SETS
                    if k in basicResp['controls']
                    and not basicResp['controls'][k].empty])
_ctrlP = _ctrlP.loc[_ctrlP['tested'], 'p']

thrScan = scan_p_thresholds(WTexpDF, basicResp['per_element'],
                            p_column=KW_P_COLUMN, control_p=_ctrlP)

respFam = subset_responsive_families(
    WTexpDF,                       # NOT basicResp['expression'] -- that one
                                   # also carries the _shuffled control rows
    basicResp['per_element'],
    p_threshold=KW_P_THRESHOLD,
    p_column=KW_P_COLUMN,
    out_dir=_BRA_DIR)              # writes results/responsive_families_*.csv

WTexpDF_responsive = respFam['expression']   # <-- feed this to Hill / TDM
# respFam['parents']   parental element IDs that passed
# respFam['loci']      their base loci
# respFam['manifest']  one row per family: parent id, p, q, motif count, size

# Same subset restricted to the unperturbed parents only, if a parents-only
# frame is wanted alongside the full families:
WTexpDF_responsive_parents = WTexpDF.loc[
    [i for i in respFam['parents'] if i in WTexpDF.index]]

WTexpDF_responsive.to_csv(
    f'../dose_response/WT_Lib2_v9_responsiveFamilies_p{KW_P_THRESHOLD:g}.csv')
unpert = np.loadtxt('unperturbed_with_motif.txt', dtype=object)
unpert_mod = [x[1:] for x in unpert]
WTexpDFunpert = pd.DataFrame(columns=tmp.dataList)#, index=unpert_mod)
for elem in unpert_mod:
    WTexpDFunpert = pd.concat([WTexpDFunpert, WTexpDF.loc[WTexpDF.index == elem,]])
# WTexpDFunpert.to_csv('../dose_response/WT_Lib2_bin1-1_sub_unperturbed.csv')
# WTexpDFunpert.to_csv('../dose_response/WT_Lib2_v9_newBC_unperturbed.csv')
# WTexpDF.to_csv('../dose_response/WT_Lib2_bin1-1_sub.csv')
# WTexpDF.to_csv('../dose_response/WT_Lib2_v9_newBC.csv')

#%%
unpert = np.loadtxt('unperturbed_with_motif.txt', dtype=object)
unpert_mod = [x[1:] for x in unpert]
WTexpDFunpert = pd.DataFrame(columns=tmp.dataList)#, index=unpert_mod)
for elem in unpert_mod:
    WTexpDFunpert = pd.concat([WTexpDFunpert, WTexpDF.loc[WTexpDF.index == elem,]])

WTexpDFunpert.to_csv('../dose_response/WT_Lib2_recount2_unperturbed.csv')
# WTexpDFunpert.to_csv('../dose_response/WT_Lib2_v9_unperturbed.csv')
# WTexpDF.to_csv('../dose_response/WT_Lib2_bin1-1_sub.csv')
# WTexpDF.to_csv('../dose_response/WT_Lib2_v9.csv')
#%%
# add shuffled and open chromatin elements to minimal Hill fitting data
Shuf_df = pd.DataFrame(
    normalization_results['normalized_shuffled_expression'],
    columns=tmp.dataList,
    index=normalization_results['shuffled_ids']
)
openChrom_names = np.loadtxt('openChrom_v3.txt', dtype=object)
openChrom_names_mod = [x[1:] for x in openChrom_names]
WTexpDFopenChrom = pd.DataFrame(columns=tmp.dataList)
for elem in openChrom_names_mod:
    WTexpDFopenChrom = pd.concat([WTexpDFopenChrom, WTexpDF.loc[WTexpDF.index == elem,]])
#%%
# bound but no MYT1L motif
unpertNoMotif = np.loadtxt('unperturbed_noMotif.txt', dtype=object)
unpertNoMotif_mod = [x[1:] for x in unpertNoMotif]
WTexpDFunpertNoMotif = pd.DataFrame(columns=tmp.dataList)#, index=unpert_mod)
for elem in unpertNoMotif_mod:
    WTexpDFunpertNoMotif = pd.concat([WTexpDFunpertNoMotif, WTexpDF.loc[WTexpDF.index == elem,]])
WTexpDFunpertNoMotif.to_csv('../dose_response/WT_Lib2_recount2_unperturbedNoMotif.csv')
# WTexpDFunpertNoMotif.to_csv('../dose_response/WT_Lib2_v9_unperturbedNoMotif.csv')

#%%
# generate Hill fitting data for each set individually and combined
# WTexpDFopenChrom.to_csv('../dose_response/openChrom_bin1-1_sub_minimalHill_data.csv')
# Shuf_df.to_csv('../dose_response/shuffled_bin1-1_sub_minimalHill_data.csv')
WTexpDFopenChrom.to_csv('../dose_response/openChrom_recount2_minimalHill_data.csv')
Shuf_df.to_csv('../dose_response/shuffled_recount2_minimalHill_data.csv')
openChrom_shuf_unpert = pd.concat([WTexpDFunpert, WTexpDFopenChrom, Shuf_df])
# openChrom_shuf_unpert.to_csv('../dose_response/openChrom_shuf_unpertopenChrom_shuf_unpert_bin1-1_sub_minimalHill_data.csv')
openChrom_shuf_unpert.to_csv('../dose_response/openChrom_shuf_unpert_recount2_minimalHill_data.csv')
#%%
from simplified_perturbation_figures_lib2_UpVsDown import run_simplified_analysis
results = run_simplified_analysis(
    csv_path='../dose_response/WT_Lib2_recount2.csv',
    motif_file='unperturbed_with_motif.txt',
    output_dir='./lib2_simplified_figures_recount2'
)
#%%
from perturbation_dose_response_lib2_UpVsDown import Lib2PerturbationAnalyzer
def example_single_genotype():
    """
    Minimal example showing how to run the analysis on one genotype CSV.

    Replace paths with your actual file locations.
    """
    analyzer = Lib2PerturbationAnalyzer(
        expression_csv_path='../dose_response/WT_Lib2_recount2.csv',
        unperturbed_motif_file='unperturbed_with_motif.txt',
        min_condition='RFP',
        max_condition='bin2-3'
    )

    # Option A: run everything in one call
    results = analyzer.run_full_analysis(output_dir='./outputs_recount2')

    # Option B: step by step with custom plots
    delta = analyzer.compute_dose_response_delta()
    stats = analyzer.test_perturbation_effect()
    paired, (stat, pval) = analyzer.test_within_family_pairing()
    dr = analyzer.compute_full_dose_response()

    fig = analyzer.plot_summary_panel(save_path='./outputs_recount2/summary.png')
    plt.show()

    return analyzer

example_single_genotype()
#%%
# from ExpressionTrendAnalysis_v2 import analyze_expression_trends, analyze_norm_motif_dose_response
# from ExpressionTrendAnalysis_v3 import analyze_norm_motif_dose_response

# dose_response_results = analyze_norm_motif_dose_response(
#     meanNorm,  # This should now have 9 columns
#     motifIDs, #TestVsShuf_results['all_test_ids'],
#     conditionNames,  # This should now match the 9 conditions
#     motifInfo,
#     baseline_condition='RFP',
#     normalize_to_baseline=True,
#     method='linear' # method='robust'
# )

#%%
# from binned_trend_analysis_wrapper import analyze_binned_sorting_trends, plot_binned_trend_analysis
# from binned_trend_analysis_wrapper_w_logistic_v3 import analyze_binned_sorting_trends, plot_binned_trend_analysis, plot_model_diagnostics
# from binned_trend_analysis_wrapper_w_logistic_v5 import analyze_binned_sorting_trends, plot_binned_trend_analysis, plot_model_diagnostics, plot_rsquared_vs_dose_response
# from binned_trend_analysis_wrapper_w_logistic_v6 import analyze_binned_sorting_trends, plot_binned_trend_analysis, plot_model_diagnostics, plot_rsquared_vs_dose_response
from binned_trend_analysis_wrapper_w_logistic_v7 import analyze_binned_sorting_trends, plot_binned_trend_analysis, plot_model_diagnostics, plot_rsquared_vs_dose_response
# from binned_trend_analysis_wrapper_w_logistic_v8 import analyze_binned_sorting_trends, plot_binned_trend_analysis, plot_model_diagnostics, plot_rsquared_vs_dose_response

# TO DO: add bin_values as function argument for using MYT1L protein levels from Jess
dose_response_results = analyze_binned_sorting_trends(
    norm_expression_array=normMotifAnalysis[conditionNames].values,
    element_ids=motif_filtered_ids,
    condition_names=conditionNames,
    motif_info=motif_info,
    method='linear',
    sem_array=semNorm, #[conditionNames].values,           # Optional
    #n_replicates_array=nReps[conditionNames].values,   # Optional
    classification_method='multi_criteria',
    r2_threshold=0.5,
    magnitude_threshold=0.25,
    use_adaptive_thresholds=True,
    bin_values=np.asarray(binProteinLevels), # from MYT1L Jess Western data; derivation below
        # binProteinLevels = [x-y for x,y in zip(meanData.MYT1L_mean, summary_stats.MYT1L_SEM)]
    dose_response_low_condition='RFP', # can specify for V8
    dose_response_high_condition='bin2-3'
)

# results = analyze_binned_sorting_trends(
#     normMotifAnalysis, motif_filtered_ids, conditions, motif_info,
#     method='both',
#     classification_method='multi_criteria',  # NEW
#     r2_threshold=0.5,           # Moderate fit quality
#     magnitude_threshold=0.25,    # ~1.19-fold change
#     use_adaptive_thresholds=False
# )

# for V5
# dose_response_results = analyze_binned_sorting_trends(
#     meanNorm,  
#     motif_filtered_ids,
#     conditionNames,  # ['bin1', 'bin2', 'bin3', 'bin4']
#     motif_info,
#     method='linear',
#     sem_array=semNorm,              # Pass the error array directly
#     n_replicates_array=nReplicates  # Pass the replicate counts directly
# )
# Generate visualizations
fig1 = plot_binned_trend_analysis(dose_response_results, plot_results=True)
fig2 = plot_model_diagnostics(dose_response_results)
# Generate new r-squared vs. dose response volcano plot
# fig3 = plot_rsquared_vs_dose_response(dose_response_results)
plt.show()
#%%
# add element type to dose_response_results['trend_dataframe']
openChrom = pd.read_csv('openChrom.txt', sep = '\t', names = ['elementID'])
openChrom['elementType'] = ['openChromatin']*len(openChrom)

unperturbed = pd.read_csv('unperturbed.txt', sep = '\t', names = ['elementID'])
unperturbed['elementType'] = ['unperturbed']*len(unperturbed)

# need openChrom first because drop_duplicates() keeps the first ocurrence
openChrom_unperturbed = pd.concat([openChrom, unperturbed]).drop_duplicates('elementID').reset_index()
del openChrom_unperturbed['index']

#need to add '>' to IDs
element_ids = [x[1:] for x in openChrom_unperturbed['elementID']]
openChrom_unperturbed['element_ids'] = element_ids
del openChrom_unperturbed['elementID']

dose_response_results['trend_dataframe'] = pd.merge(dose_response_results['trend_dataframe'], openChrom_unperturbed, on = 'element_ids', how = 'inner') #dose_response_results['trend_dataframe'].join(openChrom_unperturbed)
#%%
fig4 = plot_rsquared_vs_dose_response(dose_response_results)
#%%
from dose_response_enrichment_analysis import run_enrichment_analysis

enrichment_results = run_enrichment_analysis(
    dose_response_results,
    r2_threshold=0.5,
    effect_size_threshold=0.25#,
    # save_prefix='dose_response'
)

plt.show()
#%%
from dose_response_model_enrichment import run_model_preference_analysis
    
model_enrichment_results = run_model_preference_analysis(
    dose_response_results,
    r2_threshold=0.5,
    effect_size_threshold=0.25#,
    # save_prefix='dose_response_model'
)

plt.show()
#%%
from binned_trend_analysis_wrapper_w_logistic_v7 import plot_best_fits_by_model
fig_best_fits = plot_best_fits_by_model(dose_response_results, n_best=15)
if fig_best_fits is not None:
    plt.show()
#%%
from binned_trend_analysis_wrapper_w_logistic_v7 import plot_control_elements
# controls = ['>7xMotif;(1_17_40_56_72_95_111)', '>CFH;(29_204_255_279_503_559_589)', '>LRIG3;(1_27_42_368_578)']
# Use default controls
# fig_controls = plot_control_elements(dose_response_results)
# if fig_controls is not None:
#     plt.show()

# OR specify custom controls
my_controls = ['basalPromoter', '>7xMotif;(1_17_40_56_72_95_111)', '>CFH;(29_204_255_279_503_559_589)', '>LRIG3;(1_27_42_368_578)']
fig_controls = plot_control_elements(dose_response_results, control_ids=my_controls)
#%%
# the following functions use a dataframe generated from the collapsed element
# expression and ID arrays
elementExpDF = pd.DataFrame(normalized_motif_exp, columns = tmp.dataList, index = normalized_element_ids)
# save data frame if desired
# elementExpDF.to_csv('WT_elementExpDF.csv')

from perturbation_analysis import PerturbationAnalyzer
pertalyzer = PerturbationAnalyzer(elementExpDF)
# Calculate perturbation effects
results_df = pertalyzer.calculate_perturbation_effects()

# Print summary
pertalyzer.summarize_results()
# Create volcano plot for highest dose condition
print("\nGenerating volcano plot for bin2-3 condition...")
fig1 = pertalyzer.create_volcano_plot(
    condition='bin2-3',
    # save_path=None,
    max_labels=0
)

# Create comparison plot for all conditions
print("\nGenerating comparison plot for all conditions...")
fig2 = pertalyzer.create_condition_comparison_plot(
    # save_path=None
)
#%%
from comparative_analyzer import ComparativeAnalyzer

# Initialize analyzer
analyzer = ComparativeAnalyzer(
    wt_csv_path='WT_elementExpDF.csv',
    mutant_csv_path='G527R_elementExpDF.csv',
    # mutant_csv_path='H542R_elementExpDF.csv',
    # wt_csv_path='WT_elementExpDF_zscore.csv',
    # mutant_csv_path='H542R_elementExpDF_zscore.csv',
    expression_diff_threshold_q1=0.25,
    expression_diff_threshold_q2=0.15,
    pvalue_threshold=0.05
)

# Question 1: Unperturbed comparison
analyzer.compare_unperturbed_elements()

# Question 2: Perturbation sensitivity
analyzer.calculate_replicate_level_effects()
analyzer.compare_perturbation_sensitivity_paired()

# Hypothesis testing
analyzer.test_weakened_binding_hypothesis()

# Generate all visualizations
print("\n" + "="*80)
print("GENERATING VISUALIZATIONS")
print("="*80)

# analyzer.plot_unperturbed_volcano()
#     save_path='/mnt/user-data/outputs/unperturbed_volcano_7conditions.png'
# )

# analyzer.plot_perturbation_sensitivity_volcano()
#     save_path='/mnt/user-data/outputs/perturbation_sensitivity_volcano.png'
# )

# analyzer.plot_wt_vs_mutant_scatter()
#     save_path='/mnt/user-data/outputs/perturbation_scatter_wt_vs_mutant.png'
# )

# analyzer.plot_stratified_by_motif_count()
#     save_path='/mnt/user-data/outputs/perturbation_by_motif_count.png'
# )

# # Export results
# analyzer.export_all_results()

#%%
# from comparative_analyzer_lmm import ComparativeAnalyzerLMM

# # Initialize
# lmm_analyzer = ComparativeAnalyzerLMM(
#     wt_csv_path='../WT_elementExpDF.csv',
#     mutant_csv_path='../../H542R_Lib1/H542R_elementExpDF.csv'
# )

# # Run LMM for highest dose
# lmm_results = lmm_analyzer.compare_perturbation_sensitivity_lmm(
#     condition='bin2-3',
#     verbose=False
# )

# # Export
# # lmm_analyzer.export_lmm_results('lmm_results.csv')
# #%%
# # Fit separate LMM for each condition
# results = lmm_analyzer.compare_perturbation_sensitivity_lmm(
#     condition=None,
#     fit_all_conditions=True,
#     verbose=False  # Less verbose for multiple fits
# )

# # Group by condition
# for cond in results['condition'].unique():
#     cond_data = results[results['condition'] == cond]
#     print(f"{cond}: {cond_data['significant_lmm'].sum()} significant")
#%%
from comparative_analyzer_lmm_v2 import ComparativeAnalyzerLMM
from lmm_volcano_plot_v2 import lmm_volcano_dual, lmm_volcano_single, lmm_dose_response_plot

# Initialize LMM analyzer
lmm_analyzer = ComparativeAnalyzerLMM(
    # wt_csv_path='WT_elementExpDF.csv',
    # mutant_csv_path='G527R_elementExpDF.csv',
    # mutant_csv_path='H542R_elementExpDF.csv',
    mutant_csv_path='G527R_elementExpDF_zscore.csv',
    wt_csv_path='WT_elementExpDF_zscore.csv',
    # mutant_csv_path='H542R_elementExpDF_zscore.csv',
    expression_diff_threshold_q1=0.25,
    expression_diff_threshold_q2=0.15,
    pvalue_threshold=0.05
)
#%%
# ============================================================================
# PERTURBATION SENSITIVITY ANALYSIS
# ============================================================================

# Option 1: Three-way interaction model (RECOMMENDED)
# Tests: Does H542R weakening effect vary with MYT1L dose?
perturbed_results = lmm_analyzer.compare_perturbation_sensitivity_lmm(
    condition=None,
    fit_all_conditions=False,
    model_type='three_way',
    verbose=True
)

# Interpret three-way results
if perturbed_results is not None and len(perturbed_results) > 0:
    summary = lmm_analyzer.interpret_three_way_results()
#%%
# Option 2: Per-condition analysis (for dose-response plots)
# Fits separate LMM for each condition - useful for visualizing dose effects
perturbed_by_condition = lmm_analyzer.compare_perturbation_sensitivity_lmm(
    condition=None,
    fit_all_conditions=True,
    verbose=False
)
#%%
# ============================================================================
# UNPERTURBED BASELINE ANALYSIS
# ============================================================================

# Compare unperturbed elements across all conditions
unperturbed_results = lmm_analyzer.compare_unperturbed_expression_lmm(
    condition=None,
    fit_all_conditions=True,
    verbose=False
)
#%%
# ============================================================================
# VISUALIZATIONS
# ============================================================================

# 1. Dual volcano plot (perturbation + unperturbed)
fig, (ax1, ax2) = lmm_volcano_dual(
    perturbed_df=perturbed_results,
    unperturbed_df=unperturbed_results #,
    # save_path='/mnt/user-data/outputs/lmm_volcano_dual.png'
)
#%%
# 2. Single perturbation volcano
fig_pert, ax_pert = lmm_volcano_single(
    results_df=perturbed_results,
    analysis_type='perturbed' #,
    # save_path='/mnt/user-data/outputs/lmm_volcano_perturbed.png'
)
#%%
# 3. Single unperturbed volcano
fig_unpert, ax_unpert = lmm_volcano_single(
    results_df=unperturbed_results,
    analysis_type='unperturbed',
    effect_threshold=0.25 #,
    # save_path='/mnt/user-data/outputs/lmm_volcano_unperturbed.png'
)
#%%
# 4. Dose-response patterns for top hits
fig_dose, axes_dose = lmm_dose_response_plot(
    perturbed_df=perturbed_by_condition,
    unperturbed_df=unperturbed_results,
    top_n=12 #,
    # save_path='/mnt/user-data/outputs/lmm_dose_response.png'
)

#%%
from lmm_volcano_plot import lmmVolcano

lmmVolcano(perturbed_results)

#%%
# Check if LMM gives different conclusions
from comparative_analyzer import ComparativeAnalyzer

# Run both approaches
standard = ComparativeAnalyzer(
    wt_csv_path='../../2B11_Lib1/merged_counts/WT_elementExpDF.csv',
    mutant_csv_path='H542R_elementExpDF.csv'
)
paired_results = standard.compare_perturbation_sensitivity_paired()

# lmm_analyzer = ComparativeAnalyzerLMM(...)  
# lmm_results = lmm_analyzer.compare_perturbation_sensitivity_lmm(
#     condition=None, # condition='bin2-3'
#     fit_all_conditions=False,
#     verbose=True
# )
# lmm_results = results

# Compare
comparison = lmm_analyzer.compare_lmm_vs_paired_ttest(paired_results)

#%%
comparisons = TDM_expression_v3.comparisons()

def run_open_chromatin_analysis(separated_results=None, motif_info=None, conditions_to_compare=None, 
                                 normalized_exp_data=None, normalized_element_ids=None, sample_names=None):
    """
    Convenience function to run the complete open chromatin analysis.
    Can use either raw separated_results OR normalized expression data.
    
    Parameters:
    - separated_results: from analyze_test_shuffled_with_conditions() (original method)
    - motif_info: from integrated_motif_analysis() 
    - conditions_to_compare: list of experimental conditions
    
    NEW PARAMETERS for normalized data (normalized to shuffled):
    - normalized_exp_data: pre-normalized expression matrix (elements x samples) 
    - normalized_element_ids: list of element IDs corresponding to normalized_exp_data
    - sample_names: list of sample names corresponding to normalized_exp_data columns
    """
    
    print("Running open chromatin vs other 0-motif analysis...")
    
    # Determine which data source to use
    if normalized_exp_data is not None and normalized_element_ids is not None and sample_names is not None:
        print("Using provided normalized expression data...")
        
        # Create a modified separated_results-like structure for the analysis
        modified_separated_results = {
            'all_test_expression': normalized_exp_data,
            'all_test_ids': normalized_element_ids,
            'sample_names': sample_names
        }
        
        results = comparisons.analyze_open_chromatin_vs_other_zero_motifs(
            separated_results=modified_separated_results,
            motif_info=motif_info,
            open_chrom_file='../../openChrom.txt',
            conditions_to_compare=conditions_to_compare
        )
        
    elif separated_results is not None:
        print("Using raw separated_results data...")
        
        results = comparisons.analyze_open_chromatin_vs_other_zero_motifs(
            separated_results=separated_results,
            motif_info=motif_info,
            open_chrom_file='../../openChrom.txt',
            conditions_to_compare=conditions_to_compare
        )
        
    else:
        raise ValueError("Must provide either separated_results OR (normalized_exp_data + normalized_element_ids + sample_names)")
    
    if results:
        print(f"\n=== ANALYSIS COMPLETE ===")
        print(f"Successfully categorized {results['matching_summary']['total_zero_motif']} zero-motif elements:")
        print(f"  - Open chromatin regions: {results['matching_summary']['open_chromatin_matched']}")
        print(f"  - Other 0-motif sequences: {results['matching_summary']['other_zero_motif']}")
        
        if results['matching_summary']['open_chromatin_matched'] == 0:
            print("\nRecommendation: Check ID format matching between your data and openChrom.txt")
        
        # Print additional info about data source
        if normalized_exp_data is not None:
            print(f"\nUsed normalized expression data (shape: {normalized_exp_data.shape})")
        else:
            print(f"\nUsed raw expression data from separated_results")
    
    return results


# Alternative approach: Create a completely separate function for normalized data
def run_open_chromatin_analysis_normalized(normalized_exp_data, normalized_element_ids, 
                                         sample_names, motif_info, conditions_to_compare, 
                                         open_chrom_file='../../openChrom.txt'):
    """
    Specialized function for running open chromatin analysis with pre-normalized expression data.
    
    Parameters:
    - normalized_exp_data: expression matrix (elements x samples) normalized to shuffled controls
    - normalized_element_ids: list of element IDs corresponding to rows of normalized_exp_data
    - sample_names: list of sample names corresponding to columns of normalized_exp_data
    - motif_info: motif information dictionary from integrated_motif_analysis()
    - conditions_to_compare: list of experimental conditions
    - open_chrom_file: path to open chromatin regions file
    """
    
    print("Running open chromatin analysis with normalized expression data...")
    print(f"Input data shape: {normalized_exp_data.shape}")
    print(f"Number of element IDs: {len(normalized_element_ids)}")
    print(f"Number of samples: {len(sample_names)}")
    
    # Create a structure compatible with analyze_open_chromatin_vs_other_zero_motifs
    pseudo_separated_results = {
        'all_test_expression': normalized_exp_data,
        'all_test_ids': normalized_element_ids,
        'sample_names': sample_names
    }
    
    results = comparisons.analyze_open_chromatin_vs_other_zero_motifs(
        separated_results=pseudo_separated_results,
        motif_info=motif_info,
        open_chrom_file=open_chrom_file,
        conditions_to_compare=conditions_to_compare
    )
    
    if results:
        print(f"\n=== NORMALIZED DATA ANALYSIS COMPLETE ===")
        print(f"Successfully categorized {results['matching_summary']['total_zero_motif']} zero-motif elements:")
        print(f"  - Open chromatin regions: {results['matching_summary']['open_chromatin_matched']}")
        print(f"  - Other 0-motif sequences: {results['matching_summary']['other_zero_motif']}")
        
        if results['matching_summary']['open_chromatin_matched'] == 0:
            print("\nRecommendation: Check ID format matching between your data and openChrom.txt")
    
    return results


#%%
# call function in previous block
open_chrom_results = run_open_chromatin_analysis_normalized(
    normalized_exp_data=normalization_results['normalized_expression'],
    # normalized_exp_data=normMotifAnalysis[conditionNames].values, #norm_expression_array,
    normalized_element_ids=motif_filtered_ids, #TestVsShuf_results['all_test_ids'], 
    sample_names=tmp.dataList,
    motif_info=motif_results['motif_info'],
    conditions_to_compare=conditions,
    open_chrom_file='openChrom.txt'
)
#%%
from simple_open_chrom_viz import (
    run_simple_visualization,
    plot_simple_open_chrom_comparison,
    plot_simple_open_chrom_vs_shuffled,
    print_comparison_summary
)

visualization_results = run_simple_visualization(
    normalization_results, # TestVsShuf_results, 
    open_chrom_results, 
    conditions
)
plt.show()
#%%
'''
Single TF (validated model call)
'''
'''import time
start = time.time()
from Integration_Cython_Cache import integrate_cython_cache

results = integrate_cython_cache(
    elementExp, collapsedID, tmp.dataList, TestVsShuf_results,
    lambda_tf_pol=0.1
)
print(f'Elapsed Time: {(time.time()-start)/60} minutes')
subset_params, subset_result, subset_expression, subset_ids, motifTypeDict, ref_seqs_mod, tdm_cres, baseline_data, ConsensusScore, tbpAnnotation = results
#%%
from plot_predictions import analyze_model_results

predicted_data = analyze_model_results(
    subset_params, subset_result, tdm_cres, subset_expression, 
    subset_ids, conditions, baseline_data, ConsensusScore, tbpAnnotation
)
'''    
#%%
#os.chdir('../refactored2')
# os.chdir('refactored2')
#%%
from TDMmodel_MultiTF import TDMmodel_MultiTF
from TDMfit_MultiTF import TDMfit_MultiTF
#from TDMfit_MultiTF_cython import TDMfit_MultiTF_cython
from baseline_calculation import calculate_tbp_stratified_baseline
import TFannotateMethods_v2 as TFannotateMethods_v2

#%%
"""
STEP 1: Parse HOMER motifs
---------------------------
"""
def parse_homer_motifs(filter_zf):
    from MyWorkFlow_HOMERparser import HOMERMotifParser
    
    # Initialize parser
    parser = HOMERMotifParser(
        motif_directory='HOMER_motifs',  # Your subdirectory
        filter_zf=filter_zf,                   # Only zinc fingers
        qval_threshold=0.05               # FDR < 0.05
        # 1.0 disables the hard q-value gate; composite ranking selects TFs
        # downstream. Lower this (e.g. 0.2) only if you want a pre-filter.
    )
    
    # Parse all motifs
    homer_motifs = parser.parse_all_motifs()
    
    # Get top 5 most abundant
    top_tfs = parser.get_top_motifs(n=10, sort_by='target_count')
    
    # Export summary
    if filter_zf:
        parser.export_summary('ZF_homer_motif_summary.csv')
    else:
        parser.export_summary('all_homer_motif_summary.csv')
    
    return parser, homer_motifs, top_tfs


def annotate_sequences(homer_motifs, top_tfs, metadata_df,
                       min_element_coverage=50):
    from MyWorkFlow_MultiTFannotate import MultiTFAnnotate
    
    # Initialize annotator
    annotator = MultiTFAnnotate(
        metadata=metadata_df,        # Your sequence metadata
        homer_motifs_dict=homer_motifs,
        # selected_tfs=[]
        # selected_tfs=['Sp2']
        selected_tfs=top_tfs
    )
    
    # Annotate with adaptive thresholding
    annotations, filtered_tfs = annotator.annotate_all_tfs(
        absolute_threshold=9.0,
        percentile_threshold=80,
        min_element_coverage=min_element_coverage
    )
    
    # Get summary statistics
    summary = annotator.get_annotation_summary()
    print(summary)
    
    # Export annotations
    annotator.export_annotations('multi_tf_annotations.tsv')
    
    return annotator, annotations, filtered_tfs

from MyWorkFlow_JASPARCentriMoParser import JASPARCentriMoParser

def parse_centrimo_motifs(
    centrimo_tsv,
    meme_database,
    evalue_threshold=1e-3,
    qval_threshold=0.05,
    filter_zf=False,
    db_index_filter=None,
    n_top=10,
    sort_by='target_count',
    summary_csv='centrimo_motif_summary.csv',
    homer_output_dir=None,
    jaspar_metadata_tsv=None,       # NEW: path to JASPAR metadata TSV
):
    """
    Parse CentriMo enrichment results + JASPAR MEME database.

    Drop-in companion to parse_homer_motifs().  Returns the same three objects
    so the rest of the workflow (annotate_sequences, build_type_mapping_and_tf_families,
    prepare_cre_data, …) requires zero changes.

    Parameters
    ----------
    centrimo_tsv : str
        Path to CentriMo output TSV file.
    meme_database : str
        Path to JASPAR MEME database (.meme file).
    evalue_threshold : float
        CentriMo E-value cutoff (default 1e-3).
    qval_threshold : float
        Adjusted p-value cutoff — mirrors qval_threshold in HOMERMotifParser (default 0.05).
    filter_zf : bool
        Apply zinc-finger name heuristic filter (default False).
    db_index_filter : list[int] or None
        Restrict to specific CentriMo db_index columns, e.g. [2] for JASPAR only.
        None = all databases in the CentriMo results.
    n_top : int
        Number of top TFs to return (mirrors n=10 in parse_homer_motifs).
    sort_by : str
        Ranking criterion: 'target_count', 'enrichment_ratio', or 'qvalue'.
    summary_csv : str
        Path for the summary CSV (mirrors parser.export_summary() in parse_homer_motifs).
    homer_output_dir : str or None
        If provided, also write HOMER-compatible .motif files to this directory.
        These can later be read by the original HOMERMotifParser.

    Returns
    -------
    parser : JASPARCentriMoParser
    centrimo_motifs : dict
        {tf_name: {pssm, pwm, qvalue, …}}  — same structure as homer_motifs
    top_tfs : list of str
        Top N TF names by sort_by criterion — same type as homer top_tfs
    """
    parser = JASPARCentriMoParser(
        centrimo_tsv=centrimo_tsv,
        meme_database=meme_database,
        evalue_threshold=evalue_threshold,
        qval_threshold=qval_threshold,
        filter_zf=filter_zf,
        db_index_filter=db_index_filter,
        jaspar_metadata_tsv=jaspar_metadata_tsv,   # NEW
    )

    centrimo_motifs = parser.parse_all_motifs()
    top_tfs         = parser.get_top_motifs(n=n_top, sort_by=sort_by)

    parser.export_summary(summary_csv)

    if homer_output_dir is not None:
        parser.write_homer_motif_files(homer_output_dir)

    return parser, centrimo_motifs, top_tfs

def merge_with_myt1l(annotator, myt1l_annotations):
    """
    Merge HOMER annotations with MYT1L annotations.
    
    Parameters
    ----------
    annotator : MultiTFAnnotate
        The annotator object
    myt1l_annotations : dict
        {element_id: [(pos, type, score), ...]}
    
    Returns
    -------
    dict
        Combined annotations
    """
    combined_annotations = annotator.merge_with_myt1l_annotations(
        myt1l_annotations
    )
    
    return combined_annotations


# def prepare_myt1l_annotations_for_integration(motif_count_refs, motifTypeDict):
#     """
#     Convert motif_count_refs to format expected by MultiTFAnnotate merger.
    
#     Parameters
#     ----------
#     motif_count_refs : dict
#         From TDMmodel_v2.generate_ref_seqs_mod_from_motif_types
#     motifTypeDict : dict
#         Motif type dictionary with scores
    
#     Returns
#     -------
#     dict
#         {element_id: [(pos, type, score), ...]}
#     """
#     myt1l_annotations = {}
    
#     # Create reverse lookup: motif_seq -> (type, score)
#     motif_to_type = {}
#     # Use dynamic range derived from the passed motifTypeDict
#     for type_idx in range(len(motifTypeDict)):
#         type_key = f'type{type_idx}'
#         avg_score = motifTypeDict[type_key]['score']
#         for motif_seq in motifTypeDict[type_key]['motif']:
#             motif_to_type[motif_seq] = (type_idx, avg_score)

    
#     # Convert each element's annotations
#     for element_id, (motif_list, seq) in motif_count_refs.items():
#         annotations = []
#         for pos, motif_seq in motif_list:
#             if motif_seq in motif_to_type:
#                 motif_type, score = motif_to_type[motif_seq]
#                 annotations.append((pos, motif_type, score))
        
#         myt1l_annotations[element_id] = annotations
    
#     return myt1l_annotations
def prepare_myt1l_annotations_for_integration(motif_count_refs, motifTypeDict):
    """
    Convert motif_count_refs to format expected by MultiTFAnnotate merger.

    Handles two formats for the ``motif_count_refs`` values:
    * **Legacy (free-search)**: ``[(pos, motif_seq_str), ...]`` — type inferred
      by reverse-lookup of the sequence string in motifTypeDict.
    * **Position-constrained**: ``[(pos, type_idx_int), ...]`` — type is already
      an integer index; the score is read directly from motifTypeDict.

    Parameters
    ----------
    motif_count_refs : dict
        {element_id: [(pos, motif_seq_or_type_idx), ...], seq}
        As produced by assignments_to_ref_seqs_mod or
        generate_ref_seqs_mod_from_motif_types.
    motifTypeDict : dict
        Motif type dictionary with scores.

    Returns
    -------
    dict
        {element_id: [(pos, type, score), ...]}
    """
    myt1l_annotations = {}

    # Build reverse lookup for legacy format: motif_seq -> (type_idx, score)
    motif_to_type = {}
    for type_idx in range(len(motifTypeDict)):
        type_key = f'type{type_idx}'
        avg_score = motifTypeDict[type_key]['score']
        for motif_seq in motifTypeDict[type_key]['motif']:
            motif_to_type[motif_seq] = (type_idx, avg_score)

    # Convert each element's annotations
    for element_id, (motif_list, seq) in motif_count_refs.items():
        annotations = []
        for pos, motif_or_type in motif_list:
            if isinstance(motif_or_type, (int, np.integer)):
                # Position-constrained format: type_idx is already known
                type_idx = int(motif_or_type)
                type_key = f'type{type_idx}'
                if type_key in motifTypeDict:
                    score = motifTypeDict[type_key]['score']
                    annotations.append((pos, type_idx, score))
                else:
                    print(f"WARNING: type_idx {type_idx} not in motifTypeDict for {element_id}")
            else:
                # Legacy format: motif_or_type is a sequence string
                if motif_or_type in motif_to_type:
                    motif_type, score = motif_to_type[motif_or_type]
                    annotations.append((pos, motif_type, score))

        myt1l_annotations[element_id] = annotations

    return myt1l_annotations


def build_type_mapping_and_tf_families(filtered_tfs):
    """
    Build type mapping and TF family list for multi-TF model.
    
    CRITICAL: This creates the mapping between string keys and numeric type codes,
    and creates the list of TF families for parameter structure.
    
    Parameters
    ----------
    filtered_tfs : list
        List of HOMER TF names
    
    Returns
    -------
    type_mapping : dict
        Maps TF strand keys to type codes
        Example: {'NFY_plus': 6, 'NFY_minus': 7, 'GATA1_plus': 8, ...}
    
    tf_families : list
        List of TF family names
        Example: ['MYT1L', 'NFY', 'GATA1']
    
    tf_family_to_type_map : dict
        Maps TF family name to list of type codes
        Example: {'MYT1L': [0,1,2,3,4,5], 'NFY': [6,7], ...}
    """
    type_mapping = {}
    
    current_type = 4
    # MYT1L is implicitly types 0-3, no need to add to type_mapping
    
    # HOMER TFs (2 per TF: plus and minus strands)
    for tf in sorted(filtered_tfs):
        type_mapping[f'{tf}_plus'] = current_type
        current_type += 1
        type_mapping[f'{tf}_minus'] = current_type
        current_type += 1
    
    # Build TF families list
    tf_families = ['MYT1L'] + sorted(filtered_tfs)
    
    # Build TF family to type map
    tf_family_to_type_map = {'MYT1L': list(range(4))}  # Types 0-3
    
    for tf in sorted(filtered_tfs):
        plus_type = type_mapping[f'{tf}_plus']
        minus_type = type_mapping[f'{tf}_minus']
        tf_family_to_type_map[tf] = [plus_type, minus_type]
    
    print(f"\nType mapping created:")
    print(f'  MYT1L: types 0-3 (implicit; 0=AAGTT, 1=AACTT, 2=ACGTT, 3=AACGT)')
    for tf in sorted(filtered_tfs):
        types = tf_family_to_type_map[tf]
        print(f"  {tf}: types {types[0]}-{types[1]}")
    
    print(f"\nTF families: {tf_families}")
    
    return type_mapping, tf_families, tf_family_to_type_map


def prepare_cre_data(combined_annotations, filtered_tfs, type_mapping):
    """
    Convert annotations to CRE format for modeling.
    
    Parameters
    ----------
    combined_annotations : dict
        {element_id: {tf_name: [(pos, score, strand), ...]}}
    filtered_tfs : list
        List of HOMER TF names
    type_mapping : dict
        Maps TF strand keys to type codes
    
    Returns
    -------
    cre_data : dict
        {element_id: {
            'positions': [pos1, pos2, ...],
            'types': [type1, type2, ...],
            'strands': [strand1, strand2, ...]
        }}
    """
    cre_data = {}
    
    for element_id, tf_dict in combined_annotations.items():
        positions = []
        types = []
        strands = []
        
        for tf_name, hits in tf_dict.items():
            for pos, score, strand in hits:
                # Determine type code
                if tf_name.startswith('MYT1L_type'):
                    # MYT1L motif - extract type index
                    type_idx = int(tf_name.split('type')[1])
                    type_code = type_idx
                else:
                    # HOMER TF
                    type_key = f'{tf_name}_{strand}'
                    type_code = type_mapping.get(type_key, -1)
                    if type_code == -1:
                        print(f"WARNING: Unknown type key {type_key}")
                        continue
                
                positions.append(pos)
                types.append(type_code)
                strands.append(strand)
        
        # Sort by position
        if positions:
            sorted_indices = np.argsort(positions)
            
            cre_data[element_id] = {
                'positions': [positions[i] for i in sorted_indices],
                'types': [types[i] for i in sorted_indices],
                'strands': [strands[i] for i in sorted_indices]
            }
    
    return cre_data

def rebuild_filtered_tfs(filtered_tfs_expanded, member_to_family_map):
    """Collapse expanded member TF names back to family labels."""
    result, seen = [], set()
    for tf_name in filtered_tfs_expanded:
        label = member_to_family_map.get(tf_name, tf_name)
        if label not in seen:
            result.append(label)
            seen.add(label)
    return result

def select_minimum_informative_tfs(
    annotations,
    filtered_tfs,
    priority_tfs=None,
    min_tfs=2,
    marginal_gain_threshold=10,
    verbose=True,
):
    """
    Greedily select the minimum subset of filtered_tfs that
    (a) contains at least min_tfs entries and
    (b) maximises the number of elements with >=2 non-MYT1L TF hits.

    Parameters
    ----------
    annotations : dict
        {element_id: {tf_name: [(pos, score, strand), ...]}}
        HOMER-only (no MYT1L_type* keys), family-labelled, overlap-filtered.
    filtered_tfs : list[str]
        TF names that passed annotate_all_tfs() coverage filter.
    priority_tfs : set[str] or None
        TF names to always include first (must be in filtered_tfs).
    min_tfs : int
        Minimum number of TFs to select (default 2).
    marginal_gain_threshold : int
        Stop adding TFs when marginal co-annotation gain < this (default 10).
    verbose : bool
        Print selection progress (default True).

    Returns
    -------
    list[str]  -- Selected TF names in selection order.
    """
    if not filtered_tfs:
        return []

    # Build binary coverage dict: {tf: set(element_ids)}
    coverage = {}
    for tf in filtered_tfs:
        covered = set()
        for eid, tf_dict in annotations.items():
            if tf in tf_dict and tf_dict[tf]:
                covered.add(eid)
        coverage[tf] = covered

    selected  = []
    remaining = list(filtered_tfs)

    # Seed priority TFs first (in coverage-descending order)
    if priority_tfs:
        for tf in sorted(
            [t for t in priority_tfs if t in remaining],
            key=lambda t: len(coverage.get(t, set())), reverse=True
        ):
            selected.append(tf)
            remaining.remove(tf)
            if verbose:
                print(f"  [priority] {tf}: {len(coverage[tf])} elements")

    # If no priority TFs seeded, pick TF with highest single-TF coverage
    if not selected:
        best = max(remaining, key=lambda t: len(coverage.get(t, set())))
        selected.append(best)
        remaining.remove(best)
        if verbose:
            print(f"  [seed] {best}: {len(coverage[best])} elements")

    # Greedy forward selection on marginal co-annotation gain
    while remaining:
        already_covered = set().union(*[coverage[t] for t in selected])
        gains = {
            cand: len(coverage[cand] & already_covered)
            for cand in remaining
        }
        best_cand = max(gains, key=gains.get)
        marginal  = gains[best_cand]
        if verbose:
            print(f"  [greedy] {best_cand}: marginal joint coverage = {marginal}")
        # Always add if below min_tfs; otherwise stop if gain too low
        if len(selected) >= min_tfs and marginal < marginal_gain_threshold:
            break
        selected.append(best_cand)
        remaining.remove(best_cand)

    # Diagnostic co-annotation summary
    if verbose:
        print(f"\n  --- Co-annotation summary for selected TFs ---")
        for i, t1 in enumerate(selected):
            for t2 in selected[i+1:]:
                joint = len(coverage[t1] & coverage[t2])
                print(f"    {t1} ∩ {t2}: {joint} elements")
        all_joint = set()
        for eid, tf_dict in annotations.items():
            hits = [t for t in selected if t in tf_dict and tf_dict[t]]
            if len(hits) >= 2:
                all_joint.add(eid)
        print(f"    Total elements with >=2 selected non-MYT1L TFs: {len(all_joint)}")
    return selected


MIN_COVERAGE_FLOOR = 5   # Module-level constant; Never go below this

def annotate_with_fallback(
    expanded_homer_motifs, expanded_top_tfs, metadata,
    homer_motifs, top_tfs, member_to_family_map,
    absolute_threshold=9.0, percentile_threshold=80,
    initial_min_coverage=50, min_tfs=2,
):
    """
    Run annotate_sequences + merge_family_annotations + rebuild_filtered_tfs
    with iterative coverage-threshold relaxation until >=min_tfs TFs are found.

    Returns
    -------
    annotator, annotations, filtered_tfs  (same types as before)
    """
    min_cov = initial_min_coverage
    while min_cov >= MIN_COVERAGE_FLOOR:
        annotator, annotations, filtered_tfs_exp = annotate_sequences(
            expanded_homer_motifs, expanded_top_tfs, metadata,
            min_element_coverage=min_cov,
        )
        annotations = merge_family_annotations(
            annotations, homer_motifs, top_tfs, overlap_window=5,
        )
        annotator.annotations = annotations
        ft = rebuild_filtered_tfs(filtered_tfs_exp, member_to_family_map)
        if len(ft) >= min_tfs:
            print(f"  Coverage threshold {min_cov} -> {len(ft)} TF(s): {ft}")
            return annotator, annotations, ft
        print(f"  Only {len(ft)} TF(s) at coverage={min_cov}; relaxing to {min_cov//2}...")
        min_cov = min_cov // 2
    # Last-resort: accept any TF with >=1 annotated element
    annotator, annotations, filtered_tfs_exp = annotate_sequences(
        expanded_homer_motifs, expanded_top_tfs, metadata,
        min_element_coverage=1,
    )
    annotations = merge_family_annotations(
        annotations, homer_motifs, top_tfs, overlap_window=5,
    )
    annotator.annotations = annotations
    ft = rebuild_filtered_tfs(filtered_tfs_exp, member_to_family_map)
    print(f"WARNING: Using last-resort min_element_coverage=1. {len(ft)} TFs.")
    return annotator, annotations, ft

# prune_low_coverage_tfs
"""
Post-hoc removal of low-coverage non-MYT1L TF annotations.

Motivation
----------
The min_element_coverage filter inside annotate_all_tfs() runs before
merge_with_myt1l() and filter_overlapping_homer_sites().  The overlap
filter can reduce a TF's element count substantially after the coverage
gate has already passed.  This function re-applies the coverage
constraint on the fully-assembled combined_annotations dict and removes
violating TFs, subject to a hard safety floor: no element may end up
with fewer than min_tfs_per_element non-MYT1L TF annotations.

Usage (insert in completeWorkflow after overlap filtering, before
build_type_mapping_and_tf_families)
----------------------------------------------------------------------
    from prune_low_coverage_tfs import prune_low_coverage_tfs

    combined_annotations, filtered_tfs = prune_low_coverage_tfs(
        combined_annotations,
        filtered_tfs,
        min_tf_coverage     = 50,
        min_tfs_per_element = 2,
        verbose             = True,
    )
----------------------------------------------------------------------
"""


def prune_low_coverage_tfs(
    combined_annotations,
    filtered_tfs,
    min_tf_coverage=50,
    min_tfs_per_element=2,
    verbose=True,
):
    """
    Remove non-MYT1L TFs that annotate fewer than min_tf_coverage elements,
    subject to the constraint that no element drops below min_tfs_per_element
    non-MYT1L annotations.

    Parameters
    ----------
    combined_annotations : dict
        {element_id: {tf_name: [(pos, score, strand), ...]}}
        Full merged annotation dict including MYT1L_type* keys.
    filtered_tfs : list of str
        Current list of non-MYT1L TF names entering the model.
    min_tf_coverage : int
        Minimum number of elements a TF must annotate to be retained (default 50).
    min_tfs_per_element : int
        Minimum non-MYT1L TF annotations that must remain per element (default 2).
    verbose : bool
        Print removal decisions.

    Returns
    -------
    pruned_annotations : dict
        combined_annotations with low-coverage TF keys removed.
    retained_tfs : list of str
        filtered_tfs with removed TFs excluded, in original order.
    """

    def _is_myt1l(tf_name):
        return tf_name.startswith('MYT1L_type')

    def _non_myt1l_count(tf_dict):
        """Number of non-MYT1L TF keys with at least one hit in tf_dict."""
        return sum(
            1 for tf, hits in tf_dict.items()
            if not _is_myt1l(tf) and hits
        )

    def _element_coverage(annotations, tf):
        """Number of elements where tf has at least one hit."""
        return sum(
            1 for tf_dict in annotations.values()
            if tf in tf_dict and tf_dict[tf]
        )

    # Work on a shallow copy of the outer dict; inner dicts copied on write.
    annotations = {eid: dict(tf_dict) for eid, tf_dict in combined_annotations.items()}
    retained    = list(filtered_tfs)
    removed     = []
    protected   = []   # low-coverage TFs that cannot be safely removed

    if verbose:
        print(f"\n[prune_low_coverage_tfs] "
              f"min_tf_coverage={min_tf_coverage}, "
              f"min_tfs_per_element={min_tfs_per_element}")

    # Iterate until no more removals are possible.  After each successful
    # removal, restart from scratch so coverage counts stay current.
    changed = True
    while changed:
        changed = False

        # Compute current element coverage for every retained TF.
        coverages = {tf: _element_coverage(annotations, tf) for tf in retained}

        # Sort ascending so the weakest TF is attempted first; if it cannot
        # be removed (protected by the floor constraint) we try the next one.
        low_tfs = sorted(
            [(tf, cov) for tf, cov in coverages.items() if cov < min_tf_coverage],
            key=lambda x: x[1],
        )

        if not low_tfs:
            break

        for tf_to_remove, cov in low_tfs:
            # Check whether removal would violate the floor for any element.
            safe = True
            for eid, tf_dict in annotations.items():
                if tf_to_remove in tf_dict and tf_dict[tf_to_remove]:
                    if _non_myt1l_count(tf_dict) - 1 < min_tfs_per_element:
                        safe = False
                        break

            if safe:
                # Remove TF from every element.
                for tf_dict in annotations.values():
                    tf_dict.pop(tf_to_remove, None)
                retained.remove(tf_to_remove)
                removed.append((tf_to_remove, cov))
                if verbose:
                    print(f"  removed  {tf_to_remove:<30s} ({cov} elements)")
                changed = True
                break   # restart with updated coverage counts
            else:
                # Protected — record once per pruning run, then move on.
                if tf_to_remove not in protected:
                    protected.append(tf_to_remove)
                    if verbose:
                        print(f"  PROTECTED {tf_to_remove:<29s} "
                              f"({cov} elements) — removal would violate "
                              f"min_tfs_per_element={min_tfs_per_element} "
                              f"for at least one element")

    # Summary
    if verbose:
        print(f"\n  TFs removed  : {len(removed)}")
        print(f"  TFs protected: {len(protected)}")
        print(f"  TFs retained : {len(retained)}")
        if protected:
            print(f"  Protected TFs (low coverage but cannot be safely removed):")
            for tf in protected:
                cov = _element_coverage(annotations, tf)
                print(f"    {tf}  ({cov} elements)")

    return annotations, retained
#%% modules for TDM data reload
import MyWorkFlow_MultiTFannotate
import MyWorkFlow_HOMERparser
from filter_overlapping_homer_sites import filter_overlapping_homer_sites
from MyWorkFlow_JASPARCentriMoParser import merge_family_annotations, collapse_tf_families
from HEK293_TF_filter import get_expressed_tfs
from TDMmodel_MultiTF import TDMmodel_MultiTF 
from perturbed_motif_integration import  (
# from perturbed_motif_integration_4types import  (
    _create_intact_motif_dict, 
    build_position_constrained_motif_assignments, 
    assignments_to_ref_seqs_mod
    )
import pickle
#%% =============================================================================
# MAIN MULTI-TF WORKFLOW
# =============================================================================

# define controls at a "module" level
controls = ['CFH', 'LRIG3', 'RARB', 'POU1F1', 'basal']

# PREREQUISITE: These objects should already exist from earlier in the workflow:
# - elementExp: expression matrix
# - collapsedID: element IDs
# - samples: sample names
# - conditions: condition labels
# - TestVsShuf_results: for baseline calculation

# 1. Load metadata
metadata = pd.read_csv('Lib2_refseqs.txt', sep='\t')
# metadata = pd.read_csv('ref_seqs_w_controls_v2.txt', sep='\t')
# metadata = pd.read_csv('ref_seqs_w_controls.txt', sep='\t')
pwm_file = 'myt1l_motif.txt'

# 2. Parse HOMER motifs
print("\nStep 1: Parsing HOMER motifs...")
parser_all, all_homer_motifs, all_top_tfs = parse_homer_motifs(False)
parser_zf, zf_homer_motifs, zf_top_tfs = parse_homer_motifs(True)

all_homer_motifs_filt = {}
all_top_tfs_filt = []
for TF in all_top_tfs:
    if 'SeqBias' in TF or 'SpliceDonor' in TF:
        pass
    else:
        all_homer_motifs_filt[TF] = all_homer_motifs[TF]
        all_top_tfs_filt.append(TF)

homer_motifs = zf_homer_motifs.copy()
top_tfs = zf_top_tfs.copy()
# preference zinc finger TFs and supplement with other highly enriched TFs (HOMER)
for k,v in all_homer_motifs_filt.items():
    if len(top_tfs) < 7: # I know there's 4 ZF TFs, add 3 more HOMER TFs
        homer_motifs[k] = v
        top_tfs.append(k)

# I am now skipping additional HOMER TF and using the up-/downregulated 
# motifs from centrimo comparison enrichment
# actually, I want to specifically include SP factors; see below

# parse CentriMo results
parser_centrimo_up, centrimo_motifs_up, centrimo_top_tfs_up = parse_centrimo_motifs(
    centrimo_tsv        = './centrimo/centrimo_up_enriched.tsv',
    meme_database       = './centrimo/JASPAR2024_CORE_non-redundant_v2.meme',
    qval_threshold      = 0.15,
    db_index_filter     = None,
    jaspar_metadata_tsv = './centrimo/ultimate_metadata_table_CORE_vertebrates.tsv',  # NEW
)


parser_centrimo_down, centrimo_motifs_down, centrimo_top_tfs_down = parse_centrimo_motifs(
    centrimo_tsv        = './centrimo/centrimo_down_enriched.tsv',
    meme_database       = './centrimo/JASPAR2024_CORE_non-redundant_v2.meme',
    qval_threshold      = 0.15,
    db_index_filter     = None,
    jaspar_metadata_tsv = './centrimo/ultimate_metadata_table_CORE_vertebrates.tsv',  # NEW
)

# Merge: CentriMo fills slots not already occupied by HOMER (or vice versa).
# Strategy below: start from HOMER set, then supplement with CentriMo.
# for tf_name, motif_data in centrimo_motifs_up.items():
#     # if tf_name not in homer_motifs and len(top_tfs) < 10: # add 3 up CentriMo TFs
#     if tf_name not in homer_motifs: # add all
#         homer_motifs[tf_name] = motif_data
#         top_tfs.append(tf_name)
# for tf_name, motif_data in centrimo_motifs_down.items():
#     # if tf_name not in homer_motifs and len(top_tfs) < 13: # add 3 down CentriMo TFs
#     if tf_name not in homer_motifs: # add all
#         homer_motifs[tf_name] = motif_data
#         top_tfs.append(tf_name)

# ---------------------------------------------------------------------------
# 3.  Composite-ranked TF selection
#
# Weights (tune to balance specificity vs. element coverage):
#   ENRICHMENT_WEIGHT: rewards TFs enriched well above background
#   COVERAGE_WEIGHT  : rewards TFs annotating many elements
#
# Start with higher COVERAGE_WEIGHT (0.6) because the primary complaint is
# that too few elements are annotated.  Shift toward ENRICHMENT_WEIGHT (0.6)
# once coverage is satisfactory and you want to tighten specificity.
# ---------------------------------------------------------------------------
ENRICHMENT_WEIGHT = 0.4 # v3 pickle uses 0.4
COVERAGE_WEIGHT   = 0.8
# N_ADDITIONAL_TFS caps the candidate pool fed into annotate_with_fallback.
# select_minimum_informative_tfs then reduces to the minimum co-annotating
# subset, so this should be LARGER than the desired final TF count.
# Set to len(all_candidate_pool) after collapse to pass all candidates.
# (Overwritten below once all_candidate_pool is known.)
N_ADDITIONAL_TFS  = 14   # placeholder; overridden below

# PRIORITY_TFS = {'Sp2', 'SP2', 'sp2'}   # always include if present
PRIORITY_TFS = {'Sp2', 'SP2', 'Sp5', 'MAZ', 'DLX1'}
# don't exclude anything if using the TF family collapse method
EXCLUDE_TFS = {}

# FIXED_TF_SET is defined inline immediately before the expansion block
# (search "FIXED_TF_SET pre-filter") to prevent stale-namespace issues
# when cells are re-run out of order in Spyder.

# 1. Define HPA file path
hpa_expression_file = 'RNAseq_DB/rna_hek293.tsv'

# 2. Filter all motif dicts by HEK293 expression
print("Filtering motifs by HEK293 expression...")
from HEK293_TF_filter import get_expressed_tfs

# v3 pickle uses ntpm_threshold=20.0
all_homer_motifs_filt,  homer_exp       = get_expressed_tfs(all_homer_motifs,     
                                                            hpa_expression_file, 
                                                            ntpm_threshold=15.0)
centrimo_motifs_up_filt,   cent_up_exp  = get_expressed_tfs(centrimo_motifs_up,   
                                                            hpa_expression_file, 
                                                            ntpm_threshold=15.0)
centrimo_motifs_down_filt, cent_down_exp= get_expressed_tfs(centrimo_motifs_down, 
                                                            hpa_expression_file, 
                                                            ntpm_threshold=15.0)

# 3. Consolidate all candidates into one pool; track CentriMo direction
#    (down dict written first so up can overwrite if a TF appears in both)
all_candidate_pool = {}      # {tf_name: motif_data}
centrimo_direction  = {}     # {tf_name: 'up' | 'down'}

for tf_name, data in centrimo_motifs_down_filt.items():
    if 'SeqBias' not in tf_name and 'SpliceDonor' not in tf_name:
        all_candidate_pool[tf_name] = data
        centrimo_direction[tf_name] = 'down'

for tf_name, data in centrimo_motifs_up_filt.items():
    if 'SeqBias' not in tf_name and 'SpliceDonor' not in tf_name:
        all_candidate_pool[tf_name] = data
        centrimo_direction[tf_name] = 'up'   # up overwrites if in both

# ZF/HOMER TFs added last; they will rank on their own enrichment/coverage
for tf_name, data in all_homer_motifs_filt.items():
    if 'SeqBias' not in tf_name and 'SpliceDonor' not in tf_name:
        if tf_name not in all_candidate_pool:
            all_candidate_pool[tf_name] = data

# ---------------------------------------------------------------------------
# NEW: Family collapsing
# ---------------------------------------------------------------------------
# TFs are grouped by their JASPAR tf_family annotation.  Groups of >= 2
# expression-filtered members with mean pairwise PWM similarity >= 0.70 are
# replaced by a single consensus family entry that aggregates:
#   enrichment_ratio = max across members  (best enrichment signal)
#   target_count     = sum across members  (total binding landscape)
#   qvalue           = min across members  (strongest significance)
# These aggregated stats enter the composite ranking formula unchanged.
# ---------------------------------------------------------------------------
from MyWorkFlow_JASPARCentriMoParser import collapse_tf_families

SIMILARITY_THRESHOLD  = 0.70   # minimum pairwise Pearson r to collapse
REQUIRE_ALL_SIMILAR   = False   # option (a): collapse largest similar subset

print('\nCollapsing TF families...')
all_candidate_pool, family_collapse_report, centrimo_direction = collapse_tf_families(
    candidate_pool       = all_candidate_pool,
    centrimo_direction   = centrimo_direction,
    similarity_threshold = SIMILARITY_THRESHOLD,
    require_all_similar  = REQUIRE_ALL_SIMILAR,
    min_family_size      = 2,
    skip_families        = {'Unknown', ''},
)
family_collapse_report.to_csv('family_collapse_report.csv', index=False)
print(f'  Family collapse report -> family_collapse_report.csv')
print(f'  Candidate pool after collapsing: {len(all_candidate_pool)} entries')

# Let the full expression-filtered, family-collapsed pool feed into
# annotate_with_fallback so that select_minimum_informative_tfs has a
# meaningful candidate space to optimize over.  The composite ranking
# below still orders candidates; select_minimum_informative_tfs uses
# marginal_gain_threshold as the only stopping criterion.
N_ADDITIONAL_TFS = len(all_candidate_pool)
print(f'  N_ADDITIONAL_TFS updated to full pool size: {N_ADDITIONAL_TFS}')

# Auto-exclude dually-enriched (mixed-direction) families.
# These are families where some members were CentriMo-up and others
# CentriMo-down, analogous to the per-TF dually-enriched exclusion.
# not sure if I really want to exclude based on this principle
# dual_enriched_families = {
#     fam for fam, direction in centrimo_direction.items()
#     if direction == 'both'
# }
# if dual_enriched_families:
#     print(f'\n  Auto-excluding dually-enriched families: {dual_enriched_families}')
#     EXCLUDE_TFS.update(dual_enriched_families)


# 4. Build a unified metadata DataFrame and compute composite scores
records = []
for tf_name, data in all_candidate_pool.items():
    records.append({
        'tf_name':          tf_name,
        'enrichment_ratio': data.get('enrichment_ratio', 1.0),
        'target_count':     data.get('target_count',     0.0),
        'qvalue':           data.get('qvalue',           1.0),
    })
candidate_df = pd.DataFrame(records)

candidate_df['_log_enrich']   = np.log1p(candidate_df['enrichment_ratio'].clip(lower=0))
candidate_df['_log_coverage'] = np.log1p(candidate_df['target_count'].clip(lower=0))
for col in ['_log_enrich', '_log_coverage']:
    rng = candidate_df[col].max() - candidate_df[col].min()
    candidate_df[col] = ((candidate_df[col] - candidate_df[col].min()) / rng
                         if rng > 0 else 0.0)
candidate_df['_composite'] = (ENRICHMENT_WEIGHT * candidate_df['_log_enrich'] +
                               COVERAGE_WEIGHT   * candidate_df['_log_coverage'])
candidate_df = candidate_df.sort_values('_composite', ascending=False)

print(f"\n{'TF':<22s} {'Enrichment':>11s} {'Sites':>8s} {'q-value':>10s} {'Composite':>10s}  Dir")
print("-" * 70)
for _, row in candidate_df.iterrows():
    d = centrimo_direction.get(row['tf_name'], 'homer')
    print(f"  {row['tf_name']:<20s}  {row['enrichment_ratio']:>9.2f}×  "
          f"{int(row['target_count']):>6d}  {row['qvalue']:>10.2e}  "
          f"{row['_composite']:>9.3f}  {d}")

# 5. Select final TF set: priority TFs first, then top composite
combined_tfs = []

# Priority first
for tf_name in candidate_df['tf_name']:
    if tf_name in PRIORITY_TFS and tf_name in all_candidate_pool:
        combined_tfs.append((tf_name, all_candidate_pool[tf_name]))

for _, row in candidate_df.iterrows():
    tf_name = row['tf_name']
    if len(combined_tfs) >= N_ADDITIONAL_TFS:
        break
    if tf_name in EXCLUDE_TFS:
        continue
    if tf_name in {t[0] for t in combined_tfs}:
        continue
    combined_tfs.append((tf_name, all_candidate_pool[tf_name]))

print(f"\nFinal {len(combined_tfs)} TFs selected:")
for i, (name, data) in enumerate(combined_tfs, 1):
    er = data.get('enrichment_ratio', float('nan'))
    tc = int(data.get('target_count', 0))
    qv = data.get('qvalue', float('nan'))
    d  = centrimo_direction.get(name, 'homer/zf')
    print(f"  {i:2d}. {name:<20s}  enrichment={er:.2f}×  sites={tc}  q={qv:.2e}  dir={d}")

# Rebuild motif sets for downstream
homer_motifs = {name: data for name, data in combined_tfs}
top_tfs      = [name for name, data in combined_tfs]

# Direction dict for asymmetric TF-Pol bounds
homer_tf_directions = {}
for tf_name in top_tfs:
    homer_tf_directions[tf_name] = centrimo_direction.get(tf_name, 'neutral')

# Rebuild final motif sets for downstream thermodynamic modeling
homer_motifs = {name: data for name, data in combined_tfs}
top_tfs = [name for name, data in combined_tfs]

# ---------------------------------------------------------------------------
# FIXED_TF_SET pre-filter — applied HERE, before expansion and annotation,
# so the candidate pool is bounded upstream.  Defined inline to avoid stale-
# namespace issues when cells are re-run out of order in Spyder.
# Set to None to re-enable greedy selection via select_minimum_informative_tfs.
# Labels taken from the fitted Step 0 stdout (homerCoopTSS_relaxedHOMER run).
# ---------------------------------------------------------------------------
# FIXED_TF_SET = None
# FIXED_TF_SET = [
#     'ARF4', 'DLX1', 'E2F', 'Elk1', 'FOS::JUN', 'FOSL1::JUND',
#     'HOXA10', 'HOXA9', 'HOXB3', 'HSF factors', 'Hand1::Tcf3', 'Hoxa13',
#     'JUN::JUNB', 'MAZ', 'NFY', 'NKX2-5', 'Nr1H2',
#     'RXR-related receptors (NR2)', 'SMAD factors', 'STAT3', 'Sp2',
#     'TBX1-related factors', 'TEAD4', 'ZNF768', 'xbp-1',
# ]
# FIXED_TF_SET = ['Sp2', 'MAZ', 'PATZ1', 'Three-zinc finger Kruppel-related', 'RBPJ', 
#   'NFATC3', 'NFIX', 'SMAD factors', 'HOX', 'NK', 'SWI5',
#   'FOX', 'RXR-related receptors (NR2)', 'Nr1H2', 'SOX-related factors',
#   'CAMTA2', 'GABPA', 'STAT factors', 'ZBED4', 'FOXJ2::ELF1', 'ZNF770', 'HIF1A',
#   'Ets-related', 'Elk1', 'TFAP2A', 'bHLH-ZIP', 'ELF1', 'Hand1::Tcf3', 'HES1',
#   'ZNF768', 'TEF-1-related factors', 'CREB-related factors', 'hsf-1', 'TFAP4',
#   'Lef1', 'ZNF766', 'Yy1', 'TBX1-related factors', 'NFY', 'Zfx', 'ZNF331'
# ]

# # remove ELK1 singleton
# FIXED_TF_SET = ['Sp2', 'MAZ', 'PATZ1', 'Three-zinc finger Kruppel-related', 'RBPJ', 
#   'NFATC3', 'NFIX', 'SMAD factors', 'HOX', 'NK', 'SWI5',
#   'FOX', 'RXR-related receptors (NR2)', 'Nr1H2', 'SOX-related factors',
#   'CAMTA2', 'GABPA', 'STAT factors', 'ZBED4', 'FOXJ2::ELF1', 'ZNF770', 'HIF1A',
#   'Ets-related', 'TFAP2A', 'bHLH-ZIP', 'ELF1', 'Hand1::Tcf3', 'HES1',
#   'ZNF768', 'TEF-1-related factors', 'CREB-related factors', 'hsf-1', 'TFAP4',
#   'Lef1', 'ZNF766', 'Yy1', 'TBX1-related factors', 'NFY', 'Zfx', 'ZNF331'
# ]
# remove ELF1 and ELK1 singletons and added CTCF
# ELF1 and ELK1 are collapsed in the Ets-related family
# removed SWI5 because it doesn't function as a TF in humans (yeast TF)
FIXED_TF_SET = ['CTCF', 'Sp2', 'MAZ', 'PATZ1', 'Three-zinc finger Kruppel-related', 'RBPJ', 
  'NFATC3', 'NFIX', 'SMAD factors', 'HOX', 'NK',
  'FOX', 'RXR-related receptors (NR2)', 'Nr1H2', 'SOX-related factors',
  'CAMTA2', 'GABPA', 'STAT factors', 'ZBED4', 'FOXJ2::ELF1', 'ZNF770', 'HIF1A',
  'Ets-related', 'TFAP2A', 'bHLH-ZIP', 'Hand1::Tcf3', 'HES1',
  'ZNF768', 'TEF-1-related factors', 'CREB-related factors', 'hsf-1', 'TFAP4',
  'Lef1', 'ZNF766', 'Yy1', 'TBX1-related factors', 'NFY', 'Zfx', 'ZNF331'
]

# for the 40 responsive unperturbed elements
# at least 

if FIXED_TF_SET is not None:
    _fixed = set(FIXED_TF_SET)
    top_tfs    = [tf for tf in top_tfs    if tf in _fixed]
    homer_motifs = {tf: homer_motifs[tf]  for tf in top_tfs if tf in homer_motifs}
    _dropped = _fixed - set(top_tfs)
    if _dropped:
        print(f"  WARNING: {len(_dropped)} FIXED_TF_SET label(s) not found in "
              f"combined_tfs and will be absent from the model: {sorted(_dropped)}")
    print(f"  FIXED_TF_SET pre-filter: {len(top_tfs)} TF labels retained.")

# 3. Annotate sequences with HOMER TFs
# Family entries are expanded to individual members so each member's
# PWM scores sequences independently.  After annotation the per-member
# hit lists are merged back under the family label with overlap removal.
print("\nStep 2: Annotating sequences with HOMER TFs (with fallback)...")

# -- 3a. Expand family entries into individual members --
expanded_homer_motifs = {}
expanded_top_tfs      = []
member_to_family_map  = {}   # {member_name: family_label}

for tf_label in top_tfs:
    data = homer_motifs.get(tf_label, {})
    if data.get('is_family', False):
        for member_name, member_data in data.get('member_motif_data', {}).items():
            expanded_homer_motifs[member_name] = member_data
            expanded_top_tfs.append(member_name)
            member_to_family_map[member_name] = tf_label
    else:
        expanded_homer_motifs[tf_label] = data
        expanded_top_tfs.append(tf_label)

print(f'  Expanded {len(top_tfs)} TF labels -> '
      f'{len(expanded_top_tfs)} members for annotation')

annotator, annotations, filtered_tfs = annotate_with_fallback(
    expanded_homer_motifs  = expanded_homer_motifs,
    expanded_top_tfs       = expanded_top_tfs,
    metadata               = metadata,
    homer_motifs           = homer_motifs,
    top_tfs                = top_tfs,
    member_to_family_map   = member_to_family_map,
    absolute_threshold     = 9.0,
    percentile_threshold   = 80,
    initial_min_coverage   = 50,
    min_tfs                = 2,
)


# ── TF selection: fixed set or greedy ──────────────────────────────
if FIXED_TF_SET is not None:
    # Honour the fixed list; only keep labels that actually passed
    # annotate_with_fallback (annotated >= min_element_coverage elements).
    filtered_tfs = [tf for tf in FIXED_TF_SET if tf in filtered_tfs]
    _missing = [tf for tf in FIXED_TF_SET if tf not in filtered_tfs]
    if _missing:
        print(f"  WARNING: {len(_missing)} fixed TF(s) absent from annotation "
              f"results and will be dropped: {_missing}")
    print(f"  FIXED_TF_SET applied: {len(filtered_tfs)} TFs retained.")
else:
    filtered_tfs = select_minimum_informative_tfs(
        annotations             = annotations,
        filtered_tfs            = filtered_tfs,
        priority_tfs            = PRIORITY_TFS,
        min_tfs                 = 2,
        marginal_gain_threshold = 50,
        verbose                 = True,
    )
# Hard guarantee
if len(filtered_tfs) < 2:
    raise RuntimeError(
        f"FATAL: Only {len(filtered_tfs)} TF(s) survived selection. "
        "Inspect annotation thresholds and HOMER/CentriMo inputs."
    )
print(f"Final model TFs ({len(filtered_tfs)}): {filtered_tfs}")

# ── Sync homer_motifs and top_tfs to the greedy-selected set ──────────────
# homer_motifs was built from all composite-ranked candidates (combined_tfs).
# After greedy selection reduces filtered_tfs, homer_motifs must be scoped to
# match so that the ACTB prior loop, pickle assembly, and any future code that
# indexes homer_motifs by TF label operates on a consistent set.
# The guard `if tf in homer_motifs` handles the edge case where annotation
# path divergence (family_members vs member_motif_data naming) produces a
# filtered_tfs label that was never inserted into homer_motifs.
homer_motifs = {
    tf: homer_motifs[tf]
    for tf in filtered_tfs
    if tf in homer_motifs
}
top_tfs = list(filtered_tfs)

_missing = [tf for tf in filtered_tfs if tf not in homer_motifs]
if _missing:
    print(f"  WARNING: {len(_missing)} selected TF(s) absent from homer_motifs "
          f"after sync: {_missing}")
    print(f"  These TFs will receive flat concentration prior bounds in the runner.")
    
# 4. Build MYT1L annotations
print("\nStep 3: Building MYT1L annotations...")
#from TDMmodel_v2 import TDMmodel
# motifTypeDict = TDMmodel.create_motif_type_dict_from_pwm(pwm_file)
# ref_seqs_mod, motif_count_refs = TDMmodel.generate_ref_seqs_mod_from_motif_types(
#     motifTypeDict, metadata
# )
# from TDMmodel_MultiTF import TDMmodel_MultiTF
# from perturbed_motif_integration import (
#     create_motif_type_dict_with_perturbations,
#     build_position_constrained_motif_assignments,
#     assignments_to_ref_seqs_mod
# )
# full library with perturbations
# motifTypeDict = create_motif_type_dict_with_perturbations(pwm_file, metadata)
# unperturbed elements only
# motifTypeDict = TDMmodel_MultiTF.create_motif_type_dict_from_pwm(pwm_file)

from TDMmodel_MultiTF import TDMmodel_MultiTF 
from perturbed_motif_integration import  (
    _create_intact_motif_dict, 
    build_position_constrained_motif_assignments, 
    assignments_to_ref_seqs_mod
    )
motifTypeDict = _create_intact_motif_dict(pwm_file)
# motifTypeDict = TDMmodel_MultiTF.create_motif_type_dict_from_pwm(pwm_file)
ref_seqs_mod, motif_count_refs = TDMmodel_MultiTF.generate_ref_seqs_mod_from_motif_types(
    motifTypeDict, metadata
)

# Use position-constrained assignment to ensure every offspring of a
# parent element retains the parent's full motif count (intact + perturbed
# sites all count towards cre_array length).  The free-search approach
# (generate_ref_seqs_mod_from_motif_types) misses perturbed sites when the
# flanking 7-mer wasn't observed in the training data, producing incorrect
# site counts for downstream subsetting.
# _assignments = build_position_constrained_motif_assignments(metadata, motifTypeDict)
# ref_seqs_mod, motif_count_refs = assignments_to_ref_seqs_mod(_assignments, motifTypeDict)

# 5. Prepare MYT1L annotations for integration
myt1l_annotations = prepare_myt1l_annotations_for_integration(
    motif_count_refs, motifTypeDict
)

# 6. Merge MYT1L with HOMER annotations
print("\nStep 4: Merging MYT1L and HOMER annotations...")
combined_annotations = merge_with_myt1l(annotator, myt1l_annotations)

print("\nStep 6b: Filtering overlapping HOMER sites...")
from filter_overlapping_homer_sites import filter_overlapping_homer_sites

filtered_annotations = filter_overlapping_homer_sites(
    combined_annotations,
    overlap_window=3  # Sites within ±1 bp overlap
)

# Use filtered annotations for downstream
combined_annotations = filtered_annotations

# 6c. Post-hoc coverage pruning
# Must run after filter_overlapping_homer_sites because overlap removal
# can reduce a TF's element count below the threshold that was checked
# upstream.  The floor constraint (min_tfs_per_element=2) prevents
# over-pruning of elements that have few non-MYT1L annotations.
# from prune_low_coverage_tfs import prune_low_coverage_tfs
# function is defined at the top

combined_annotations, filtered_tfs = prune_low_coverage_tfs(
    combined_annotations,
    filtered_tfs,
    min_tf_coverage     = 50,
    min_tfs_per_element = 1,
    verbose             = True,
)

if len(filtered_tfs) < 2:
    raise RuntimeError(
        f"FATAL: Only {len(filtered_tfs)} TF(s) in filtered_tfs after all fallbacks. "
        f"Check HOMER motif files, CentriMo results, and annotation thresholds."
    )
print(f"GUARANTEED: {len(filtered_tfs)} non-MYT1L TFs entering model: {filtered_tfs}")

# 7. Build type mapping and TF families
print("\nStep 5: Building type mapping...")
type_mapping, tf_families, tf_family_to_type_map = build_type_mapping_and_tf_families(
    filtered_tfs
)

# 8. Prepare CRE data
print("\nStep 6: Preparing CRE data...")
cre_data = prepare_cre_data(combined_annotations, filtered_tfs, type_mapping)

# 9. Initialize multi-TF model
print("\nStep 7: Initializing multi-TF model...")
# Convert annotations to format expected by TDMmodel_MultiTF
homer_annotations_formatted = {}
for element_id, tf_dict in combined_annotations.items():
    tf_list = []
    for tf_name, hits in tf_dict.items():
        if not tf_name.startswith('MYT1L_type'):  # Only HOMER TFs
            for pos, score, strand in hits:
                tf_list.append((tf_name, pos, strand))
    if tf_list:
        homer_annotations_formatted[element_id] = tf_list

model = TDMmodel_MultiTF(
    pwm_file=pwm_file,
    metadata=metadata,
    homer_annotations=homer_annotations_formatted,
    motifTypeDict=motifTypeDict   # <-- pass the 4-type dict already built above
)
# model = TDMmodel_MultiTF(
#     pwm_file=pwm_file,
#     metadata=metadata,
#     homer_annotations=homer_annotations_formatted,
#     motifTypeDict=motifTypeDict,
#     ref_seqs_mod=ref_seqs_mod,       # <-- pass externally-built version
#     motif_count_refs=motif_count_refs
# )

# Step 8: Build per-element baseline_data from RFP expression (Lib2 architecture)
# Each element's RFP expression is its empirical null (zero MYT1L activity).
# This replaces the global TBP-stratum baseline used in Library 1.
print("\nStep 8: Building per-element RFP baseline...")
annotation = TFannotateMethods_v2.TFannotate('Lib2_refseqs.txt')
# annotation = TFannotateMethods_v2.TFannotate('ref_seqs_w_controls_v2.txt')
ConsensusScore, tbpAnnotation = annotation.getScores('MA0108.1.jaspar')

# Per-element baseline: RFP expression applied uniformly across all fitting conditions.
baseline_data = {}
rfp_expression_data = {x:y for x,y in zip(normalized_element_ids, meanNorm[:,0]) if any(control not in x for control in controls)}
for eid, rfp_val in rfp_expression_data.items():
    baseline_data[eid] = {cond: rfp_val for cond in conditions}

# Fallback: elements missing RFP data receive the library-wide median RFP value.
# rfp_median = np.nanmedian(list(rfp_expression_data.values()))
# for eid in expression_dict:
#     if eid not in baseline_data:
#         baseline_data[eid] = {cond: rfp_median for cond in conditions}

print(f"  Per-element baselines built: {len(baseline_data)} elements")
# print(f"  Library-wide RFP median (fallback): {rfp_median:.4f}")
# print(f"  Elements using fallback: "
#       f"{sum(1 for eid in expression_dict if eid not in rfp_expression_data)}")

# 11. Filter data to unperturbed elements
# print("\nStep 9: Filtering to unperturbed elements...")
# filtered_expression, filtered_ids = TDMfit_MultiTF._filter_data_by_element_list(
#     #normMotifAnalysis[conditionNames].values, motif_filtered_ids, 'unperturbed.txt'
#     normalized_motif_exp, motif_filtered_ids, 'unperturbed.txt'
#     # elementExp, collapsedID, 'unperturbed.txt'
# )

# print(f"Filtered data shape: {filtered_expression.shape}")
# print(f"Number of elements: {len(filtered_ids)}")

# # 12. Convert to TDM format
# print("\nStep 10: Converting to TDM format...")
# tdm_cres, conditions_from_model = model.convert_to_tdm_format(
#     filtered_expression, filtered_ids, samples
# )

# filter controls
# motif_filtered_ids_filt = []
# expKEEPidx = []
# for elem in range(len(motif_filtered_ids)):
#     if any(x in motif_filtered_ids[elem] for x in controls):
#         pass
#     else:
#         motif_filtered_ids_filt.append(elem)
#         expKEEPidx.append(elem)
# normalized_motif_exp_filt = np.take(normalized_motif_exp, normalized_motif_exp, axis=0)
print("\nStep 10: Converting to TDM format...")
tdm_cres, conditions_from_model = model.convert_to_tdm_format(
    normalized_motif_exp, motif_filtered_ids, samples
)

# controls lack HOMER/CentriMo TFs and general interpretability...
# tdm_cres_control_filter = {}
# for key in tdm_cres.keys():
#     if any(x in key for x in controls):
#         # del tdm_cres[key]
#         pass
#     else:
#         tdm_cres_control_filter[key] = tdm_cres[key]
# tdm_cres = tdm_cres_control_filter
print(f"Number of TDM CREs: {len(tdm_cres)}")
#%%
# save TF annotations for initial insight into competition model
# full model variables in this block
# import pickle
# with open('combined_annotations.pkl', 'wb') as f:
#     pickle.dump({
#         'combined_annotations': combined_annotations,
#         'filtered_tfs': filtered_tfs,
#         'type_mapping': type_mapping
#     }, f)
# in terminal: python analyze_site_overlap.py
#%%
# before subsetting on motif, select elements that have a "decent" r-squared from trend fitting
trendDF = dose_response_results['trend_dataframe']
subTrend = trendDF[(trendDF['r_squared'] >= 0.2) & (abs(trendDF['dose_range']) >= 0.25)]
# subTrend = trendDF[abs(trendDF['dose_range']) <= 0.25]
subTrend.shape
#%%
# load Hill model fitting results for filtering based on dose response r-squared
hill_results = pd.read_csv('../dose_response_modeling/newCythonOptimized/dose_response_results/WT_dose_response_params.csv')
goodFit = list(hill_results.loc[hill_results.r_squared >= 0.3, 'element_id'])
#%%
# filter sequences on unperturbed "parent" match
# unperturbed = pd.read_csv('unperturbed.txt', header = None)
unperturbed = pd.read_csv('unperturbed_with_motif.txt', header = None)
unperturbed_noMotif = pd.read_csv('unperturbed_noMotif.txt', header = None)
# openChromID = pd.read_csv('openChrom.txt', header = None)
openChromID = pd.read_csv('openChrom_v2.txt', header = None)
openChromID_list = [x for x in openChromID[0]]
unperturbed_noMotif_list = [x for x in unperturbed_noMotif[0]]
unperturbed_list = [x for x in unperturbed[0] if x not in openChromID_list]
unperturbed_list = [x for x in unperturbed_list if x not in unperturbed_noMotif_list]

unperturbed_filtered = []
# for ID in unperturbed_list:
for ID in unperturbed[0]:
    if ID not in openChromID_list:
        try:
            # unperturbed_filtered.append(ID.split(';')[0][1:])
            # if ID.split(';'):
            # if len(ID.split(';')[1].split('_')) > 2:
            if ID.split(';')[1]:
                unperturbed_filtered.append(ID[1:])
        # since open chromatin IDs are just fasta-like headers,
        # the exception should disregard those sequences
        except IndexError:
            pass
    # else:
    #     print(ID)

# get family base name to have at least 1 element per family in small fitting data set
family_ID = [x.split(';')[0] for x in unperturbed_filtered]

# filter to bin responsive elements
responsive = pd.read_csv('../../basic_repsonse_analysis/results/responsive_families_p01.csv')
responsive = responsive.rename(columns = {'Unnamed: 0': 'ID'})
respID = list(responsive['ID'])

# subset consists of 0 and 4 motif elements
# maybe I should just be looking at the 4 motif elements for now
# and if the ID is in subTrend['element_ids'] if using that subset
# filter ID on goodFit list if using Hill model threshold
subset_motif_idx = []
subset_motif_ids = []
for element, idx in zip(tdm_cres.keys(), range(len(tdm_cres.keys()))):
    # ID = [x[1:] for x in unperturbed[0]]
    # if element in ID:
    #if element in unperturbed_filtered:
    if any(x in element for x in controls):
        pass
    elif any(x[1:] in element for x in openChromID_list):
        pass
    elif any(x[1:] in element for x in unperturbed_noMotif_list):
        pass
    elif element in respID:
        subset_motif_ids.append(element)
        subset_motif_idx.append(idx)
    # else:
    #     subset_motif_ids.append(element)
    #     subset_motif_idx.append(idx)
    
    # else:
    #     subset_base = [x.split(';')[0] for x in subset_motif_ids]
    #     if element.split(';')[0] in family_ID and element.split(';')[0] not in subset_base:
    #         subset_motif_ids.append(element)
    #         subset_motif_idx.append(idx)
    
    # elif len(element.split(';')) < 2:
    #     pass
    # ID = [x for x in motif_filtered_ids]
    # if len(tdm_cres[element]['cre_array']) == 0 and element in ID:
    # if len(tdm_cres[element]['cre_array']) > 0 and element in goodFit:
    # if len(tdm_cres[element]['cre_array']) == 4 and element in ID: #subTrend['element_ids']:
    # if len(tdm_cres[element]['cre_array']) == 1 or len(tdm_cres[element]['cre_array']) == 2 or len(tdm_cres[element]['cre_array']) == 3 or len(tdm_cres[element]['cre_array']) == 4:
    # if element in unperturbed_filtered and len(tdm_cres[element]['cre_array']) > 0:
    # if element.endswith(';0'):
    # if element in unperturbed_filtered:
    # len(tdm_cres[element]['cre_array']) > 0:
    
# subset_motif_exp = np.take(filtered_expression, subset_motif_idx, axis = 0)
subset_motif_exp = np.take(normalized_motif_exp, subset_motif_idx, axis = 0)
tdm_cres_filtered = {x:y for x,y in tdm_cres.items() if x in subset_motif_ids}

print(f"Number of TDM CREs filtered on MYT1L motif(s): {len(tdm_cres_filtered)}")

#%%
# ==============================================================================
# CONVERT EXPRESSION ARRAY TO DICTIONARY FORMAT FOR EXTERNAL DE FITTING
# ==============================================================================

def prepare_expression_dict_for_fitting(expression_array, element_ids, sample_names):
    """
    Convert expression array to dictionary format for parallel DE fitting.
    
    Parameters
    ----------
    expression_array : np.ndarray
        Shape (n_elements, n_samples)
    element_ids : list
        Element identifiers matching rows of expression_array
    sample_names : list
        Sample names like ['noDox_1', 'noDox_2', 'Dox0_1', 'Dox0_2', ...]
    
    Returns
    -------
    expression_dict : dict
        {element_id: {condition: avg_value, ...}, ...}
    conditions : list
        Unique conditions extracted from sample names
    """
    # Extract conditions (assumes format: 'condition_replicate')
    conditions = unique_no_sort([x.split('_')[0] for x in sample_names])
    
    # Group sample indices by condition
    condition_indices = {}
    for cond in conditions:
        condition_indices[cond] = [i for i, name in enumerate(sample_names) 
                                   if name.startswith(cond)]
    
    # Convert array to dictionary, averaging replicates per condition
    expression_dict = {}
    
    for elem_idx, element_id in enumerate(element_ids):
        expression_dict[element_id] = {}
        
        for cond in conditions:
            # Get expression values for this condition's replicates
            replicate_indices = condition_indices[cond]
            replicate_values = expression_array[elem_idx, replicate_indices]
            
            # Average across replicates (use nanmean to handle any NaN values)
            avg_value = np.nanmean(replicate_values)
            expression_dict[element_id][cond] = avg_value
    
    return expression_dict, list(conditions)
#%%
# Convert to dictionary format
# NOTE (Lib2): prepare_expression_dict_for_fitting derives conditions from
# sample_names, so it will include 'RFP' in the returned conditions list.
# We extract per-element RFP expression FIRST (used as per-element baseline),
# then filter RFP out of conditions so the fitting targets are the 6 GFP bins.
expression_dict, conditions = prepare_expression_dict_for_fitting(
    subset_motif_exp,  # Or whatever your expression array is called
    # normalized_motif_exp,
    subset_motif_ids,  # Your element IDs
    # motif_filtered_ids,
    tmp.dataList  # Your sample names (should not include DNA samples)
)

# --- Lib2: extract per-element RFP expression before filtering ---
RFP_COL = 'RFP'
# rfp_expression_data = {
#     eid: expression_dict[eid][RFP_COL]
#     for eid in expression_dict
#     if RFP_COL in expression_dict[eid]
#     and np.isfinite(expression_dict[eid][RFP_COL])
# }
rfp_expression_data = {
    eid: expression_dict[eid][RFP_COL]
    for eid in expression_dict
    if RFP_COL in expression_dict[eid]
}
print(f"\nPer-element RFP baseline extracted: {len(rfp_expression_data)} elements")

# --- Lib2: exclude RFP from fitting conditions ---
# RFP is MYT1L-negative (confirmed by WB). At [MYT1L]=0, the model has zero
# gradient for MYT1L-specific parameters. The 6 GFP-binned populations are
# the sole fitting targets.
# conditions = [c for c in conditions if c != RFP_COL]
# ---------------------------------------------------------------
# after some deliberation, RFP is being kept in the fitting data

print(f"Converted expression data:")
print(f"  Format: dictionary")
print(f"  Elements: {len(expression_dict)}")
print(f"  Fitting conditions (RFP excluded): {conditions}")
print(f"  Sample element: {list(expression_dict.keys())[0]}")
print(f"  Sample values: {expression_dict[list(expression_dict.keys())[0]]}")
#%%
import pickle

# -----------------------------------------------------------------------------
# CONFIGURATION: Choose baseline mode
# -----------------------------------------------------------------------------
# USE_BASAL_REFERENCE = True  # Set to False for experiments without basal promoter
USE_BASAL_REFERENCE = False
# -----------------------------------------------------------------------------
# Define basal promoter reference (if available)
# -----------------------------------------------------------------------------
# basal promoter data, if available, can be accessed from 
# normalization_results['normalized_expression'][-1] if 
# normalization_results['test_element_ids'][-1] == 'basalPromoter'
basal_reference = {}
for cond in conditions:
    # basal_reference[cond] = {}
    condIdx = []
    for samp in range(len(tmp.dataList)):
        if tmp.dataList[samp].split('_')[0] == cond:
            condIdx.append(samp)
    basal_reference[cond] = np.mean(np.take(normalization_results['normalized_expression'][-1], condIdx))

if USE_BASAL_REFERENCE:
    basal_reference = {
        'RFP': 0.260047,
        'bin1-1': 0.202804,
        'bin1-2': 0.265085,
        'bin1-3': 0.349876,
        'bin2-1': 0.443678,
        'bin2-2': 0.476101,
        'bin2-3': 0.519693
    }
    
    print("\n" + "="*70)
    print("BASAL REFERENCE TRANSFORMATION")
    print("="*70)
    print("\nBasal promoter expression (log2 scale):")
    for cond in conditions:
        print(f"  {cond}: {basal_reference[cond]:.3f}")
    
    # Transform expression data to fold-change from basal
    expression_dict_transformed = {}
    for element_id in expression_dict:
        expression_dict_transformed[element_id] = {}
        for condition in conditions:
            # Subtract basal to get regulatory effect
            observed_value = expression_dict[element_id][condition]
            basal_value = basal_reference[condition]
            fold_change = observed_value - basal_value
            expression_dict_transformed[element_id][condition] = fold_change
    
    # Diagnostic: Check transformed data range
    all_fc_values = []
    for element_id in expression_dict_transformed:
        for condition in conditions:
            all_fc_values.append(expression_dict_transformed[element_id][condition])
    
    print(f"\nTransformed data (fold-change from basal):")
    print(f"  Range: [{np.min(all_fc_values):.3f}, {np.max(all_fc_values):.3f}]")
    print(f"  Mean: {np.mean(all_fc_values):.3f}")
    print(f"  Median: {np.median(all_fc_values):.3f}")
    
    # Show per-condition statistics
    print(f"\nPer-condition FC ranges:")
    for condition in conditions:
        fc_values = [expression_dict_transformed[eid][condition] 
                    for eid in expression_dict_transformed]
        print(f"  {condition}: [{np.min(fc_values):.3f}, {np.max(fc_values):.3f}], "
              f"mean={np.mean(fc_values):.3f}")
    
    print("\n" + "="*70 + "\n")
    
else:
    # No basal reference transformation
    expression_dict_transformed = expression_dict
    basal_reference = None
    print("\nUsing absolute expression (no basal reference transformation)")
#%%
# scale data for fitting
def scaleData(data):
    '''
    Linear transformation of expression data in log2 space 
    such that all values with be in the range(0,1) using
    the following formula:
        Xscaled = (X - Xmin) / (Xmax - Xmin)
    Args: data
        - Expression values for a single condition
    '''
    
    scale = []
    Xmin = np.min(data)
    Xmax = np.max(data)
    for X in data:
        scale.append((X - Xmin) / (Xmax - Xmin))
    
    return scale

def sigmoid_scale(data):
    '''
    Non-linear transformation of expression data in log2 space 
    such that all values with be in the range(0,1) using
    the following formula:
        Xscaled = 1 / (1 + e**(-s*x)),
            where s is a per-condition mean scaling factor
    Args: data
        - Expression values for a single condition
    '''
    scale = []
    s = np.mean(data)
    for X in data:
        scale.append(1 / (1 + np.exp(-s * X)))
    
    return scale

# inverse sigmoidal scaling with per-condition mean scaling factor
# def inverse_scale(Xscaled, s):
#     return np.log(Xscaled / (1 - Xscaled)) / s
# or
# from scipy.special import logit
# def inverse_scale_scipy(Xscaled, s):
#     return logit(Xscaled) / s

# Mean Normalization
def MeanNormalize(data):
    '''
    Linear transformation of expression data in log2 space 
    with a mean scaling factor such that all values will 
    be in the range(-0.5,0.5) using the following formula:
        Xscaled = (X - u) / (Xmax - Xmin), where u = condition mean
    Inverse:
        X = Xscaled * (Xmax - Xmin) + u, where u = condition mean
    Args: data
        - Expression values for a single condition
    '''
    scale = []
    Xmin = np.min(data)
    Xmax = np.max(data)
    u = np.mean(data)
    for X in data:
        scale.append((X - u) / (Xmax - Xmin))
    
    return scale

def zscoreNorm(data):
    
    data = data.copy().reset_index().rename(columns = {'index': 'elementID'})
    # get element names and remove column from data frame
    # then convert data frame to array
    elementIDs = data['elementID'].to_list()
    del data['elementID']
    dataArray = data.to_numpy()
    
    # initialize array for zscore normalized expression values
    expNorm = np.zeros([dataArray.shape[0], dataArray.shape[1]], dtype = float) # give the array shape
    
    # loop through dimension 2 of expression data (i.e. samples)
    for dim in range(dataArray.shape[1]):
        tmpExp = []
        for elemExp in dataArray[:,dim]:
            tmpExp.append(elemExp)
        tmpExp = np.asarray(tmpExp)
        
        # calculate z-scores, reshape, and vertically stack
        # ignore NaNs in the mean/std calculation
        zscores = stats.zscore(tmpExp, nan_policy='omit')
        zscores = zscores.reshape(len(zscores), 1)
        expNorm[:,dim] = zscores[:,0]
    
    return expNorm, elementIDs

expDF = pd.DataFrame.from_dict(expression_dict_transformed, orient = 'index')
expDF_mod = expDF.apply(scaleData, axis=0)
# expDF_mod = expDF.apply(sigmoid_scale, axis=0)
# expArr_mod, zscoreIDs = zscoreNorm(expDF)
# expDF_mod = pd.DataFrame(expArr_mod, columns=[str(x) for x in conditions], index=zscoreIDs)
scaled_expression_dict_transformed = expDF_mod.to_dict(orient='index')
# FIX: Convert numpy strings to Python strings
scaled_expression_dict_transformed = {
    # str(k): {str(cond): float(val) for cond, val in v.items()}
    k: {str(cond): np.float64(val) for cond, val in v.items()}
    for k, v in scaled_expression_dict_transformed.items()
}

# Filter out elements with ANY NaN values
cleaned_expression_dict = {}
removed_count = 0

for element_id, condition_dict in expression_dict_transformed.items(): # scaled_expression_dict_transformed.items():
    # Check if any condition has NaN
    # if any(np.isnan(v) for v in condition_dict.values()):
    #     removed_count += 1
    # else:
    #     cleaned_expression_dict[element_id] = condition_dict
    
    # Check if RFP condition has NaN
    if np.isnan(condition_dict['RFP']):
        removed_count += 1
    else:
        cleaned_expression_dict[element_id] = condition_dict
    
    # Check if >4 conditions have NaN's
    # Nan_count = 0
    # for val in condition_dict.values():
    #     if np.isnan(val):
    #         Nan_count += 1
    # if Nan_count > 4:
    #     removed_count += 1
    # else:
    #     cleaned_expression_dict[element_id] = condition_dict

print(f"\nRemoved {removed_count} elements with NaN values")
print(f"Remaining elements: {len(cleaned_expression_dict)}")

# Use cleaned version for fitting
# scaled_expression_dict_transformed = cleaned_expression_dict

# Filter motif_data to match cleaned expression data
# tdm_cres_filtered = {
#     k: v for k, v in tdm_cres_filtered.items() 
#     if k in cleaned_expression_dict
# }
tdm_cres= {
    k: v for k, v in tdm_cres.items() 
    if k in cleaned_expression_dict
}
#%% RFP only fitting data set up
# rfp_expression_df = pd.DataFrame.from_dict(rfp_expression_data, orient = 'index')
# rfp_expression_df_mod = rfp_expression_df.apply(scaleData, axis=0)
# rfp_expression_dict_transformed = rfp_expression_df_mod.to_dict(orient='index')
# rfp_expression_dict_transformed = {
#     # str(k): {str(cond): float(val) for cond, val in v.items()}
#     k: {str(cond): np.float64(val) for cond, val in v.items()}
#     for k, v in rfp_expression_dict_transformed.items()
# }

# # Filter out elements with ANY NaN values
# rfp_cleaned_expression_dict = {}
# removed_count = 0

# for element_id, condition_dict in scaled_expression_dict_transformed.items():
#     # Check if any condition has NaN
#     if any(np.isnan(v) for v in condition_dict.values()):
#         removed_count += 1
#     else:
#         rfp_cleaned_expression_dict[element_id] = condition_dict

# print(f"\nRemoved {removed_count} elements with NaN values")
# print(f"Remaining elements: {len(rfp_cleaned_expression_dict)}")

# # Use cleaned version for fitting
# rfp_expression_dict_transformed = rfp_cleaned_expression_dict

# # Filter motif_data to match cleaned expression data
# # tdm_cres_filtered = {
# #     k: v for k, v in tdm_cres_filtered.items() 
# #     if k in cleaned_expression_dict
# # }
# tdm_cres= {
#     k: v for k, v in tdm_cres.items() 
#     if k in cleaned_expression_dict
# }

filtered_rfp_expr = {}

for unpert in unperturbed_list:
    unpert = np.str_(unpert[1:])
    try:
        filtered_rfp_expr[unpert] = rfp_expression_data[unpert]
    except KeyError:
        pass
creList = list(rfp_expression_data.keys())

rfp_expr_replacements = {}
for elem, expVal in filtered_rfp_expr.items():
    if np.isnan(expVal):
        base = elem.split(';')[0]
        for cre in rfp_expression_data.keys():
            if cre.split(';')[0] == base and cre != elem and not np.isnan(rfp_expression_data[cre]):
                baselist = [x.split(';')[0] for x in rfp_expr_replacements.keys()]
                if base not in baselist:
                    rfp_expr_replacements[cre] = rfp_expression_data[cre]

cleaned_filtered_rfp_expr = {}
for k,v in filtered_rfp_expr.items():
    if not np.isnan(v):
        cleaned_filtered_rfp_expr[k] = v

final_cleaned_rfpExp = {**cleaned_filtered_rfp_expr, **rfp_expr_replacements}

# rfp_tdm_cres= {
#     k: tdm_cres[k] for k in final_cleaned_rfpExp.keys() 
# }
rfp_tdm_cres= {
    k: v for k, v in tdm_cres.items() 
    if k in final_cleaned_rfpExp
}

cleaned_filtered_rfp_expr = {key: {'RFP': cleaned_filtered_rfp_expr[key]} for key in sorted(cleaned_filtered_rfp_expr)}
rfp_tdm_cres = {key: rfp_tdm_cres[key] for key in sorted(rfp_tdm_cres)}

#%%
# calculate baseline here is scaling data before fitting
# use array from data frame generated in previous block
# expArr = expDF_mod.to_numpy()
# expArrIDs = [x for x in expDF_mod.index]

# actually, nevermind; I need the TestVsShuf_results expression array shape
# TestVsShuf_results -> pandas -> numpy
TVSdf = pd.DataFrame(TestVsShuf_results['all_test_expression'])
TVSdf_mod = TVSdf.apply(scaleData, axis=0)
TVSarr = TVSdf_mod.to_numpy()

# 10. Calculate TBP-stratified baseline
print("\nStep 8: Calculating TBP-stratified baseline...")
annotation = TFannotateMethods_v2.TFannotate('ref_seqs_v4.txt')
ConsensusScore, tbpAnnotation = annotation.getScores('MA0108.1.jaspar')

# Lib2: per-element baseline_data was already built from RFP expression above.
# The TBP-stratified baseline and the zeroing loop used in Library 1 are not
# needed here. baseline_data is already keyed by element_id -> {condition: rfp_val}.
print("\nBaseline data (per-element RFP) is ready — no further baseline adjustment needed.")
#%%
# baselineDiff = {cond:baseline_data['tbp_negative'][conditions[idx]] - baseline_data['tbp_positive'][conditions[idx]] for cond,idx in zip(conditions, range(len(conditions)))}

#%%
# try normalizing TBP positive elements
# for i in tbpAnnotation.keys():
#     if i.startswith('>'):
#         normAnn = i[1:]
#     else:
#         normAnn = i
#     for k,v in scaled_expression_dict_transformed.items():
#         if k == normAnn:
#             scaled_expression_dict_transformed[k] = {key:scaled_expression_dict_transformed[k][key]-baselineDiff[key] for key in scaled_expression_dict_transformed[k].keys()}
# leaving here just for compatibility, but DO NOT USE THIS
#%%
# Transform Western blot values to log-scale for thermodynamic model
print("\n" + "="*70)
print("PROCESSING WESTERN BLOT PROTEIN CONCENTRATION DATA")
print("="*70)

# Load all 7 Western blot values (RFP + 6 GFP bins).
protData = pd.read_csv('../dose_response/protein_concentrations_for_dose_response_raw_allGenotypes.csv')
# protData = pd.read_csv('../dose_response_modeling/newCythonOptimized/protein_concentrations_for_dose_response_EGFP_calibrated.csv')
# protData = pd.read_csv('../dose_response_modeling/newCythonOptimized/protein_concentrations_for_dose_response_raw.csv')
binProteinLevels = list(protData.loc[protData.MYT1L == 'WT', 'mean'])

# --- Lib2: exclude RFP (index 0) to align with 6-condition fitting targets ---
# protein_levels index: 0=RFP, 1=bin1-1, 2=bin1-2, 3=bin1-3, 4=bin2-1, 5=bin2-2, 6=bin2-3
all_conditions_ordered = ['RFP', 'bin1-1', 'bin1-2', 'bin1-3',
                          'bin2-1', 'bin2-2', 'bin2-3']
# all_conditions_ordered = ['RFP', 'bin1-1', 'bin1-2', 'bin1-3',
#                           'bin2-2', 'bin2-3']
protein_levels_fit = [binProteinLevels[i]
                      for i, c in enumerate(all_conditions_ordered)]
                      # if c != 'RFP']

# Absolute log-concentrations for the 6 GFP conditions.
# These are NOT normalised to RFP. log_protein_concentrations_fit[0] is the
# absolute log-concentration for bin1-1, used to initialise base_concentration.
log_levels_fit = np.log(protein_levels_fit)
log_protein_concentrations_fit = log_levels_fit.tolist()

# Increments: 5 values for the 5 steps between the 6 GFP bins.
protein_concentration_increments = list(np.diff(log_levels_fit))

# Display transformation results
print(f"\n{'Condition':<12} {'Raw WB':<12} {'Log(Raw)':<12}")
print("-"*70)
for i, cond in enumerate([x for x in conditions if x != 'RFP']):
    print(f"{cond:<12} {protein_levels_fit[i]:<12.3f} "
          f"{log_protein_concentrations_fit[i]:<12.3f}")

print(f"\n{'Transition':<24} {'Increment':<12}")
print("-"*70)
for i in range(len(protein_concentration_increments)):
    transition = f"{conditions[i]} -> {conditions[i+1]}"
    print(f"{transition:<24} +{protein_concentration_increments[i]:<12.3f}")

print("\nInterpretation:")
print("  - log_protein_concentrations_fit[0] = absolute ln(bin1-1) = initial base_concentration")
print("  - base_concentration is now a free parameter (not fixed at 0.0)")
print("  - Increments constrain optimization to biologically realistic spacing")
print("="*70 + "\n")
#%%
# try to determine reverse per element scaling factors
# 0,1 scaling -> Xscaled = (X - Xmin) / (Xmax - Xmin)
# inverse -> X = Xscaled * (Xmax - Xmin) + Xmin
# use the min/max scaled values from expDF for Xmax/Xmin and use
# the TDM calculation for the Xscaled value
expDF = pd.DataFrame.from_dict(cleaned_expression_dict, orient='index')
scaleFactors = {}
for col in expDF.columns:
    # if col != 'RFP':
    scaleFactors[col] = [np.min(expDF[col]), np.max(expDF[col])]
    
# for sigmoidal scaling with mean scaling factor
# scaleFactors = {}
# for col in expDF.columns:
#     scaleFactors[col] = [np.mean(expDF[col])]

# for mean normalization: index [2] of each dict key is mean
# scaleFactors = {}
# for col in expDF.columns:
#     # if col != 'RFP':
#     scaleFactors[col] = [np.min(expDF[col]), np.max(expDF[col]), np.mean(expDF[col])]
#%%
# Per-element baseline: RFP expression applied uniformly across all fitting conditions.
### *********************************************
### ******************IMPORTANT******************
### *********************************************
# If using scaled data, the baseline data must also be scaled
baseline_data = {}
# rfp_expression_data = {x:y for x,y in zip(normalized_element_ids, meanNorm[:,0])}
# for eid, rfp_val in rfp_expression_data.items():
#     baseline_data[eid] = {cond: rfp_val for cond in conditions}

# extract scaled RFP expression data for IT fitting step 0
# also necessary for feeding the model scaled data for baselines
RFP_COL = 'RFP'
rfp_expression_data_scaled = {
    eid: scaled_expression_dict_transformed[eid][RFP_COL]
    for eid in scaled_expression_dict_transformed
    if RFP_COL in scaled_expression_dict_transformed[eid]
    and np.isfinite(scaled_expression_dict_transformed[eid][RFP_COL])
}
for eid, rfp_val in rfp_expression_data_scaled.items():
    # rfp_expression_data_scaled[eid] = {cond: rfp_val for cond in conditions}
    baseline_data[eid] = {cond: rfp_val for cond in conditions}

#%%
# build SVM data frame for RFP expression
rfp_data = {x:[y] for x,y in rfp_expression_data_scaled.items()}
for elem in ref_seqs_mod.ID:
    mod_elem = elem[1:]
    if mod_elem in rfp_data.keys():
        seq = list(ref_seqs_mod.loc[ref_seqs_mod['ID'] == elem, 'seq'])[0]
        rfp_data[mod_elem].append(seq)
rfpDF = pd.DataFrame.from_dict(rfp_data, orient='index').reset_index().rename(columns = {'index': 'Element', 0: 'Mean_Expression', 1: 'Sequence'})
rfpDF.to_csv('Lib2_RFP_exp.txt', sep = '\t', index = False, columns = ['Element', 'Sequence', 'Mean_Expression'])
#%%
# =============================================================================
# HOMER TF CONCENTRATION PRIORS (RNA-seq relative to ACTB)
# Computes ln(sum_family_nTPM / ACTB_nTPM) for each final HOMER TF family.
# Stored in the fitting-data pickle; used by the Step 0 runner to set
# biology-informed bounds for HOMER TF concentration parameters.
# =============================================================================
HOMER_CONC_PRIOR_DELTA = 1.5   # ± log units (~4.5x each direction)

print("\n" + "="*70)
print("COMPUTING HOMER TF CONCENTRATION PRIORS FROM HEK293 RNA-seq")
print(f"  Reference: ACTB-normalised log-ratios  (delta = \u00b1{HOMER_CONC_PRIOR_DELTA})")
print("="*70)

_hpa_df    = pd.read_csv(hpa_expression_file, sep='\t')
_actb_rows = _hpa_df[_hpa_df['Gene name'] == 'ACTB']
actb_ntpm  = float(_actb_rows['nTPM'].sum())

homer_tf_concentration_priors = {}

if actb_ntpm <= 0:
    print("  WARNING: ACTB nTPM is zero or not found -- all families use flat bounds.")
else:
    print(f"  ACTB reference: {actb_ntpm:.1f} nTPM  (denominator)")
    print(f"\n  {'Family':<25} {'Members':<40} {'Sum nTPM':>10} {'log(sum/ACTB)':>14} {'Bounds'}")
    print("  " + "-"*100)

    for _tf_label in filtered_tfs:
        _motif_entry = homer_motifs.get(_tf_label, {})
        _members = _motif_entry.get('family_members', [])
        if not _members:
            _members = [_tf_label]   # singleton: look up by label
            # print(_members)
            _members_split = []
            if any(':' in x for x in _members): # split dimers
                for mem in _members:
                    split_mem = mem.split(':')
                    for splt in split_mem:
                        if splt:
                            _members_split.append(splt)
            if _members_split:
                _members = _members_split

        _rows       = _hpa_df[_hpa_df['Gene name'].isin([str.upper(x) for x in _members])]
        _family_ntpm = float(_rows['nTPM'].sum())

        if _family_ntpm <= 0:
            homer_tf_concentration_priors[_tf_label] = None   # fallback flat bounds
            print(f"  {_tf_label:<25} {str(_members)[:38]:<40} {'no match':>10} {'fallback':>14}")
        else:
            _log_ratio = np.log(_family_ntpm / actb_ntpm)
            _lower     = max(-12.0, _log_ratio - HOMER_CONC_PRIOR_DELTA)
            _upper     = min(  2.0, _log_ratio + HOMER_CONC_PRIOR_DELTA)
            homer_tf_concentration_priors[_tf_label] = _log_ratio
            print(f"  {_tf_label:<25} {str(_members)[:38]:<40} {_family_ntpm:>10.1f} "
                  f"{_log_ratio:>14.3f} ({_lower:.2f}, {_upper:.2f})")

print("="*70 + "\n")

# =============================================================================
# STRAND-COLLAPSED MOTIF ENCODING  (shared by IT steps 0-4)
# -----------------------------------------------------------------------------
# HOMER sites are annotated per strand, so the default encoding gives every
# family two motif type codes ('NFY_plus', 'NFY_minus') and therefore two
# binding-energy and two TF-pol parameters.  Strand never reaches the model:
# the Cython engine ignores the 'strands' array entirely, and the two codes
# only ever differ through those duplicated parameters.  Collapsing to one
# code per family halves both sections with no loss of model behaviour.
#
# Two invariants the consumers depend on:
#   1. HOMER codes must sit ABOVE every MYT1L type code.  parameter_converter
#      _multitf builds type_to_tf_map by type code, so an overlapping code
#      silently reassigns MYT1L sites to a HOMER family; and TDMmodel_MultiTF
#      ._get_tf_family_from_type infers the MYT1L/HOMER boundary as
#      min(type_mapping.values()).
#   2. The 'strands' array is left untouched, so nothing downstream that still
#      reads it changes behaviour.
#
# TDMParameters_MultiTF.type_codes_for_tf() auto-detects which convention a
# pickle uses, so the stranded pickles already on disk keep working.
# =============================================================================

# First motif type code available to HOMER families.  MYT1L occupies 0-3
# (build_type_mapping_and_tf_families reserves the full block even when
# motifTypeDict declares only type0/type1).
HOMER_TYPE_CODE_START = 4

# Every strand label MyWorkFlow_MultiTFannotate can emit.  'unknown' is used
# for a hit at position 0, and NOTE it was never present in the stranded
# type_mapping -- such sites silently resolved to MYT1L type 0 via the
# `type_mapping.get(t, 0)` fallback in the fitters.  Collapsing fixes that.
_STRAND_SUFFIXES = ('_plus', '_minus', '_unknown')

def _strip_strand(entry):
    """Drop a trailing '_plus'/'_minus' from one cre_array entry.

    MYT1L entries are integer type codes and pass through untouched; only a
    trailing strand tag is removed, so family names that themselves contain
    '_' survive intact.
    """
    if not isinstance(entry, str):
        return entry                      # MYT1L integer type code
    for suffix in _STRAND_SUFFIXES:
        if entry.endswith(suffix):
            return entry[:-len(suffix)]
    return entry


def collapse_cre_strands(cres):
    """Strand-collapse the cre_array of every element in a tdm_cres dict.

    All other keys ('positions', 'strands', 'distances') are copied through
    unchanged.  Returns a new dict; the input is not mutated.
    """
    collapsed = {}
    for eid, elem in cres.items():
        collapsed[eid] = {
            key: ([_strip_strand(t) for t in val] if key == 'cre_array' else val)
            for key, val in elem.items()
        }
    return collapsed


# One type code per HOMER family, replacing the {'NFY_plus': 4, 'NFY_minus': 5}
# pairs built by build_type_mapping_and_tf_families().  Shared by all 5 pickles.
type_mapping_noStrand = {
    tf: HOMER_TYPE_CODE_START + i
    for i, tf in enumerate(sorted(tf for tf in tf_families if tf != 'MYT1L'))
}

def assert_cre_types_resolve(cres, mapping, label):
    """Fail loudly on any cre_array entry the type_mapping cannot resolve.

    The fitters resolve string entries with `type_mapping.get(t, 0)`, so an
    unmapped entry is silently modelled as MYT1L type 0 rather than raising.
    This turns that into an error at pickle-build time.
    """
    unresolved = sorted({t for elem in cres.values()
                         for t in elem['cre_array']
                         if isinstance(t, str) and t not in mapping})
    assert not unresolved, (
        f"{label}: {len(unresolved)} cre_array entries are not in "
        f"type_mapping and would silently become MYT1L type 0: {unresolved}")


# Strand-collapsed motif data for IT steps 1-4 (step 0 collapses its own
# RFP-filtered subset below).
tdm_cres_noStrand = collapse_cre_strands(tdm_cres)
assert_cre_types_resolve(tdm_cres_noStrand, type_mapping_noStrand, 'tdm_cres_noStrand')

print()
print(f"Strand-collapsed motif encoding: "
      f"{len(type_mapping_noStrand)} HOMER families -> codes "
      f"{HOMER_TYPE_CODE_START}-{HOMER_TYPE_CODE_START + len(type_mapping_noStrand) - 1} "
      f"(was {2 * len(type_mapping_noStrand)} strand-specific codes)")

expr_abs_step0_df = pd.DataFrame.from_dict(final_cleaned_rfpExp, orient='index')
scaleFactors_step0 = {}
for col in expr_abs_step0_df.columns:
    # if col != 'RFP':
    scaleFactors_step0['RFP'] = [np.min(expr_abs_step0_df[col]), np.max(expr_abs_step0_df[col])]

# modify 'motif_data': rfp_tdm_cres, so that _plus and _minus are removed
rfp_tdm_cres_noStrand = collapse_cre_strands(rfp_tdm_cres)
assert_cre_types_resolve(rfp_tdm_cres_noStrand, type_mapping_noStrand,
                         'rfp_tdm_cres_noStrand')

# -----------------------------------------------------------------------------
# Save fitting data with both modes
# -----------------------------------------------------------------------------
fitting_data = {
    # Expression data (transformed if using basal reference)
    # 'expression_data': scaled_expression_dict_transformed,
    
    # RFP condition subset for IT fitting step 0
    # 'expression_data': expression_dict, #rfp_expression_data_scaled,
    'expression_data': final_cleaned_rfpExp,
    
    # Keep original for reference
    'expression_data_absolute': expression_dict,
    
    # Motif and condition data
    # 'motif_data': tdm_cres_filtered,
    # 'motif_data': tdm_cres,
    # 'motif_data': rfp_tdm_cres,
    
    # strand info removed
    'motif_data': rfp_tdm_cres_noStrand,
    
    # 'conditions': conditions,
    # RFP condition subset for IT fitting step 0
    'conditions': [cond for cond in conditions if cond == 'RFP'],
    
    # Baseline data (always included for TBP stratification)
    'baseline_data': baseline_data,
    'tbpAnnotation': tbpAnnotation,
    'ConsensusScore': ConsensusScore,
    
    # Basal reference (optional)
    'basal_reference': basal_reference,
    'use_basal_reference': USE_BASAL_REFERENCE,
    
    # Other data
    # 'type_mapping': type_mapping,
    # ignore strand info: one type code per HOMER family instead of two
    'type_mapping': type_mapping_noStrand,
    'motifTypeDict': model.motifTypeDict,
    'homer_tfs': [tf for tf in tf_families if tf != 'MYT1L'],
    'homer_tf_directions':      {tf: homer_tf_directions.get(tf, 'neutral')
                                 for tf in tf_families if tf != 'MYT1L'},
    'family_members_map':       {tf: homer_motifs.get(tf, {}).get('family_members', [])
                                 for tf in tf_families if tf != 'MYT1L'},
    # 'homer_tf_concentration_priors': homer_tf_concentration_priors,
    'homer_tf_concentration_priors': {
        tf: homer_tf_concentration_priors.get(tf)
        for tf in tf_families if tf != 'MYT1L'
    },

    'protein_levels': protein_levels_fit,    # Raw WB values for 6 GFP conditions (RFP excluded)
    'log_protein_concentrations': log_protein_concentrations_fit,  # Absolute log-conc for 6 GFP conditions
    'log_protein_concentrations_fit': log_protein_concentrations_fit,  # Explicit key for runner
    'protein_concentration_increments': protein_concentration_increments,  # 5 increments (len = n_conditions - 1)

    'scaleFactors': scaleFactors_step0
}

# Save to file
with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step0/fitting_data_resp_ignoreStrand_step0.pkl', 'wb') as f:
    pickle.dump(fitting_data, f)

print(f"\nSaved fitting data to: fitting_data_with_basal.pkl")
print(f"  Use basal reference: {USE_BASAL_REFERENCE}")
print(f"  Expression data type: {'Fold-change from basal' if USE_BASAL_REFERENCE else 'Absolute log2(RNA/DNA)'}")


# ============================================================================
# VERIFICATION: Print diagnostic information
# ============================================================================

print("\n" + "="*70)
print("FITTING DATA SUMMARY")
print("="*70)

print(f"\nDataset composition:")
print(f"  Total elements: {len(fitting_data['expression_data'])}")
# print(f"  Fitting conditions (RFP excluded): {len(conditions)}")
print(f"  Fitting conditions (RFP included): {len(conditions)}")
print(f"  Total data points: {len(expression_dict_transformed) * len(conditions)}")

print(f"\nBaseline configuration:")
print(f"  Per-element RFP baseline: {'Included' if baseline_data else 'Not included'}")
print(f"  Basal reference: {'Included' if basal_reference else 'Not included'}")

if baseline_data:
    # Per-element format: sample a few values for the diagnostic
    sample_eids = list(baseline_data.keys())[:3]
    print(f"\n  Per-element baseline sample (first 3 elements):")
    for eid in sample_eids:
        vals = [baseline_data[eid].get(cond, float('nan')) for cond in conditions]
        print(f"    {eid[:40]}: {[f'{v:.3f}' for v in vals]}")

print("\n" + "="*70 + "\n")
#%%
# =========================================================================
# FITTING DATA PICKLE: IT STEP 1
# 0-intact elements, all 7 conditions, full concentration ordering
# =========================================================================

# Filter to 0-intact elements (all motifs scrambled: ID suffix ';0')
# zero_intact_ids = [eid for eid in scaled_expression_dict_transformed
#                    if eid.endswith(';0')]
zero_intact_ids = [eid for eid in cleaned_expression_dict
                   if eid.endswith(';0')]

# Build filtered dicts
expr_step1 = {eid: scaled_expression_dict_transformed[eid]
              for eid in zero_intact_ids
              if eid in scaled_expression_dict_transformed}

# strand info removed (see collapse_cre_strands above)
motif_step1 = {eid: tdm_cres_noStrand[eid]
               for eid in zero_intact_ids
               if eid in tdm_cres_noStrand}

expr_abs_step1 = {eid: cleaned_expression_dict[eid]
                  for eid in zero_intact_ids
                  if eid in cleaned_expression_dict}

print(f"\nIT Step 1 element filter: {len(zero_intact_ids)} 0-intact IDs found; "
      f"{len(expr_step1)} in expression_data, {len(motif_step1)} in motif_data.")

expr_abs_step1_df = pd.DataFrame.from_dict(expr_abs_step1, orient='index')
scaleFactors_step1 = {}
for col in expr_abs_step1_df.columns:
    # if col != 'RFP':
    scaleFactors_step1[col] = [np.min(expr_abs_step1_df[col]), np.max(expr_abs_step1_df[col])]

fitting_data_step1 = {
    'expression_data':          expr_abs_step1, #expr_step1,       # {eid: {cond: float}}, all 7 conditions, min-max scaled
    'expression_data_absolute': expr_abs_step1,   # {eid: {cond: float}}, all 7 conditions, unscaled
    'motif_data':               motif_step1,
    'conditions':               conditions,        # all 7 conditions

    'baseline_data':            baseline_data,
    'tbpAnnotation':            tbpAnnotation,
    'ConsensusScore':           ConsensusScore,

    'basal_reference':          basal_reference,
    'use_basal_reference':      USE_BASAL_REFERENCE,

    # strand info removed: one type code per HOMER family instead of two
    'type_mapping':             type_mapping_noStrand,
    'motifTypeDict':            model.motifTypeDict,
    'homer_tfs':                [tf for tf in tf_families if tf != 'MYT1L'],
    'homer_tf_directions':      {tf: homer_tf_directions.get(tf, 'neutral')
                                 for tf in tf_families if tf != 'MYT1L'},
    'family_members_map':       {tf: homer_motifs.get(tf, {}).get('family_members', [])
                                 for tf in tf_families if tf != 'MYT1L'},
    'homer_tf_concentration_priors': homer_tf_concentration_priors,

    'protein_levels':                       protein_levels_fit,
    'log_protein_concentrations':           log_protein_concentrations_fit,
    'log_protein_concentrations_fit':       log_protein_concentrations_fit,
    'protein_concentration_increments':     protein_concentration_increments,

    'scaleFactors': scaleFactors_step1, # None
}

step1_pkl = 'fitting_data_collapsedHOMER_step1.pkl'
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step1/fitting_data_minElem_scaleFactors_outlierAndElk1RM_step1.pkl', 'wb') as f:
#     pickle.dump(fitting_data_step1, f)
with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step1/collapsedBCexp/fitting_data_resp_noStrand_step1.pkl', 'wb') as f:
    pickle.dump(fitting_data_step1, f)
print(f"Saved IT Step 1 fitting data to: {step1_pkl}")
print(f"  n_elements: {len(motif_step1)}")
print(f"  n_conditions: {len(conditions)}")
#%%
#%%
# =========================================================================
# FITTING DATA PICKLE: IT STEP 2
# 1-intact elements, all 7 conditions, full concentration ordering
# MYT1L perturbed-type parameters (types 2, 3) will be FIXED from Step 1;
# intact-type parameters (types 0, 1) are now free.
# =========================================================================
import re

# Filter to 1-intact elements: suffix ';N' where N is a single positive integer
# (no parentheses, not ';0').  Pattern: ends with ';' + one-or-more digits only.
# one_intact_ids = [
#     eid for eid in scaled_expression_dict_transformed
#     if re.search(r';(\d+|\(\d+\))$', eid) and not eid.endswith(';0')
# ]
one_intact_ids = [
    eid for eid in cleaned_expression_dict
    if re.search(r';(\d+|\(\d+\))$', eid) and not eid.endswith(';0')
]

# Build filtered dicts (same keys as Step 1 pickle)
expr_step2 = {eid: scaled_expression_dict_transformed[eid]
              for eid in one_intact_ids
              if eid in scaled_expression_dict_transformed}

# strand info removed (see collapse_cre_strands above)
motif_step2 = {eid: tdm_cres_noStrand[eid]
               for eid in one_intact_ids
               if eid in tdm_cres_noStrand}

expr_abs_step2 = {eid: cleaned_expression_dict[eid]
                  for eid in one_intact_ids
                  if eid in cleaned_expression_dict}

print(f"\nIT Step 2 element filter: {len(one_intact_ids)} 1-intact IDs found; "
      f"{len(expr_step2)} in expression_data, {len(motif_step2)} in motif_data.")

# expr_abs_step2_df = pd.DataFrame.from_dict(expr_abs_step2, orient='index')
# scaleFactors_step2 = {}
# for col in expr_abs_step2_df.columns:
#     # if col != 'RFP':
#     scaleFactors_step2[col] = [np.min(expr_abs_step2_df[col]), np.max(expr_abs_step2_df[col])]

# filter to 1 element per family
expr_step2_sub = {}
motif_step2_sub = {}
# for expr, mot in zip(expr_step2.keys(), motif_step2.keys()):
for expr, mot in zip(expr_abs_step2.keys(), motif_step2.keys()):
    # element base name should be the same for both iterables
    base = [x.split(';')[0] for x in expr_step2_sub.keys()] # expr.split(';')[0]
    if expr.split(';')[0] not in base and mot.split(';')[0] not in base:
        # expr_step2_sub[expr] = expr_step2[expr]
        expr_step2_sub[expr] = expr_abs_step2[expr]
        motif_step2_sub[mot] = motif_step2[mot]

expr_step2 = expr_step2_sub
motif_step2 = motif_step2_sub

expr_abs_step2_df = pd.DataFrame.from_dict(expr_step2, orient='index')
scaleFactors_step2 = {}
for col in expr_abs_step2_df.columns:
    # if col != 'RFP':
    scaleFactors_step2[col] = [np.min(expr_abs_step2_df[col]), np.max(expr_abs_step2_df[col])]

# Sanity check: confirm no ';0' entries slipped through
assert not any(eid.endswith(';0') for eid in expr_step2), \
    "ERROR: 0-intact elements found in Step 2 filter — check regex"
# Confirm none have parenthesized suffixes (2+ intact)
assert not any(re.search(r';\(\d+_\d+', eid) for eid in expr_step2), \
    "ERROR: 2+ intact elements found in Step 2 filter — check regex"
print(f"  Assertions passed: no ';0' or ';(' elements in Step 2 set.")

fitting_data_step2 = {
    'expression_data':          expr_step2,
    'expression_data_absolute': expr_abs_step2,
    'motif_data':               motif_step2,
    'conditions':               conditions,        # all 7 conditions

    'baseline_data':            baseline_data,
    'tbpAnnotation':            tbpAnnotation,
    'ConsensusScore':           ConsensusScore,

    'basal_reference':          basal_reference,
    'use_basal_reference':      USE_BASAL_REFERENCE,

    # strand info removed: one type code per HOMER family instead of two
    'type_mapping':             type_mapping_noStrand,
    'motifTypeDict':            model.motifTypeDict,
    'homer_tfs':                [tf for tf in tf_families if tf != 'MYT1L'],
    'homer_tf_directions':      {tf: homer_tf_directions.get(tf, 'neutral')
                                 for tf in tf_families if tf != 'MYT1L'},
    'family_members_map':       {tf: homer_motifs.get(tf, {}).get('family_members', [])
                                 for tf in tf_families if tf != 'MYT1L'},
    'homer_tf_concentration_priors': homer_tf_concentration_priors,

    'protein_levels':                   protein_levels_fit,
    'log_protein_concentrations':       log_protein_concentrations_fit,
    'log_protein_concentrations_fit':   log_protein_concentrations_fit,
    'protein_concentration_increments': protein_concentration_increments,

    'scaleFactors': scaleFactors_step2 
}

step2_pkl = 'fitting_data_collapsedHOMER_step2.pkl'
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step2/fitting_data_minElem_scaleFactors_outlierAndElk1RM_step2_newFiltering.pkl', 'wb') as f:
#     pickle.dump(fitting_data_step2, f)
with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step2/collapsedBCexp/fitting_data_resp_noStrand_step2.pkl', 'wb') as f:
    pickle.dump(fitting_data_step2, f)
print(f"Saved IT Step 2 fitting data to: {step2_pkl}")
print(f"  n_elements:   {len(motif_step2)}")
print(f"  n_conditions: {len(conditions)}")
#%% 
# Step 3: exactly 2 intact — ';(N_N)' only, no second underscore
# two_intact_ids = [eid for eid in scaled_expression_dict_transformed
#                   if re.search(r';\(\d+_\d+\)$', eid)]
two_intact_ids = [eid for eid in cleaned_expression_dict
                  if re.search(r';\(\d+_\d+\)$', eid)]
# FITTING DATA PICKLE: IT STEP 3
# 2-intact elements, all 7 conditions, full concentration ordering.
# MYT1L perturbed-type parameters (types 2, 3) will be FIXED from Step 1;
# intact-type parameters (types 0, 1) warm-started from Step 2.
# Cooperativity (MYT1L homotypic + distance decay) first becomes
# identifiable at this step.
# =========================================================================

# two_intact_ids is already defined above (line 2417):
#   two_intact_ids = [eid for eid in scaled_expression_dict_transformed
#                     if re.search(r';(\d+_\d+)$', eid)]

expr_step3 = {eid: scaled_expression_dict_transformed[eid]
              for eid in two_intact_ids
              if eid in scaled_expression_dict_transformed}

# strand info removed (see collapse_cre_strands above)
motif_step3 = {eid: tdm_cres_noStrand[eid]
               for eid in two_intact_ids
               if eid in tdm_cres_noStrand}

expr_abs_step3 = {eid: cleaned_expression_dict[eid]
                  for eid in two_intact_ids
                  if eid in cleaned_expression_dict}

print(f"\nIT Step 3 element filter: {len(two_intact_ids)} 2-intact IDs found; "
      f"{len(expr_step3)} in expression_data, {len(motif_step3)} in motif_data.")

# expr_abs_step3_df = pd.DataFrame.from_dict(expr_abs_step3, orient='index')
# scaleFactors_step3 = {}
# for col in expr_abs_step3_df.columns:
#     # if col != 'RFP':
#     scaleFactors_step3[col] = [np.min(expr_abs_step3_df[col]), np.max(expr_abs_step3_df[col])]

# filter to 1 elements per family
expr_step3_sub = {}
motif_step3_sub = {}
# for expr, mot in zip(expr_step3.keys(), motif_step3.keys()):
for expr, mot in zip(expr_abs_step3.keys(), motif_step3.keys()):
    # element base name should be the same for both iterables
    base = [x.split(';')[0] for x in expr_step3_sub.keys()] # expr.split(';')[0]
    if expr.split(';')[0] not in base and mot.split(';')[0] not in base:
        # expr_step3_sub[expr] = expr_step3[expr]
        expr_step3_sub[expr] = expr_abs_step3[expr]
        motif_step3_sub[mot] = motif_step3[mot]

expr_step3 = expr_step3_sub
motif_step3 = motif_step3_sub

expr_abs_step3_df = pd.DataFrame.from_dict(expr_step3, orient='index')
scaleFactors_step3 = {}
for col in expr_abs_step3_df.columns:
    # if col != 'RFP':
    scaleFactors_step3[col] = [np.min(expr_abs_step3_df[col]), np.max(expr_abs_step3_df[col])]

# Sanity checks
assert not any(eid.endswith(';0') for eid in expr_step3), \
    "ERROR: 0-intact elements found in Step 3 filter -- check regex"
assert not any(re.search(r';(\d+)$', eid) for eid in expr_step3), \
    "ERROR: 1-intact ;(N) elements found in Step 3 filter -- check regex"
assert not any(re.search(r';(\d+_\d+_\d+)', eid) for eid in expr_step3), \
    "ERROR: 3+-intact elements found in Step 3 filter -- check regex"
assert not any(re.search(r';\d+$', eid) for eid in expr_step3), \
    "ERROR: bare ;N 1-intact elements found in Step 3 filter -- check regex"
print(f"  Assertions passed: only ;(N_N) elements in Step 3 set.")

fitting_data_step3 = {
    'expression_data':          expr_step3,
    'expression_data_absolute': expr_abs_step3,
    'motif_data':               motif_step3,
    'conditions':               conditions,        # all 7 conditions

    'baseline_data':            baseline_data,
    'tbpAnnotation':            tbpAnnotation,
    'ConsensusScore':           ConsensusScore,

    'basal_reference':          basal_reference,
    'use_basal_reference':      USE_BASAL_REFERENCE,

    # strand info removed: one type code per HOMER family instead of two
    'type_mapping':             type_mapping_noStrand,
    'motifTypeDict':            model.motifTypeDict,
    'homer_tfs':                [tf for tf in tf_families if tf != 'MYT1L'],
    'homer_tf_directions':      {tf: homer_tf_directions.get(tf, 'neutral')
                                 for tf in tf_families if tf != 'MYT1L'},
    'family_members_map':       {tf: homer_motifs.get(tf, {}).get('family_members', [])
                                 for tf in tf_families if tf != 'MYT1L'},
    'homer_tf_concentration_priors': homer_tf_concentration_priors,

    'protein_levels':                   protein_levels_fit,
    'log_protein_concentrations':       log_protein_concentrations_fit,
    'log_protein_concentrations_fit':   log_protein_concentrations_fit,
    'protein_concentration_increments': protein_concentration_increments,

    'scaleFactors': scaleFactors_step3
}

step3_pkl = 'fitting_data_collapsedHOMER_step3.pkl'
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step3/fitting_data_minElem_scaleFactors_outlierAndElk1RM_step3_newFiltering.pkl', 'wb') as f:
#     pickle.dump(fitting_data_step3, f)
with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step3/collapsedBCexp/fitting_data_resp_noStrand_step3.pkl', 'wb') as f:
    pickle.dump(fitting_data_step3, f)
print(f"Saved IT Step 3 fitting data to: {step3_pkl}")
print(f"  n_elements:   {len(motif_step3)}")
print(f"  n_conditions: {len(conditions)}")

#%% 
# Step 4: 3+ intact — ';(N_N_N)' or ';(N_N_N_N)'
# three_plus_intact_ids = [eid for eid in scaled_expression_dict_transformed
#                          if re.search(r';\(\d+_\d+_\d+', eid)]
three_plus_intact_ids = [eid for eid in cleaned_expression_dict
                         if re.search(r';\(\d+_\d+_\d+', eid)]
# ==========================================================================
# FITTING DATA PICKLE: IT STEP 4
# 3+-intact elements, all 7 conditions, full concentration ordering.
# MYT1L perturbed-type parameters (types 2, 3) will be FIXED from Step 1;
# intact-type parameters (types 0, 1) warm-started from Step 3.
# Cooperativity (MYT1L homotypic + distance decay) warm-started from Step 3.
# ==========================================================================

# three_plus_intact_ids already defined above:
#   three_plus_intact_ids = [eid for eid in scaled_expression_dict_transformed
#                            if re.search(r';(\d+_\d+_\d+', eid)]

expr_step4 = {eid: scaled_expression_dict_transformed[eid]
              for eid in three_plus_intact_ids
              if eid in scaled_expression_dict_transformed}

# strand info removed (see collapse_cre_strands above)
motif_step4 = {eid: tdm_cres_noStrand[eid]
               for eid in three_plus_intact_ids
               if eid in tdm_cres_noStrand}

expr_abs_step4 = {eid: cleaned_expression_dict[eid]
                  for eid in three_plus_intact_ids
                  if eid in cleaned_expression_dict}

print(f"\nIT Step 4 element filter: {len(three_plus_intact_ids)} 3+-intact IDs found; "
      f"{len(expr_step4)} in expression_data, {len(motif_step4)} in motif_data.")

expr_abs_step4_df = pd.DataFrame.from_dict(expr_abs_step4, orient='index')
scaleFactors_step4 = {}
for col in expr_abs_step4_df.columns:
    # if col != 'RFP':
    scaleFactors_step4[col] = [np.min(expr_abs_step4_df[col]), np.max(expr_abs_step4_df[col])]

# Sanity checks
assert not any(eid.endswith(';0') for eid in expr_step4), \
    "ERROR: 0-intact elements found in Step 4 filter -- check regex"
assert not any(re.search(r';(\d+)$', eid) for eid in expr_step4), \
    "ERROR: 1-intact ;(N) elements found in Step 4 filter -- check regex"
assert not any(re.search(r';\d+$', eid) for eid in expr_step4), \
    "ERROR: bare ;N 1-intact elements found in Step 4 filter -- check regex"
assert not any(re.search(r';\(\d+_\d+\)$', eid) for eid in expr_step4), \
    "ERROR: exactly-2-intact ;(N_N) elements found in Step 4 filter -- check regex"
print(f"  Assertions passed: only ;(N_N_N) or ;(N_N_N_N) elements in Step 4 set.")

fitting_data_step4 = {
    'expression_data':          expr_abs_step4, # expr_step4,
    'expression_data_absolute': expr_abs_step4,
    'motif_data':               motif_step4,
    'conditions':               conditions,        # all 7 conditions

    'baseline_data':            baseline_data,
    'tbpAnnotation':            tbpAnnotation,
    'ConsensusScore':           ConsensusScore,

    'basal_reference':          basal_reference,
    'use_basal_reference':      USE_BASAL_REFERENCE,

    # strand info removed: one type code per HOMER family instead of two
    'type_mapping':             type_mapping_noStrand,
    'motifTypeDict':            model.motifTypeDict,
    'homer_tfs':                [tf for tf in tf_families if tf != 'MYT1L'],
    'homer_tf_directions':      {tf: homer_tf_directions.get(tf, 'neutral')
                                 for tf in tf_families if tf != 'MYT1L'},

    'protein_levels':                   protein_levels_fit,
    'log_protein_concentrations':       log_protein_concentrations_fit,
    'log_protein_concentrations_fit':   log_protein_concentrations_fit,
    'protein_concentration_increments': protein_concentration_increments,

    'scaleFactors': scaleFactors_step4 # None
}

step4_pkl = 'fitting_data_medianBCfiltered_scaled_v3_step4.pkl'
# with open(step4_pkl, 'wb') as f:
with open('../baseline_infoTheory/progressive_fitting/minTF/step4/fitting_data_2TFsPerSeq_scaleFactors_step4.pkl', 'wb') as f:
    pickle.dump(fitting_data_step4, f)
print(f"Saved IT Step 4 fitting data to: {step4_pkl}")
print(f"  n_elements:   {len(motif_step4)}")
print(f"  n_conditions: {len(conditions)}")

#%%
# save fitting data to run in terminal for multiprocessing with DE
# import pickle

# # Save your preprocessed data
# fitting_data = {
#     'expression_data': expression_dict, # use dictionary for DE
#     # 'expression_data': subset_motif_exp,
#     'motif_data': tdm_cres_filtered,
#     'conditions': conditions,
#     'baseline_data': baseline_data,
#     'tbpAnnotation': tbpAnnotation,
#     'ConsensusScore': ConsensusScore,
#     'type_mapping': type_mapping,
#     'motifTypeDict': model.motifTypeDict,
#     'homer_tfs': [tf for tf in tf_families if tf != 'MYT1L']
# }

# with open('fitting_data.pkl', 'wb') as f:
#     pickle.dump(fitting_data, f)

# Then either:
# Option A: Run in terminal for true parallel processing
# $ python parallel_fitting_runner.py

# Option B: Continue in Spyder with serial execution
# (use the original minimize optimizer, not DE)
#%%
# import MyWorkFlow_TDMParameters_v7 
# with open('../baseline_infoTheory/results_SP2_centrimo_noCoopTSS_strictBounds.pkl', 'rb') as f:
# with open('../baseline_infoTheory/progressive_fitting/results_BCfilter_RFP_v3_step1.pkl', 'rb') as f:
with open('../baseline_infoTheory/progressive_fitting/results_BCfilter_RFP_v3_step2.pkl', 'rb') as f:
# with open('../baseline_infoTheory/progressive_fitting/results_BCfilter_RFP_v3_step3.pkl', 'rb') as f:
# with open('../baseline_infoTheory/progressive_fitting/results_BCfilter_RFP_v3_step4.pkl', 'rb') as f:
# with open('../baseline_infoTheory/HOMER_HOMER_pairs/results_noCoop_noTSS.pkl', 'rb') as f:
# with open('parallel_fitting_results_scaled_plusHomer_noCoop.pkl', 'rb') as f:
    results = pickle.load(f)
params = results['params']
result = results['result']
# mse = results['mse']
sse = results['sse']
r2 = results['r2']
#%%

# fitter = TDMfit_MultiTF(
# # fitter = TDMfit_MultiTF_CrossPlatform(
#     motif_types=[0, 1, 2, 3, 4, 5]
# )

# # Set up fitter with TF families
# fitter.homer_tfs = [tf for tf in tf_families if tf != 'MYT1L']
# fitter.type_mapping = type_mapping
#%%
expr_step1_df = pd.DataFrame.from_dict(expr_step1, orient='index')
expr_step1_arr = expr_step1_df.to_numpy()
expr_step2_df = pd.DataFrame.from_dict(expr_step2, orient='index')
expr_step2_arr = expr_step2_df.to_numpy()
expr_step3_df = pd.DataFrame.from_dict(expr_step3, orient='index')
expr_step3_arr = expr_step2_df.to_numpy()
expr_step4_df = pd.DataFrame.from_dict(expr_step4, orient='index')
expr_step4_arr = expr_step4_df.to_numpy()
#%%
# del expDF_mod['RFP'] 
# subset_ids_list = list(scaled_expression_dict_transformed.keys())
# expArr = expDF_mod.loc[subset_ids_list].to_numpy()  # reindex to match dict order

# rfpDF = pd.DataFrame.from_dict(rfp_expression_data_scaled, orient='index')
rfpDF = pd.DataFrame.from_dict(rfp_expression_data, orient='index')
rfpArr = rfpDF.to_numpy()
expArr = expDF_mod.to_numpy() #np.array(scaled_expression_dict_transformed.values())
# del expDF['RFP']
# expArr = expDF.to_numpy()
# if subtracting TBP effects use this:
# TBPexpDF = pd.DataFrame.from_dict(scaled_expression_dict_transformed, orient = 'index')
# expArr = TBPexpDF.to_numpy()
# fitting with this looks worse
#%% 
#with open('../baseline_infoTheory/progressive_fitting/step0/results_homerCoopTSS_14TF_step0.pkl', 'rb') as f:
# with open('../baseline_infoTheory/progressive_fitting/minTF/step0/results_minTF_noCoop_withTSS_step0.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/step0/results_HOMERcoopNoTSS_step0.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/step0/results_HOMERcoopTSS_step0.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/step0/results_minTF_noCoop_withTSS_scaleFactors_step0.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/step0/results_sigmoidScale_noCoopTSS_step0.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step0/results_41TFs_minElem_noCoopTSS_step0.pkl', 'rb') as f:
#     results = pickle.load(f) 
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step0/results_41TFs_minElem_noCoop_withTSS_step0_stricterDE.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step0/results_41TFs_minElem_noCoop_withTSS_step0_mostStrictDE.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step0/results_41TFs_outlierRM_strict_step0.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step0/results_lessTFs_minElem_noCoopWithTSS_step0.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step0/results_41TFs_outlierRM_prefit_rnd2-2_step0.pkl', 'rb') as f:
#     results = pickle.load(f) # This is currently the best prefit, I think (6/10/26)
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step0/results_41TFs_outlierRM_prefit_rnd2_step0.pkl', 'rb') as f:
#     results = pickle.load(f) 
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step0/results_outlier_Elk1_RM_strict_step0_newFiltering.pkl', 'rb') as f:
#     results = pickle.load(f) # This is currently the best prefit, I think (6/22/26)
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step0/nogil/results_noCoopWithTSS_step0.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/results/results_noCoopWithTSS_strictDE_step0.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step0/collapsedBCexp/results_looserDE_step0.pkl', 'rb') as f:
#     results = pickle.load(f)
with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step0/collapsedBCexp/results_responsive_relaxedDE_step0.pkl', 'rb') as f:
    results = pickle.load(f)
step0_params = results['params']
step0_result = results['result']
# mse = results['mse']
sse = results['sse']
r2 = results['r2']

# with open('../baseline_infoTheory/progressive_fitting/minTF/step0/fitting_data_2TFsPerSeq_step0.pkl', 'rb') as f:
#     inputData = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/step0/fitting_data_2TFsPerSeq_scaleFactors_step0.pkl', 'rb') as f:
#     inputData = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/step0/fitting_data_sigmoidScale_step0.pkl', 'rb') as f:
#     inputData = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step0/fitting_data_41TFs_minElem_step0.pkl', 'rb') as f:
#     inputData = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step0/fitting_data_41TFs_minElem_step0.pkl', 'rb') as f:
#     inputData = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step0/fitting_data_lessTFs_minElem_step0.pkl', 'rb') as f:
#     inputData = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step0/fitting_data_41TFs_minElem_scaleFactors_step0_outlierRM.pkl', 'rb') as f:
#     inputData = pickle.load(f) .pkl
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step0/fitting_data_minElem_outlierELk1RM_scaleFactors_step0_newDataFiltering.pkl', 'rb') as f:
#     inputData = pickle.load(f) 
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step0/fitting_data_minElem_scaleFactors_outlierAndElk1RM_7reps_step0.pkl', 'rb') as f:
#     inputData = pickle.load(f) 
with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step0/collapsedBCexp/fitting_data_collapsedBCexp_step0.pkl', 'rb') as f:
    inputData = pickle.load(f)
step0_scaleFactors = inputData['scaleFactors']
abs_expr_step0_df = pd.DataFrame.from_dict(inputData['expression_data_absolute'], orient='index')
abs_expr_step0_arr = abs_expr_step0_df.to_numpy()
expr_step0_df = pd.DataFrame.from_dict(inputData['expression_data'], orient='index')
expr_step0_arr = expr_step0_df.to_numpy()
step0_tdm_cres = inputData['motif_data']
step0_IDs = inputData['expression_data'].keys()
step0_homerTFs = inputData['homer_tfs']
# Load baseline_data from pickle rather than rebuilding from session
_step0_pkl_data = inputData  # already loaded above when reading step0 results
step0_baseline_data = _step0_pkl_data.get('baseline_data', baseline_data)
#%% results_outlier_Elk1_RM_strict_step1_newFiltering
# with open('../baseline_infoTheory/progressive_fitting/minTF/step1/results_minTF_noCoopTSS_step1.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/step1/results_minTF_noCoop_withTSS_step1.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/step1/results_HOMERcoopNoTSS_step1.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/step1/results_minTF_noCoop_withTSS_scaleFactors_step1.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step1/results_outlier_Elk1_RM_strict_step1_newFiltering.pkl', 'rb') as f:
#     results = pickle.load(f)
with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/collapsedBCexp_results/results_collapsedBCexp_step1.pkl', 'rb') as f:
    results = pickle.load(f)
step1_params = results['params']
step1_result = results['result']
# mse = results['mse']
sse = results['sse']
r2 = results['r2']

# with open('../baseline_infoTheory/progressive_fitting/minTF/step1/fitting_data_2TFsPerSeq_step1.pkl', 'rb') as f:
#     inputData = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step1/fitting_data_2TFsPerSeq_scaleFactors_step1.pkl', 'rb') as f:
#     inputData = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step1/fitting_data_minElem_scaleFactors_outlierAndElk1RM_7reps_step1.pkl', 'rb') as f:
#     inputData = pickle.load(f)
with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step1/collapsedBCexp/fitting_data_collapsedBCexp_step1.pkl', 'rb') as f:
    inputData = pickle.load(f)
step1_scaleFactors = inputData['scaleFactors']
expr_step1_df = pd.DataFrame.from_dict(inputData['expression_data'], orient='index')
expr_step1_arr = expr_step1_df.to_numpy()
step1_tdm_cres = inputData['motif_data']
step1_IDs = inputData['expression_data'].keys()
step1_homerTFs = inputData['homer_tfs']
# Load baseline_data from pickle rather than rebuilding from session
_step1_pkl_data = inputData  # already loaded above when reading step1 results
step1_baseline_data = _step1_pkl_data.get('baseline_data', baseline_data)
#%% 
# with open('../baseline_infoTheory/progressive_fitting/minTF/step2/results_minTF_noCoop_withTSS_step2.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/step2/results_minTF_noCoop_withTSS_Myt1lHetCoop_step2.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/step2/results_HOMERcoopNoTSS_noMyt1lCoop_step2.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/step2/results_HOMERcoopNoTSS_noMyt1lCoop_step2.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/step2/results_HOMERcoopNoTSS_Myt1lHetCoop_step2.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/step2/results_HOMERcoopTSS_Myt1lHetCoop_step2.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/step2/results_minTF_HomerTSS_relaxedMyt1Pol_scaleFactors_step2.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/step2/results_minTF_HomerTSS_scaleFactors_negMyt1lHom_step2.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/step2/results_zscore_noCoopTSS_step2.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/step2/results_minTF_noCoop_withTSS_bin1-2_filtered_step2.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step2/results_outlier_Elk1_RM_step2_newFiltering.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step2/results_outlier_Elk1_RM_step2_prefit.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step2/results_OutlierElk1RM_minElem_noCoop_HomerTSS_step2_newFiltering.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step2/results_outlier_Elk1_RM_7reps_step2.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step2/no_gil/results_outlier_Elk1_RM_ZFinteraction_step2.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step2/no_gil/results_outlier_Elk1_RM_ZFinteraction_freeHomerConc_step2.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/results/results_noCoopWithTSS_step2.pkl', 'rb') as f:
#     results = pickle.load(f) # negative MYT1L conc possible
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/results/results_noCoopWithTSS_freeHomerConc_step2.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/results/results_noCoopWithTSS_sharedHetCoop_step2.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/collapsedBCexp_results/results_collapsedBCexp_ZFhetCoop_step2.pkl', 'rb') as f:
#     results = pickle.load(f)
with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/collapsedBCexp_results/results_collapsedBCexp_step2.pkl', 'rb') as f:
    results = pickle.load(f)
step2_params = results['params']
step2_result = results['result']
# mse = results['mse']
sse = results['sse']
r2 = results['r2']

# with open('../baseline_infoTheory/progressive_fitting/minTF/step2/fitting_data_2TFsPerSeq_step2.pkl', 'rb') as f:
#     inputData = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/step2/fitting_data_2TFsPerSeq_scaleFactors_step2.pkl', 'rb') as f:
#     inputData = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/step2/fitting_data_zscore_step2.pkl', 'rb') as f:
#     inputData = pickle.load(f) 
# with open('../baseline_infoTheory/progressive_fitting/minTF/step2/fitting_data_MinMax_bin2-1Filtered_step2.pkl', 'rb') as f:
#     inputData = pickle.load(f) 
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step2/fitting_data_minElem_scaleFactors_outlierAndElk1RM_step2.pkl', 'rb') as f:
#     inputData = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step2/fitting_data_minElem_scaleFactors_outlierAndElk1RM_step2_newFiltering.pkl', 'rb') as f:
#     inputData = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step2/fitting_data_minElem_scaleFactors_outlierAndElk1RM_7reps_step2.pkl', 'rb') as f:
#     inputData = pickle.load(f)
with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step2/collapsedBCexp/fitting_data_collapsedBCexp_step2.pkl', 'rb') as f:
    inputData = pickle.load(f)
step2_scaleFactors = inputData['scaleFactors']
expr_step2_df = pd.DataFrame.from_dict(inputData['expression_data'], orient='index')
expr_step2_arr = expr_step2_df.to_numpy()
step2_tdm_cres = inputData['motif_data']
step2_IDs = inputData['expression_data'].keys()
step2_homerTFs = inputData['homer_tfs']
# Load baseline_data from pickle rather than rebuilding from session
_step2_pkl_data = inputData  # already loaded above when reading step2 results
step2_baseline_data = _step2_pkl_data.get('baseline_data', baseline_data)
#%% 
# with open('../baseline_infoTheory/progressive_fitting/minTF/step3/results_minTF_noCoop_withTSS_noMyt1lHetCoop_step3.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/step3/results_minTF_noHomerCoop_withTSS_myt1lHomCoop_step3.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/step3/results_minTF_noCoop_withTSS_Myt1lHetHomCoop_step3.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/step3/results_HOMERcoopNoTSS_Myt1lHomCoop_step3.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/step3/results_HOMERcoopNoTSS_noMyt1lCoop_step3.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/step3/results_HOMERcoopNoTSS_Myt1lHetHomCoop_step3.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/step3/results_HOMERcoopTSS_Myt1lHetHomCoop_step3.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/step3/results_HOMERcoopTSS_Myt1lHetCoop_relaxedMyt1lPol_step3.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/step3/results_minTF_HomerTSS_Myt1lHomCoop_scaleFactors_step3.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/step3/results_minTF_HomerTSS_relaxedMyt1Pol_Myt1HomCoop_relaxedMyt1lPol_scaleFactors_step3.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/step3/results_minTF_noCoop_withTSS_bin1-2_filtered_step3.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step3/results_outlier_Elk1_RM_step3_newFiltering.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step3/results_OutlierElk1RM_minElem_noCoop_HomerTSS_step3_newFiltering.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step3/results_outlier_Elk1_RM_7reps_step3.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step2/no_gil/results_outlier_Elk1_RM_ZFinteraction_step3.pkl', 'rb') as f:
#     results = pickle.load(f) 
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/results/results_noCoopWithTSS_Myt1lHomCoop_step3.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/results/results_noCoopWithTSS_freeHomerConc_step3.pkl', 'rb') as f:
#     results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/results/results_noCoopWithTSS_sharedHetCoop_step3.pkl', 'rb') as f:
#     results = pickle.load(f)
with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/collapsedBCexp_results/results_collapsedBCexp_step3.pkl', 'rb') as f:
    results = pickle.load(f)
step3_params = results['params']
step3_result = results['result']
# mse = results['mse']
sse = results['sse']
r2 = results['r2']

# with open('../baseline_infoTheory/progressive_fitting/minTF/step3/fitting_data_2TFsPerSeq_step3.pkl', 'rb') as f:
#     inputData = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/step3/fitting_data_2TFsPerSeq_scaleFactors_step3.pkl', 'rb') as f:
#     inputData = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/step3/fitting_data_MinMax_bin2-1Filtered_step3.pkl', 'rb') as f:
#     inputData = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step3/fitting_data_minElem_scaleFactors_outlierAndElk1RM_step3.pkl', 'rb') as f:
#     inputData = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step3/fitting_data_minElem_scaleFactors_outlierAndElk1RM_step3_newFiltering.pkl', 'rb') as f:
#     inputData = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step3/fitting_data_minElem_scaleFactors_outlierAndElk1RM_7reps_step3.pkl', 'rb') as f:
#     inputData = pickle.load(f)
with open('../baseline_infoTheory/progressive_fitting/minTF/41TFs/step3/collapsedBCexp/fitting_data_collapsedBCexp_step3.pkl', 'rb') as f:
    inputData = pickle.load(f)
step3_scaleFactors = inputData['scaleFactors']
expr_step3_df = pd.DataFrame.from_dict(inputData['expression_data'], orient='index')
expr_step3_arr = expr_step3_df.to_numpy()
step3_tdm_cres = inputData['motif_data']
step3_IDs = inputData['expression_data'].keys()
step3_homerTFs = inputData['homer_tfs']
# Load baseline_data from pickle rather than rebuilding from session
_step3_pkl_data = inputData  # already loaded above when reading step3 results
step3_baseline_data = _step3_pkl_data.get('baseline_data', baseline_data)
#%% 
with open('../baseline_infoTheory/progressive_fitting/minTF/step4/results_minTF_noHomerCoop_withTSS_myt1lHomCoop_step4.pkl', 'rb') as f:
    results = pickle.load(f)
# with open('../baseline_infoTheory/progressive_fitting/minTF/step4/results_minTF_noCoop_withTSS_Myt1lHetHomCoop_step4.pkl', 'rb') as f:
#     results = pickle.load(f)
step4_params = results['params']
step4_result = results['result']
# mse = results['mse']
sse = results['sse']
r2 = results['r2']

with open('../baseline_infoTheory/progressive_fitting/minTF/step4/fitting_data_2TFsPerSeq_step4.pkl', 'rb') as f:
    inputData = pickle.load(f)
abs_expr_step4_df = pd.DataFrame.from_dict(inputData['expression_data_absolute'], orient='index')
abs_expr_step4_arr = abs_expr_step4_df.to_numpy()
expr_step4_df = pd.DataFrame.from_dict(inputData['expression_data'], orient='index')
expr_step4_arr = expr_step4_df.to_numpy()
step4_tdm_cres = inputData['motif_data']
step4_IDs = inputData['expression_data'].keys()
step4_homerTFs = inputData['homer_tfs']
# Load baseline_data from pickle rather than rebuilding from session
_step4_pkl_data = inputData  # already loaded above when reading step3 results
step4_baseline_data = _step4_pkl_data.get('baseline_data', baseline_data)
#%%
# from plot_predictions_multiTF_RFPbase_v3 import analyze_model_results, calculate_predicted_values
from plot_predictions_multiTF_RFPbase_cython import analyze_model_results, calculate_predicted_values

def predicted_data(tdm_cres, expr_arr, IDs, baseline_data, homer_tfs,
                   params, result, conditions=conditions,
                   ConsensusScore=ConsensusScore, tbpAnnotation=tbpAnnotation,
                   type_mapping=None, scaleFactors=None, scaleMean=None,
                   motifTypeDict=model.motifTypeDict, show_residuals=False,
                   include_interactions=True):
    analyze_model_results(
        subset_params=params,
        subset_result=result,
        tdm_cres=tdm_cres,
        subset_expression=expr_arr, 
        subset_ids=list(IDs),
        conditions=conditions,
        baseline_data=baseline_data,
        # baseline_data=step4_baseline_data,
        ConsensusScore=ConsensusScore,
        tbpAnnotation=tbpAnnotation,
        type_mapping=results['params'].type_mapping, #type_mapping,
        scaleFactors=scaleFactors,
        #scaleMean=scaleMean,
        motifTypeDict=model.motifTypeDict,
        homer_tfs=homer_tfs,
        # save_fig_path=f'{save_prefix}_predictions.png',
        show_residuals=False,  # Add residual plots
        # scale_mode='None'
        include_interactions=True
    )
#%%
# generate data frame for all expression
expAll = pd.DataFrame.from_dict(cleaned_expression_dict, orient='index')
expAll_arr = expAll.to_numpy()
allIDs = tdm_cres.keys()
#%% predict all elements from minElem fit
step0_predictions = predicted_data(
    tdm_cres, expAll_arr, tdm_cres.keys(), baseline_data, 
    [tf for tf in tf_families if tf != 'MYT1L'],
    params=step0_params, result=step0_result, conditions=conditions,
    ConsensusScore=ConsensusScore, tbpAnnotation=tbpAnnotation,
    type_mapping=step0_params.type_mapping, scaleFactors=scaleFactors,
    motifTypeDict=model.motifTypeDict, show_residuals=False,
    include_interactions=True
    )
#%%
step0_predictions = predicted_data(
    step0_tdm_cres, expr_step0_arr, step0_IDs, step0_baseline_data, 
    [tf for tf in step0_homerTFs if tf != 'MYT1L'],
    params=step0_params, result=step0_result, conditions=conditions,
    ConsensusScore=ConsensusScore, tbpAnnotation=tbpAnnotation,
    type_mapping=step0_params.type_mapping, scaleFactors=step0_scaleFactors,
    motifTypeDict=model.motifTypeDict, show_residuals=False,
    include_interactions=True
    )
#%%
step1_predictions = predicted_data(
    step1_tdm_cres, expr_step1_arr, step1_IDs, step1_baseline_data, 
    [tf for tf in step1_homerTFs if tf != 'MYT1L'],
    params=step1_params, result=step1_result, conditions=conditions,
    ConsensusScore=ConsensusScore, tbpAnnotation=tbpAnnotation,
    type_mapping=step1_params.type_mapping, scaleFactors=step1_scaleFactors, #None,
    motifTypeDict=model.motifTypeDict, show_residuals=False,
    include_interactions=True
    )
#%%
step2_predictions = predicted_data(
    step2_tdm_cres, expr_step2_arr, step2_IDs, step2_baseline_data, 
    [tf for tf in step2_homerTFs if tf != 'MYT1L'],
    params=step2_params, result=step2_result, conditions=conditions,
    ConsensusScore=ConsensusScore, tbpAnnotation=tbpAnnotation,
    type_mapping=step2_params.type_mapping, scaleFactors=step2_scaleFactors, 
    motifTypeDict=model.motifTypeDict, show_residuals=False,
    include_interactions=True
    )
#%%
step3_predictions = predicted_data(
    step3_tdm_cres, expr_step3_arr, step3_IDs, step3_baseline_data, 
    [tf for tf in step3_homerTFs if tf != 'MYT1L'],
    params=step3_params, result=step3_result, conditions=conditions,
    ConsensusScore=ConsensusScore, tbpAnnotation=tbpAnnotation,
    type_mapping=step3_params.type_mapping, scaleFactors=step3_scaleFactors,
    motifTypeDict=model.motifTypeDict, show_residuals=False,
    include_interactions=True
    )
#%%
step4_predictions = predicted_data(
    step4_tdm_cres, abs_expr_step4_arr, step4_IDs, step4_baseline_data, 
    # step4_tdm_cres, expr_step4_arr, step4_IDs, step4_baseline_data, 
    [tf for tf in step4_homerTFs if tf != 'MYT1L'],
    params=step4_params, result=step4_result, conditions=conditions,
    ConsensusScore=ConsensusScore, tbpAnnotation=tbpAnnotation,
    type_mapping=step4_params.type_mapping, scaleFactors=scaleFactors, # scaleFactors=None,
    motifTypeDict=model.motifTypeDict, show_residuals=False,
    include_interactions=True
    )
#%%
all_predictions = predicted_data(
    tdm_cres, expAll_arr, tdm_cres.keys(), baseline_data,  
    [tf for tf in step2_homerTFs if tf != 'MYT1L'],
    # params=step1_params, result=step1_result, conditions=conditions,
    # params=step2_params, result=step2_result, conditions=conditions,
    params=step3_params, result=step3_result, conditions=conditions,
    ConsensusScore=ConsensusScore, tbpAnnotation=tbpAnnotation,
    # type_mapping=step1_params.type_mapping, scaleFactors=scaleFactors, #scaleMean=meanFactors,# scaleFactors=None,
    # type_mapping=step2_params.type_mapping, scaleFactors=scaleFactors,
    type_mapping=step3_params.type_mapping, scaleFactors=scaleFactors,
    motifTypeDict=model.motifTypeDict, show_residuals=False,
    include_interactions=True
    )
#%%
from it_step_comparison import compare_it_steps
# from it_step_comparison_pearson_r2 import compare_it_steps

summary = compare_it_steps(
    # results_dir       = '../baseline_infoTheory/progressive_fitting/minTF/41TFs/results/',# all results_*.pkl in one dir
    results_dir       = '../baseline_infoTheory/progressive_fitting/minTF/41TFs/collapsedBCexp_results/',
    all_tdm_cres      = tdm_cres,                  # full-dataset motif annotation
    all_expression    = expAll, #expDF,                 # dict {eid: {cond: val}}
    all_element_ids   = list(expAll.keys()),
    conditions        = conditions,
    baseline_data     = baseline_data,             # global per-element RFP baseline
    ConsensusScore    = ConsensusScore,
    tbpAnnotation     = tbpAnnotation,
    scaleFactors      = scaleFactors,              # or None
    motifTypeDict     = model.motifTypeDict,
    include_interactions = True,
    save_fig_path     = None, # 'it_comparison.png',
    exclude_rfp       = False,                     # True once hold-out is in place
)
#%%
from plot_predictions_multiTF_RFPbase_v3 import analyze_model_results, calculate_predicted_values
# from plot_predictions_IT_step0 import analyze_model_results, calculate_predicted_values
predicted_data = analyze_model_results(
        subset_params=step2_params,
        subset_result=result,
        # tdm_cres=step0_tdm_cres,
        # tdm_cres=step1_tdm_cres,
        # tdm_cres=step2_tdm_cres,
        tdm_cres=step3_tdm_cres, #step2_tdm_cres, #tdm_cres,
        # tdm_cres=step4_tdm_cres,
        # tdm_cres=tdm_cres_filtered,
        # subset_expression=filtered_expression,
        # subset_expression=expr_step0_arr,
        # subset_expression=expr_step1_arr,
        # subset_expression=expr_step2_arr,
        subset_expression=expr_step3_arr, #expr_step2_arr, #expr_step1_arr, #expArr, #subset_motif_exp,
        # subset_expression=expr_step4_arr,
        # subset_expression=rfpArr, #expArr[:,0].reshape(expArr.shape[0],1), # for IT RFP fit only
        # subset_ids=filtered_ids,
        # subset_ids=list(step0_IDs),
        # subset_ids=list(step1_IDs),
        # subset_ids=list(step2_IDs),
        subset_ids=list(step3_IDs), #expr_step3.keys(),  #expr_step2.keys(),  #expr_step1.keys(), #scaled_expression_dict_transformed.keys(), #subset_motif_ids,
        # subset_ids=list(step4_IDs),
        conditions=conditions,
        # conditions=['RFP'],
        # baseline_data=step0_baseline_data, #baseline_data,
        # baseline_data=step1_baseline_data,
        # baseline_data=step2_baseline_data,
        baseline_data=step3_baseline_data,
        # baseline_data=step4_baseline_data,
        ConsensusScore=ConsensusScore,
        tbpAnnotation=tbpAnnotation,
        type_mapping=results['params'].type_mapping, #type_mapping,
        scaleFactors=None,
        motifTypeDict=model.motifTypeDict,
        # homer_tfs= [tf for tf in step0_homerTFs if tf != 'MYT1L'],
        # homer_tfs= [tf for tf in step1_homerTFs if tf != 'MYT1L'],
        # homer_tfs= [tf for tf in step2_homerTFs if tf != 'MYT1L'],
        homer_tfs= [tf for tf in step3_homerTFs if tf != 'MYT1L'], #[tf for tf in tf_families if tf != 'MYT1L'], #fitter.homer_tfs,
        # homer_tfs= [tf for tf in step4_homerTFs if tf != 'MYT1L'],
        # save_fig_path=f'{save_prefix}_predictions.png',
        show_residuals=False,  # Add residual plots
        # scale_mode='None'
        include_interactions=True
    )

#%%
from get_best_worst_predictions import get_best_worst_elements, print_best_worst_summary, export_best_worst_elements

# Get best/worst elements
best_worst = get_best_worst_elements(
    predicted_data,      # From your analyze_model_results() call
    expArr,             # Your observed expression array
    subset_motif_ids,   # Your element IDs
    conditions,
    n=15,               # Number of best/worst to identify
    metric='rmse'       # Can also use 'mae' or 'r2'
)

# Print summary
print_best_worst_summary(best_worst, n=15)

# Export to files
# export_best_worst_elements(best_worst, output_prefix='4motif_results')

# Get the IDs directly
best_ids = best_worst['best_elements']['element_id'].tolist()
worst_ids = best_worst['worst_elements']['element_id'].tolist()

#%%
# Compare Cython vs Python predictions for 5 elements
from parameter_converter_multitf import ParameterConverter_MultiTF
from TDMmodel_MultiTF import TDMmodel_MultiTF
import tdm_core_multitf_crossplatform as cython_engine

converter = ParameterConverter_MultiTF(
    conditions=results['conditions'],
    homer_tfs=results['homer_tfs'],
    type_mapping=results['params'].type_mapping
)
params = results['params']
param_arrays = converter.params_to_arrays(params)

for eid in list(step1_tdm_cres.keys())[:15]:
    motif = tdm_cres[eid]
    for cond in ['RFP', 'bin1-1', 'bin2-3']:
        cond_idx = converter.condition_to_idx[cond]
        numeric_types = np.array([int(t) if not isinstance(t, str) else params.type_mapping.get(t, 0)
                                   for t in motif['cre_array']], dtype=np.int32)
        cy_pred = cython_engine.calculate_all_binding_states_multitf(
            np.array(motif['positions'], dtype=np.int32),
            numeric_types,
            param_arrays['motif_binding_energies'],
            param_arrays['tf_concentration_effects'][cond_idx],
            param_arrays['pol_recruitment_energies'][cond_idx],
            param_arrays['tf_pol_interactions'],
            param_arrays['homotypic_coop_strengths'],
            param_arrays['heterotypic_coop_matrix'],
            param_arrays['distance_decay'],
            param_arrays.get('tss_proximity_strengths'),
            0.0,  # baseline
            param_arrays['type_to_tf_map'],
            True  # include_interactions
        )
        py_pred = TDMmodel_MultiTF.calculate_all_binding_states(
            motif['positions'], motif['cre_array'], params, cond,
            step1_baseline_data, eid, tbpAnnotation, ConsensusScore,
            type_mapping=type_mapping, include_interactions=True
        )
        print(f"{eid[:30]} | {cond}: Cython={cy_pred:.4f}, Python={py_pred:.4f}")


#%%
params = results['params']
type_mapping = params.type_mapping
homer_tfs = results['homer_tfs']

print("Fitted HOMER TF binding energies:")
for tf in sorted(homer_tfs):
    for strand in ['plus', 'minus']:
        key = f'{tf}_{strand}'
        code = type_mapping.get(key)
        if code is not None and code in params.motif_binding_energies:
            be = params.motif_binding_energies[code]
            pi = params.tf_polymerase_interactions[code]
            print(f"  {key:<25}: G_bind={be:+.3f}  G_pol={pi:+.3f}  sum={be+pi:+.3f}")

print("\nFitted HOMER TF concentrations:")
for tf in sorted(homer_tfs):
    conc = params.homer_tf_concentrations.get(tf, 0.0)
    print(f"  {tf:<20}: ln[conc]={conc:+.3f}  (effective weight = {conc:+.3f})")

print("\nFitted MYT1L parameters:")
for t in sorted(params.motif_types):
    be = params.motif_binding_energies[t]
    pi = params.tf_polymerase_interactions[t]
    print(f"  type {t}: G_bind={be:+.3f}  G_pol={pi:+.3f}")

#%%
# import pickle
from plot_bayesian_predictions_cython_v2 import (
    bayesian_predict_cython_batch,
    plot_bayesian_obs_vs_pred,
    analyze_bayesian_results,
)
#%%
# Load data dict + samples
with open('data_dict_WT.pkl', 'rb') as fh:
    data_dict = pickle.load(fh)
with open('nonMYT1L_TFs/bayes_results/nuts/WT_nuts_samples.pkl', 'rb') as fh:
    samples = pickle.load(fh)
# Load the family_ids saved by run_nuts()
with open('nonMYT1L_TFs/bayes_results/nuts/WT_nuts_extra_fields.pkl', 'rb') as fh:
    extra = pickle.load(fh)
family_ids = extra['family_ids']
#%%
# Full analysis (predict + plot + stats)
results = analyze_bayesian_results(
    samples, data_dict,
    n_draws=200,
    family_ids=family_ids,  # ← auto-subsets data_dict
    save_fig_path=None, #'bayesian_obs_vs_pred_cython.png',
    show_residuals=False, #True,
)
#%%
from subset_IT_for_bayesian_comparison import (
    subset_it_data_for_families, analyze_it_subset,
)

it_sub = subset_it_data_for_families(
    family_ids, data_dict,
    list(tdm_cres.keys()), expAll_arr,
    step3_tdm_cres, step3_baseline_data,
)

it_predicted = analyze_it_subset(
    it_sub,
    params=step3_params, result=step3_result,
    conditions=conditions,
    type_mapping=step3_params.type_mapping,
    scaleFactors=step3_scaleFactors,
    homer_tfs=[tf for tf in step3_homerTFs if tf != 'MYT1L'],
    save_fig_path=None, #'IT_step2_bayesian_families.png',
    show_residuals=False,
)

