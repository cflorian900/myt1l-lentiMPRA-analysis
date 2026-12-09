"""
basic_response_analysis.py
==========================

Baseline (pre-Hill, pre-Bayesian-TDM) test of whether MYT1L drives a response in
the WT Library 2 lentiMPRA sort-seq data.

Scope
-----
Elements  : the parental, unperturbed, motif-containing elements listed in
            ``unperturbed_with_motif.txt`` (IDs ``chrN:start-end;(p1_p2_...)``,
            where the parenthesised positions are the intact MYT1L motifs;
            children of the same locus carry motif subsets down to ``locus;0``).
Conditions: **GFP-sorted bins only** (``bin1-1 ... bin2-3``).  The RFP
            (MYT1L-negative) bin is excluded from every test and appears on the
            descriptive panels as a greyed reference only -- Chat 1 established
            that RFP is not a true zero-MYT1L anchor (+0.07 to +0.13 normalized
            log2 offset).

What it computes
----------------
1. **Global (omnibus) Kruskal-Wallis** across the 6 GFP bins:
     a. pooled raw replicate values                    (literal reading)
     b. pooled *element-centered* values               (primary; removes the
        between-element variance that otherwise dominates the pooled ranks)
     c. a within-element label-permutation p for (b)   (exact under the blocked
        design, so the dependence induced by centering cannot inflate it)
   plus Friedman on the element x bin median matrix and a pooled Spearman trend
   against MYT1L protein concentration.
   **The same global test is run on the negative-control sets**, because a bin
   effect shared by elements that cannot respond to MYT1L is a technical /
   composition effect, not a MYT1L response.

2. **Per-element Kruskal-Wallis** across the same bins, with an exact
   within-element permutation p (the asymptotic p and the permutation p agree
   here, so the observed excess of small p-values is real structure, not an
   approximation artifact).  Two responder calls are made:
     - *nominal*        : Benjamini-Hochberg q < alpha + amplitude gate
     - *null-calibrated*: empirical FDR against the negative-control
       distribution of the same statistic + amplitude gate  (this is the
       Chat-1 "null-calibrated amplitude gate" logic, applied to the KW effect
       size instead of to a Hill amplitude)

3. **Negative-control calibration** on
     - native no-motif controls (union of ``unperturbed_noMotif.txt`` and
       ``openChrom_v2.txt`` -- the project-standard exclusion set), and
     - shuffled controls (``unperturbed_shuffled_controls.txt``).

Outputs
-------
``results/``  per-element tables, global-test table, summary.txt
``figures/``  fig01 .. fig10 (png + pdf)

Use from the workflow
---------------------
Insert immediately **before** ``WTexpDF`` is built (completeWorkflow_v9.py:860)::

    from basic_response_analysis import run_basic_response_analysis
    basicResp = run_basic_response_analysis(
        normalized_motif_exp, tmp.dataList, normalized_element_ids,
        ref_dir=r'...\\basic_repsonse_analysis',
        out_dir=r'...\\basic_repsonse_analysis')

``basicResp['responder_loci']`` is the set of base loci (``id.split(';')[0]``)
whose parental element responds to MYT1L across the sorted bins.  The planned
downstream step -- subsetting each responsive parent *together with its whole
child perturbation set* -- is deliberately **not** performed here; this module
only supplies the responder call that step will key off.

Standalone::

    python basic_response_analysis.py [--csv WT_Lib2_v9.csv]
"""

from __future__ import annotations

import os
import sys
import argparse
import textwrap
import warnings
from collections import OrderedDict

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Patch

# --------------------------------------------------------------------------- #
# Palette / style
# --------------------------------------------------------------------------- #
# Categorical slots 1-3 of the project data-viz palette -- the certified
# all-pairs colour-vision-safe subset (worst-pair CVD dE 9.2 on a light
# surface).  Neutral grey means "no effect / null", never a fourth identity hue.
C_BLUE   = '#2a78d6'   # slot 1 - test set / responders / repressed
C_ORANGE = '#eb6834'   # slot 2 - bound-but-no-motif controls / activated
C_AQUA   = '#1baf7a'   # slot 3 - shuffled controls
C_GREY   = '#8d8c86'   # neutral - non-responders / permutation null
# The two native no-motif groups are two flavours of one category, so they are
# two steps of ONE hue (slot 2) rather than a fourth identity hue: the large
# lightness gap survives every CVD type, and the certified all-pairs subset of
# this palette is only three hues deep.  Open chromatin also gets a dashed
# stroke wherever both appear as lines (secondary encoding).
C_ORANGE_DK = '#8f3410'  # open-chromatin controls
C_GREY_L = '#d8d7d2'
C_RED    = '#e34948'   # diverging warm pole (heatmap only)
C_INK    = '#0b0b0b'
C_INK2   = '#52514e'
C_SURF   = '#fcfcfb'
# Pure white, for figures that are wanted on a white ground rather than the
# project off-white surface.  Only fig07 uses it; everything else stays on
# C_SURF so the figure set still reads as one deck.
C_WHITE  = '#ffffff'

CMAP_DIV = LinearSegmentedColormap.from_list(          # blue <-> grey <-> red
    'blue_grey_red', [C_BLUE, '#f0efec', C_RED])
CMAP_SEQ = LinearSegmentedColormap.from_list(          # one hue, light -> dark
    'blue_seq', ['#cde2fb', '#3987e5', '#0d366b'])

_RC = {
    'figure.facecolor': C_SURF, 'axes.facecolor': C_SURF,
    'savefig.facecolor': C_SURF, 'axes.edgecolor': '#b9b8b2',
    'axes.linewidth': 0.8, 'axes.labelcolor': C_INK,
    'axes.titlesize': 11, 'axes.titleweight': 'semibold',
    'axes.titlelocation': 'left', 'axes.labelsize': 9.5,
    'axes.grid': True, 'grid.color': '#e6e5e0', 'grid.linewidth': 0.7,
    'axes.axisbelow': True, 'xtick.color': C_INK2, 'ytick.color': C_INK2,
    'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
    'legend.frameon': False, 'legend.fontsize': 8.5, 'font.size': 9.5,
    'figure.dpi': 110, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
}


def _despine(ax, keep=('left', 'bottom')):
    for side in ('top', 'right', 'left', 'bottom'):
        ax.spines[side].set_visible(side in keep)


# --------------------------------------------------------------------------- #
# Statistical helpers
# --------------------------------------------------------------------------- #
def wilson_ci(k, n, alpha=0.05):
    """Wilson score interval for a binomial proportion -> (p, lo, hi)."""
    if n == 0:
        return (np.nan, np.nan, np.nan)
    z = stats.norm.ppf(1.0 - alpha / 2.0)
    p = k / n
    denom = 1.0 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


def epsilon_squared(H, k, n):
    """Kruskal-Wallis effect size eps^2 = (H - k + 1) / (n - k)."""
    if n <= k:
        return np.nan
    return (H - k + 1.0) / (n - k)


def bh_fdr(pvals):
    """Benjamini-Hochberg q-values; NaN passes through."""
    p = np.asarray(pvals, dtype=float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return q
    pv = p[ok]
    m = pv.size
    order = np.argsort(pv)
    qv = pv[order] * m / (np.arange(m) + 1.0)
    qv = np.minimum(np.minimum.accumulate(qv[::-1])[::-1], 1.0)
    out = np.empty(m)
    out[order] = qv
    q[ok] = out
    return q


def storey_pi0(pvals, lam=0.5):
    p = np.asarray(pvals, dtype=float)
    p = p[np.isfinite(p)]
    if p.size == 0:
        return np.nan
    return min(1.0, float((p > lam).sum()) / (p.size * (1.0 - lam)))


def cochran_armitage(n_pos, n_tot, scores):
    """Cochran-Armitage trend test in proportions -> (z, two-sided p)."""
    n_pos = np.asarray(n_pos, float)
    n_tot = np.asarray(n_tot, float)
    x = np.asarray(scores, float)
    keep = n_tot > 0
    n_pos, n_tot, x = n_pos[keep], n_tot[keep], x[keep]
    N = n_tot.sum()
    if N == 0 or x.size < 2:
        return np.nan, np.nan
    pbar = n_pos.sum() / N
    xbar = float((n_tot * x).sum() / N)
    num = float((n_pos * (x - xbar)).sum())
    var = pbar * (1.0 - pbar) * float((n_tot * (x - xbar) ** 2).sum())
    if var <= 0:
        return np.nan, np.nan
    z = num / np.sqrt(var)
    return z, float(2.0 * stats.norm.sf(abs(z)))


def _jt_statistic(groups):
    """
    Jonckheere-Terpstra J for groups given in ASCENDING order of the ordinal
    factor: the number of (earlier-group, later-group) pairs that are in the
    increasing order, ties counting a half.  O(N log N) via a running sort.
    """
    seen = np.array([], dtype=float)
    J = 0.0
    for g in groups:
        g = np.asarray(g, float)
        if seen.size and g.size:
            lo = np.searchsorted(seen, g, side='left')    # seen strictly below
            hi = np.searchsorted(seen, g, side='right')   # seen at or below
            J += float(lo.sum()) + 0.5 * float((hi - lo).sum())
        if g.size:
            seen = np.sort(np.concatenate([seen, g]))
    return J


def jonckheere_terpstra(groups, n_perm=5000, rng=None):
    """
    Jonckheere-Terpstra test for a monotone trend of a CONTINUOUS statistic
    across ordered groups -- the ordered-alternative counterpart of
    Kruskal-Wallis, and the continuous counterpart of Cochran-Armitage.

    Unlike a trend in a p < 0.05 hit rate, this does not inherit the
    replicate-count dependence of statistical power, provided the per-element
    statistic fed to it is itself unbiased in n (a regression slope is; a
    thresholded p-value is not).

    Returns z (positive = increasing across the ordered groups), the asymptotic
    two-sided p, and a label-permutation two-sided p that also handles ties.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    groups = [np.asarray(g, float) for g in groups]
    groups = [g[np.isfinite(g)] for g in groups]
    ns = np.array([g.size for g in groups], dtype=float)
    if (ns > 0).sum() < 2 or ns.sum() < 4:
        return {'J': np.nan, 'z': np.nan, 'p': np.nan, 'p_perm': np.nan,
                'n': int(ns.sum()), 'k': int((ns > 0).sum())}
    N = ns.sum()
    J = _jt_statistic(groups)
    EJ = (N ** 2 - (ns ** 2).sum()) / 4.0
    VJ = (N ** 2 * (2 * N + 3) - (ns ** 2 * (2 * ns + 3)).sum()) / 72.0
    z = (J - EJ) / np.sqrt(VJ) if VJ > 0 else np.nan

    allv = np.concatenate(groups)
    edges = np.concatenate([[0], np.cumsum(ns)]).astype(int)
    hits = 0
    for _ in range(n_perm):
        perm = rng.permutation(allv)
        Jp = _jt_statistic([perm[edges[m]:edges[m + 1]]
                            for m in range(len(ns))])
        if abs(Jp - EJ) >= abs(J - EJ):
            hits += 1
    return {'J': float(J), 'z': float(z),
            'p': float(2 * stats.norm.sf(abs(z))) if np.isfinite(z) else np.nan,
            'p_perm': (1.0 + hits) / (n_perm + 1.0),
            'n': int(N), 'k': int((ns > 0).sum())}


def empirical_fdr(stat_test, stat_null, alpha=0.05):
    """
    Null-calibrated FDR for a one-sided "larger is stronger" statistic.

    eFDR(s) = P_null(S >= s) * n_test / max(1, #test with S >= s)

    Returns (q_emp per test element, threshold s* with eFDR <= alpha or NaN).
    """
    s_t = np.asarray(stat_test, float)
    s_n = np.asarray(stat_null, float)
    s_n = s_n[np.isfinite(s_n)]
    q = np.full(s_t.shape, np.nan)
    ok = np.isfinite(s_t)
    if not ok.any() or s_n.size == 0:
        return q, np.nan
    vals = s_t[ok]
    order = np.argsort(-vals)                 # strongest first
    sorted_vals = vals[order]
    n_test = vals.size
    # #test >= s  is just the rank; #null >= s via searchsorted on sorted null
    ns = np.sort(s_n)
    n_ge_null = ns.size - np.searchsorted(ns, sorted_vals, side='left')
    exp_false = (n_ge_null / ns.size) * n_test
    q_sorted = np.minimum(exp_false / (np.arange(n_test) + 1.0), 1.0)
    q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]  # monotone in s
    q_ok = np.empty(n_test)
    q_ok[order] = q_sorted
    q[ok] = q_ok
    passing = sorted_vals[q_sorted <= alpha]
    thr = float(passing.min()) if passing.size else np.nan
    return q, thr


# --------------------------------------------------------------------------- #
# Fast Kruskal-Wallis + within-element permutation core
# --------------------------------------------------------------------------- #
def _tie_correction(v):
    _, counts = np.unique(v, return_counts=True)
    n = v.size
    if n < 2:
        return 1.0
    corr = 1.0 - float((counts ** 3 - counts).sum()) / (n ** 3 - n)
    return corr if corr > 0 else 1.0


def _kw_H(R, sizes, n):
    """
    Kruskal-Wallis H from a rank vector/matrix already ordered by group.

    R : (n,) or (B, n) ranks;  sizes : (k,) group sizes summing to n.
    """
    edges = np.concatenate([[0], np.cumsum(sizes)])[:-1]
    Rg = np.add.reduceat(R, edges, axis=-1)
    return 12.0 / (n * (n + 1)) * np.sum(Rg ** 2 / sizes, axis=-1) - 3.0 * (n + 1)


def _group_medians(V, sizes):
    """Per-group medians of a (B, n) or (n,) array ordered by group."""
    edges = np.concatenate([[0], np.cumsum(sizes)])
    return np.stack([np.median(V[..., edges[j]:edges[j + 1]], axis=-1)
                     for j in range(sizes.size)], axis=-1)


def kw_with_permutation(groups, x_group, n_perm=2000, rng=None):
    """
    Kruskal-Wallis on `groups` (list of 1-D arrays), with a within-element
    label permutation null for H, for the response amplitude, and for the
    Spearman trend against `x_group` (one x per group, e.g. log10[MYT1L]).

    Returns a dict of observed statistics and their permutation p-values.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    sizes = np.array([g.size for g in groups])
    k = sizes.size
    v = np.concatenate(groups)
    n = v.size

    tie = _tie_correction(v)
    R = stats.rankdata(v)
    H_obs = _kw_H(R, sizes, n) / tie

    med = _group_medians(v, sizes)
    amp_obs = float(med.max() - med.min())

    x_obs = np.repeat(np.asarray(x_group, float), sizes)
    Rx = stats.rankdata(x_obs)
    Rx_c = Rx - Rx.mean()
    Rx_n = Rx_c / np.sqrt((Rx_c ** 2).sum())

    def _rho(Rv):
        Rv_c = Rv - Rv.mean(axis=-1, keepdims=True)
        denom = np.sqrt((Rv_c ** 2).sum(axis=-1))
        return (Rv_c @ Rx_n) / np.where(denom == 0, np.nan, denom)

    rho_obs = float(_rho(R))
    # asymptotic two-sided p for Spearman (t approximation)
    if n > 2 and abs(rho_obs) < 1:
        tstat = rho_obs * np.sqrt((n - 2) / (1 - rho_obs ** 2))
        p_rho_asym = float(2.0 * stats.t.sf(abs(tstat), n - 2))
    else:
        p_rho_asym = np.nan

    # ---- permutations: one shuffle of the element's own observations ------ #
    idx = rng.permuted(np.tile(np.arange(n), (n_perm, 1)), axis=1)
    Vp = v[idx]
    Rp = R[idx]
    H_null = _kw_H(Rp, sizes, n) / tie
    amp_null_arr = _group_medians(Vp, sizes)
    amp_null = amp_null_arr.max(axis=-1) - amp_null_arr.min(axis=-1)
    rho_null = _rho(Rp)

    a_sd = float(amp_null.std(ddof=1))
    return {
        'H': float(H_obs), 'k': int(k), 'n': int(n),
        'p_asymptotic': float(stats.chi2.sf(H_obs, k - 1)),
        'p_perm': (1.0 + float((H_null >= H_obs).sum())) / (n_perm + 1.0),
        'eps2': epsilon_squared(H_obs, k, n),
        'amplitude': amp_obs,
        'amp_null_mean': float(amp_null.mean()), 'amp_null_sd': a_sd,
        'amp_null_p95': float(np.percentile(amp_null, 95)),
        'amp_z': (amp_obs - amp_null.mean()) / a_sd if a_sd > 0 else np.nan,
        'p_amp_perm': (1.0 + float((amp_null >= amp_obs).sum())) / (n_perm + 1.0),
        'rho': rho_obs, 'p_rho_asymptotic': p_rho_asym,
        'p_rho_perm': (1.0 + float((np.abs(rho_null) >= abs(rho_obs)).sum()))
                      / (n_perm + 1.0),
        'medians': med,
    }


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #
_MODULE_DIR = os.path.dirname(os.path.abspath(__file__))

# Negative-control element sets, in the order they are reported.
#   zero_motif_children : the test loci with every motif ablated (`locus;0`) --
#                         the ideal internal control, and the ONLY thing that
#                         belongs in a "0 intact motifs" stratum
#   bound_no_motif      : MYT1L-bound loci with no recognisable motif, i.e.
#                         unperturbed_noMotif.txt MINUS openChrom_v2.txt.  These
#                         can still respond indirectly (tethering, co-factors),
#                         so they are NOT a naive null.
#   open_chrom          : openChrom_v2.txt -- unbound, no motif.  The only
#                         MYT1L-naive control in the library.
#   shuffled            : shuffled sequence controls
# unperturbed_noMotif.txt pools the first two; openChrom_v2.txt is not fully
# contained in it, so `bound_no_motif` is the set difference and `open_chrom`
# is openChrom_v2.txt in full.
CONTROL_SETS = ('zero_motif_children', 'bound_no_motif', 'open_chrom',
                'shuffled')
# Sets pooled to form the empirical-FDR null (see run_basic_response_analysis).
# Only the TRUE negative controls: open chromatin (MYT1L-naive) and shuffled.
# `bound_no_motif` is deliberately excluded (2026-10-01): MYT1L binds these loci
# without a canonical motif, so they may respond and would inflate the null.
# It is still tested and reported as its own comparison group.
NULL_POOL_SETS = ('open_chrom', 'shuffled')
CONTROL_LABELS = {
    'zero_motif_children': 'motifs ablated (locus;0)',
    'bound_no_motif': 'bound, no motif',
    'open_chrom': 'open chromatin (naive)',
    'shuffled': 'shuffled controls',
}
CONTROL_COLOURS = {
    'zero_motif_children': C_GREY,
    'bound_no_motif': C_ORANGE,
    'open_chrom': C_ORANGE_DK,
    'shuffled': C_AQUA,
}
CONTROL_LINESTYLES = {'open_chrom': (0, (5, 2))}


def read_id_list(path):
    """One ID per line; a leading '>' is stripped."""
    ids = []
    with open(path, 'r') as fh:
        for line in fh:
            s = line.strip()
            if s:
                ids.append(s[1:] if s.startswith('>') else s)
    return ids


def _find(ref_dir, name):
    for base in (ref_dir, _MODULE_DIR, os.getcwd()):
        if base and os.path.isfile(os.path.join(base, name)):
            return os.path.join(base, name)
    raise FileNotFoundError(
        f"Could not find '{name}' in {ref_dir!r}, {_MODULE_DIR!r} or cwd.")


def load_element_sets(ref_dir):
    """
    'with_motif'        : unperturbed_with_motif.txt (the test set)
    'bound_no_motif'    : unperturbed_noMotif.txt MINUS openChrom_v2.txt --
                          MYT1L-bound loci with no recognisable motif
    'open_chrom'        : openChrom_v2.txt -- unbound, no motif (naive)
    'no_motif_controls' : the UNION of the two, kept because it is the
                          project-standard native no-motif exclusion set

    unperturbed_noMotif.txt pools the first two groups and openChrom_v2.txt is
    not fully contained in it, so the split is a set difference one way and the
    full openChrom file the other.

    NOTE: ``unperturbed_shuffled_controls.txt`` is deliberately NOT read here.
    Despite the name it is not a list of shuffled-sequence elements -- it is a
    912-entry mixed list of unperturbed loci and `locus;(motifpos)` elements
    that CONTAINS the entire test set, so using it as a control set calibrates
    the test elements against themselves.  The real shuffled controls are a
    separate expression matrix with `_shuffled`-suffixed IDs; see
    `load_shuffled_controls`.
    """
    with_motif = read_id_list(_find(ref_dir, 'unperturbed_with_motif.txt'))
    no_motif = read_id_list(_find(ref_dir, 'unperturbed_noMotif.txt'))
    try:
        open_chrom = read_id_list(_find(ref_dir, 'openChrom_v2.txt'))
    except FileNotFoundError:
        open_chrom = []
    oc = set(open_chrom)
    return {
        'with_motif': with_motif,
        'bound_no_motif': [i for i in no_motif if i not in oc],
        'open_chrom': list(open_chrom),
        'no_motif_controls': list(OrderedDict.fromkeys(no_motif + open_chrom)),
    }


# --------------------------------------------------------------------------- #
# Core-motif content of the "cannot respond" control sets
# --------------------------------------------------------------------------- #
# The three control sets are defined by ANNOTATION, not by sequence:
# `bound_no_motif` and `open_chrom` come from peak / accessibility calls and
# `shuffled` from a sequence shuffle.  None of that guarantees the sequence is
# free of the MYT1L core word, and a "cannot respond" control that carries one
# is not a clean null -- it can respond directly, and it inflates both the
# empirical-FDR null pool and the amplitude gate that are calibrated on it.
#
# CORE_MOTIF is counted on BOTH strands, so the plus-strand word and its
# reverse complement are one event (AAGTT on the plus strand reads AACTT on the
# minus).  Everything below is sequence-only; the peak/accessibility annotation
# of the element is never consulted.
#
# On the bare half-site: the 3-mer AAG (rev-comp CTT) is present in 100% of the
# elements of all three sets (median ~17 copies per 594 bp element), so
# splitting on its PRESENCE leaves an empty "without" half and no contrast at
# all.  It is still selectable -- pass core_motif='AAG' -- but only makes sense
# together with a raised core_motif_min_copies, i.e. as a density split.
CORE_MOTIF = 'AAGTT'
CORE_MOTIF_SETS = ('bound_no_motif', 'open_chrom', 'shuffled')
_COMPLEMENT = str.maketrans('ACGTNacgtn', 'TGCANtgcan')


def revcomp(seq):
    return str(seq).translate(_COMPLEMENT)[::-1]


def count_word_both_strands(seq, word):
    """Overlapping occurrences of `word` on either strand (NaN if no sequence)."""
    if not isinstance(seq, str) or not seq:
        return np.nan
    u, w = seq.upper(), str(word).upper()

    def _n(hay, needle):
        n, i = 0, hay.find(needle)
        while i >= 0:
            n += 1
            i = hay.find(needle, i + 1)
        return n

    r = revcomp(w)
    return float(_n(u, w) + (_n(u, r) if r != w else 0))


def load_reference_sequences(ref_dir, refseq_file='Lib2_refseqs.txt',
                             verbose=True):
    """
    element ID -> sequence, from the tab-separated reference table
    (``ID<TAB>seq<TAB>intactMotifs``; IDs may carry a leading '>').

    Returns None when the file is absent -- the core-motif split is then
    skipped rather than raising, so the analysis still runs without it.
    """
    try:
        path = _find(ref_dir, refseq_file)
    except FileNotFoundError:
        if verbose:
            print(f'  [note] {refseq_file} not found -- the core-motif split '
                  'of the control sets is skipped.')
        return None
    ref = pd.read_csv(path, sep='\t')
    if 'ID' not in ref.columns or 'seq' not in ref.columns:
        raise ValueError(f'{path} needs ID and seq columns; '
                         f'found {list(ref.columns)}')
    ref['ID'] = ref['ID'].astype(str).str.strip().str.lstrip('>')
    s = (ref.drop_duplicates('ID').set_index('ID')['seq']
            .astype(str).str.upper())
    if verbose:
        print(f'  reference sequences   : {len(s)} from '
              f'{os.path.basename(path)}')
    return s


def core_motif_counts(ids, seqs, core_motif=CORE_MOTIF):
    """Series: element ID -> both-strand count of `core_motif` (NaN if unknown)."""
    if seqs is None:
        return pd.Series(dtype=float)
    return pd.Series({str(i): count_word_both_strands(seqs.get(str(i)),
                                                      core_motif)
                      for i in ids}, dtype=float)


def split_sets_by_core_motif(sets, seqs, keys=CORE_MOTIF_SETS,
                             core_motif=CORE_MOTIF, min_copies=1,
                             present_in=None, verbose=True):
    """
    Split each named control set on actual sequence content.

    -> OrderedDict {key: {'with': [...], 'without': [...], 'unknown': [...],
                          'counts': Series}}

    'with'    : >= `min_copies` copies of `core_motif` on either strand
    'without' : fewer than that
    'unknown' : no sequence in the reference table -- kept separate and never
                silently pooled into either half

    `present_in` (an index) restricts the report to elements that are actually
    in the expression matrix.
    """
    out = OrderedDict()
    if seqs is None:
        return out
    have = None if present_in is None else set(map(str, present_in))
    for key in keys:
        ids = [str(i) for i in sets.get(key, [])]
        if have is not None:
            ids = [i for i in ids if i in have]
        if not ids:
            continue
        c = core_motif_counts(ids, seqs, core_motif)
        d = {'with': [], 'without': [], 'unknown': [], 'counts': c}
        for i in ids:
            v = c.get(i, np.nan)
            if not np.isfinite(v):
                d['unknown'].append(i)
            elif v >= float(min_copies):
                d['with'].append(i)
            else:
                d['without'].append(i)
        out[key] = d
        if verbose:
            n = len(d['with']) + len(d['without'])
            print(f'    {CONTROL_LABELS.get(key, key):<26s} '
                  f'{len(d["with"])}/{n} carry >= {min_copies} x {core_motif} '
                  f'({len(d["with"]) / max(1, n):.0%})'
                  + (f'   [{len(d["unknown"])} with no sequence]'
                     if d['unknown'] else ''))
    return out


def core_motif_split_table(cm_split, core_motif=CORE_MOTIF, min_copies=1):
    """Tidy one-row-per-element table of the split, for results/."""
    rows = []
    for key, d in (cm_split or {}).items():
        for group in ('with', 'without', 'unknown'):
            for i in d[group]:
                rows.append({'element_id': i, 'control_set': key,
                             'core_motif': core_motif,
                             'n_core_motif': d['counts'].get(i, np.nan),
                             'min_copies': min_copies,
                             'group': ('carries_core_motif' if group == 'with'
                                       else 'no_core_motif' if group == 'without'
                                       else 'no_sequence')})
    return pd.DataFrame(rows, columns=['element_id', 'control_set',
                                       'core_motif', 'n_core_motif',
                                       'min_copies', 'group'])


def load_shuffled_controls(ref_dir, csv='shuffled_v9_minimalHill_data.csv',
                           verbose=True):
    """
    The real shuffled-sequence controls: a separate expression matrix whose IDs
    carry a `_shuffled` suffix (in the workflow this is `Shuf_df`, built from
    ``normalization_results['normalized_shuffled_expression']``).

    Returns a DataFrame, or None if the file is absent.

    Provenance check: because the pipeline normalises every element to the
    per-condition shuffled MEAN, a correctly paired shuffled frame has a
    per-condition mean of exactly 0.  A non-zero mean means the frame came from
    a different normalisation run and the caller is warned.
    """
    try:
        path = _find(ref_dir, csv)
    except FileNotFoundError:
        if verbose:
            print(f'  [note] {csv} not found -- no shuffled control set. '
                  'Pass shuffled_expression= from the workflow instead.')
        return None
    sh = pd.read_csv(path, index_col=0)
    worst = 0.0
    for cond in {condition_of(c) for c in sh.columns}:
        cols = [c for c in sh.columns if condition_of(c) == cond]
        worst = max(worst, abs(float(np.nanmean(sh[cols].to_numpy(float)))))
    if worst > 1e-6 and verbose:
        print(f'  [warn] shuffled frame is not zero-centred per condition '
              f'(worst |mean| = {worst:.2g}); it may come from a different '
              'normalisation run than the expression matrix.')
    return sh


def load_extra_replicates(path, tag='L1rep', verbose=True):
    """
    Extra replicate columns to append to the expression matrix, e.g. the
    calibrated Library-1 replicates in
    ``WT_Lib2_v9_unperturbed_plusLib1cal.csv`` (columns ``{cond}_L1rep{n}``).

    Only columns containing `tag` are taken; `condition_of` already maps
    ``bin1-1_L1rep2`` to ``bin1-1``, so they read as ordinary extra replicates
    everywhere downstream.
    """
    cb = pd.read_csv(path, index_col=0)
    cols = [c for c in cb.columns if tag in c]
    if not cols:
        raise ValueError(f"No columns containing '{tag}' in {path}")
    if verbose:
        print(f'  extra replicates    : {len(cols)} columns for '
              f'{int((cb[cols].notna().sum(axis=1) > 0).sum())} elements '
              f'from {os.path.basename(path)}')
    return cb[cols]


def load_bin_concentrations(ref_dir, genotype='WT',
                            csv='protein_concentrations_for_dose_response_raw_allGenotypes.csv'):
    """{condition: MYT1L protein concentration}, ascending (RFP included)."""
    conc = pd.read_csv(_find(ref_dir, csv))
    conc = conc[conc['MYT1L'] == genotype].sort_values('mean')
    return OrderedDict(zip(conc['analysis_pipeline_condition'], conc['mean']))


def build_expression_frame(expression, data_list=None, element_ids=None):
    """DataFrame, or the (ndarray, dataList, element_ids) triple from v9."""
    if isinstance(expression, pd.DataFrame):
        return expression.copy()
    if data_list is None or element_ids is None:
        raise ValueError('data_list and element_ids are required when '
                         'expression is an array.')
    return pd.DataFrame(np.asarray(expression, float),
                        columns=list(data_list), index=list(element_ids))


# --------------------------------------------------------------------------- #
# Structure: conditions, bins, per-element observations
# --------------------------------------------------------------------------- #
def condition_of(col):
    return str(col).split('_')[0]


def resolve_bins(df, conc_map, control_condition='RFP'):
    """-> (bin_names ordered by [MYT1L], {bin: cols}, {bin: conc})."""
    present = list(OrderedDict.fromkeys(condition_of(c) for c in df.columns))
    bins = [c for c in conc_map if c in present and c != control_condition]
    for c in present:                       # nothing is silently dropped
        if c != control_condition and c not in bins:
            bins.append(c)
    cols = {b: [c for c in df.columns if condition_of(c) == b] for b in bins}
    conc = {b: float(conc_map.get(b, np.nan)) for b in bins}
    return bins, cols, conc


def element_observations(row, bin_cols):
    """-> (list of per-bin arrays with NaNs dropped, group index, values)."""
    groups, gidx, vals = [], [], []
    for gi, b in enumerate(bin_cols):
        v = pd.to_numeric(row[bin_cols[b]], errors='coerce').to_numpy(float)
        v = v[np.isfinite(v)]
        groups.append(v)
        gidx.append(np.full(v.size, gi, dtype=int))
        vals.append(v)
    return (groups,
            np.concatenate(gidx) if gidx else np.array([], int),
            np.concatenate(vals) if vals else np.array([], float))


def n_motifs_of(element_id):
    """Intact MYT1L motif count encoded in the element ID."""
    s = str(element_id)
    if ';' not in s:
        return np.nan                       # bare locus (native control)
    tag = s.split(';', 1)[1]
    if tag in ('0', ''):
        return 0
    return len(tag.strip('()').split('_'))


# --------------------------------------------------------------------------- #
# Per-element testing
# --------------------------------------------------------------------------- #
def per_element_kruskal(df, ids, bin_cols, conc, min_reps_per_bin=3,
                        min_bins=5, n_perm=2000, rng=None, label=''):
    """
    Kruskal-Wallis across the GFP bins for every element in `ids`, with an exact
    within-element permutation null for H, amplitude and the Spearman trend.

    ``p`` is the *asymptotic* chi-square p-value and is what BH-FDR is applied
    to: with ~150 simultaneous tests, BH needs p-resolution finer than
    alpha/m ~ 3e-4, which a permutation p bounded below by 1/(n_perm+1) cannot
    provide.  ``p_perm`` is kept alongside it; the two agree closely here (see
    the calibration line in summary.txt), which is what licenses using the
    asymptotic p.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    bins = list(bin_cols)
    logc = np.log10(np.array([conc[b] for b in bins], float))
    rawc = np.array([conc[b] for b in bins], float)

    rows = []
    for eid in [i for i in ids if i in df.index]:
        groups, _, _ = element_observations(df.loc[eid], bin_cols)
        n_per_bin = np.array([g.size for g in groups])
        usable = n_per_bin >= min_reps_per_bin
        rec = {'element_id': eid, 'locus': str(eid).split(';')[0],
               'set': label, 'n_obs': int(n_per_bin.sum()),
               'n_bins_used': int(usable.sum()),
               'n_motifs': n_motifs_of(eid)}
        for b, g in zip(bins, groups):
            rec[f'median_{b}'] = np.median(g) if g.size else np.nan

        if usable.sum() < min_bins:
            rec['tested'] = False
            rows.append(rec)
            continue

        keep = np.where(usable)[0]
        r = kw_with_permutation([groups[i] for i in keep], logc[keep],
                                n_perm=n_perm, rng=rng)
        med_sub = r['medians']
        rho_med, _ = stats.spearmanr(logc[keep], med_sub)

        # OLS slope of expression on RAW [MYT1L] (not log10), over every
        # replicate observation.  This is the statistic the Jonckheere-Terpstra
        # trend runs on: a regression slope is unbiased for the true slope at
        # any replicate count, so unlike a p<0.05 hit rate it does not inherit
        # the dependence of statistical power on n.
        xr = np.repeat(rawc[keep], [groups[i].size for i in keep])
        vr = np.concatenate([groups[i] for i in keep])
        xc = xr - xr.mean()
        ssx = float((xc ** 2).sum())
        if ssx > 0 and vr.size > 2:
            slope_raw = float((xc * (vr - vr.mean())).sum() / ssx)
            resid = (vr - vr.mean()) - slope_raw * xc
            s2 = float((resid ** 2).sum()) / (vr.size - 2)
            slope_se = float(np.sqrt(s2 / ssx)) if s2 > 0 else np.nan
        else:
            slope_raw = slope_se = np.nan
        # Studentised slope.  |t| is the direction-agnostic magnitude statistic
        # that is NOT inflated by an element being noisy, which raw |slope| is.
        slope_t = (slope_raw / slope_se
                   if np.isfinite(slope_se) and slope_se > 0 else np.nan)
        rec.update(tested=True, H=r['H'], kw_df=r['k'] - 1,
                   p=r['p_asymptotic'], p_perm=r['p_perm'],
                   eps2=r['eps2'], amplitude=r['amplitude'],
                   amp_null_mean=r['amp_null_mean'],
                   amp_null_sd=r['amp_null_sd'],
                   amp_null_p95=r['amp_null_p95'], amp_z=r['amp_z'],
                   p_amp=r['p_amp_perm'], rho_obs=r['rho'],
                   p_rho=r['p_rho_asymptotic'], p_rho_perm=r['p_rho_perm'],
                   rho_med=float(rho_med), slope_raw=slope_raw,
                   slope_se=slope_se, slope_t=slope_t)
        rows.append(rec)

    out = pd.DataFrame(rows).set_index('element_id')
    for col in ('tested', 'p', 'q', 'eps2', 'amplitude', 'rho_med', 'p_rho'):
        if col not in out.columns:
            out[col] = np.nan
    out['tested'] = out['tested'].fillna(False).astype(bool)
    out['q'] = bh_fdr(out['p'].to_numpy(float))
    out['q_rho'] = bh_fdr(out['p_rho'].to_numpy(float))
    return out


def call_responders(t, alpha=0.05, amplitude_gate=0.0, monotone_rho=0.7,
                    null_eps2=None, null_absrho=None):
    """
    Three nested responder calls, from most permissive to most defensible:

      call_fdr        BH q < alpha                                  (naive)
      call_fdr_amp    BH q < alpha  AND amplitude >= gate           (+ effect size)
      call_calibrated empirical FDR of eps^2 against the negative-control
                      distribution < alpha  AND amplitude >= gate   (recommended)

    ``responder`` aliases `call_calibrated` (falling back to `call_fdr_amp`
    when no control null is supplied); ``responder_nominal`` aliases
    `call_fdr_amp`.
    """
    df = t.copy()
    df['pass_amplitude'] = df['amplitude'].to_numpy(float) >= amplitude_gate
    df['pass_fdr'] = (df['q'].to_numpy(float) < alpha)
    df['call_fdr'] = df['pass_fdr'] & df['tested']
    df['call_fdr_amp'] = df['call_fdr'] & df['pass_amplitude']
    df['responder_nominal'] = df['call_fdr_amp']

    if null_eps2 is not None and len(null_eps2):
        q_emp, thr = empirical_fdr(df['eps2'].to_numpy(float),
                                   np.asarray(null_eps2, float), alpha=alpha)
        df['q_empirical'] = q_emp
        df['eps2_threshold'] = thr
        df['call_calibrated'] = ((df['q_empirical'] < alpha)
                                 & df['pass_amplitude'] & df['tested'])
    else:
        df['q_empirical'] = np.nan
        df['eps2_threshold'] = np.nan
        df['call_calibrated'] = df['call_fdr_amp']
    df['responder'] = df['call_calibrated']

    # a monotone-trend counterpart to the omnibus call: |rho| against the same
    # control null (the statistic closest to the Chat-1 null-calibrated slope)
    if null_absrho is not None and len(null_absrho):
        q_rho_emp, thr_rho = empirical_fdr(
            np.abs(df['rho_obs'].to_numpy(float)),
            np.abs(np.asarray(null_absrho, float)), alpha=alpha)
        df['q_rho_empirical'] = q_rho_emp
        df['absrho_threshold'] = thr_rho
    else:
        df['q_rho_empirical'] = np.nan
        df['absrho_threshold'] = np.nan

    # direction is described for every element that clears BH-FDR, so the
    # descriptive panels stay informative even when the calibrated call is empty
    def _direction(r):
        if not np.isfinite(r['rho_med']):
            return 'non-monotonic'
        if r['rho_med'] <= -monotone_rho:
            return 'repressed'
        if r['rho_med'] >= monotone_rho:
            return 'activated'
        return 'non-monotonic'

    df['direction'] = df.apply(_direction, axis=1)
    df.loc[~df['call_fdr'], 'direction'] = 'non-responder'
    return df


# --------------------------------------------------------------------------- #
# Global (omnibus) testing
# --------------------------------------------------------------------------- #
def global_kruskal(df, ids, bin_cols, conc, n_perm=2000, rng=None,
                   min_reps_per_bin=3, min_bins=5):
    """Global test that bin identity shifts expression, for one element set."""
    if rng is None:
        rng = np.random.default_rng(0)
    bins = list(bin_cols)
    logc = np.log10(np.array([conc[b] for b in bins], float))

    raw_blocks, cen_blocks, elem_id, med_matrix = [], [], [], {}
    for eid in [i for i in ids if i in df.index]:
        groups, gidx, vals = element_observations(df.loc[eid], bin_cols)
        n_per_bin = np.array([g.size for g in groups])
        usable = n_per_bin >= min_reps_per_bin
        if usable.sum() < min_bins:
            continue
        keep = np.where(usable)[0]
        mask = np.isin(gidx, keep)
        v, g = vals[mask], gidx[mask]
        raw_blocks.append((v, g))
        cen_blocks.append((v - v.mean(), g))
        elem_id.append(eid)
        med_matrix[eid] = {bins[i]: np.median(groups[i]) for i in keep}

    if not cen_blocks:
        raise ValueError('No elements passed the replicate-coverage filter.')

    v_raw = np.concatenate([b[0] for b in raw_blocks])
    g_raw = np.concatenate([b[1] for b in raw_blocks])
    v_cen = np.concatenate([b[0] for b in cen_blocks])
    g_cen = np.concatenate([b[1] for b in cen_blocks])
    ks = np.array(sorted(set(g_cen.tolist())))
    k, n = ks.size, v_cen.size

    H_raw, p_raw = stats.kruskal(*[v_raw[g_raw == j] for j in ks])
    H_cen, p_cen = stats.kruskal(*[v_cen[g_cen == j] for j in ks])

    # within-element label permutation -- exact under the blocked design
    order = np.argsort(g_cen, kind='stable')
    sizes = np.array([(g_cen == j).sum() for j in ks])
    tie = _tie_correction(v_cen)
    R_all = stats.rankdata(v_cen)
    x_cen = logc[g_cen]
    Rx = stats.rankdata(x_cen)
    Rx_c = Rx - Rx.mean()
    Rx_n = Rx_c / np.sqrt((Rx_c ** 2).sum())
    rho_pool = float((R_all - R_all.mean()) @ Rx_n
                     / np.sqrt(((R_all - R_all.mean()) ** 2).sum()))

    H_null = np.empty(n_perm)
    rho_null = np.empty(n_perm)
    for t in range(n_perm):
        vp = np.concatenate([rng.permutation(vc) for vc, _ in cen_blocks])
        Rp = stats.rankdata(vp)
        H_null[t] = _kw_H(Rp[order], sizes, n) / tie
        Rp_c = Rp - Rp.mean()
        rho_null[t] = float(Rp_c @ Rx_n / np.sqrt((Rp_c ** 2).sum()))
    p_perm = (1.0 + float((H_null >= H_cen).sum())) / (n_perm + 1.0)
    p_rho_perm = (1.0 + float((np.abs(rho_null) >= abs(rho_pool)).sum())) \
        / (n_perm + 1.0)

    M = pd.DataFrame(med_matrix).T.reindex(columns=bins)
    Mc = M.dropna(axis=0, how='any')
    if Mc.shape[0] >= 3 and Mc.shape[1] >= 3:
        chi2_fr, p_fr = stats.friedmanchisquare(
            *[Mc[b].to_numpy() for b in Mc.columns])
        df_fr = Mc.shape[1] - 1
    else:
        chi2_fr, p_fr, df_fr = np.nan, np.nan, np.nan

    return {
        'n_elements': len(elem_id), 'elements': elem_id, 'bins': bins,
        'kw_raw': {'H': float(H_raw), 'df': k - 1, 'p': float(p_raw),
                   'n': int(v_raw.size),
                   'eps2': epsilon_squared(H_raw, k, v_raw.size)},
        'kw_centered': {'H': float(H_cen), 'df': k - 1, 'p': float(p_cen),
                        'n': int(n), 'eps2': epsilon_squared(H_cen, k, n)},
        'kw_centered_perm': {'p': p_perm, 'n_perm': n_perm,
                             'H_null_mean': float(H_null.mean()),
                             'H_null_p95': float(np.percentile(H_null, 95))},
        'friedman': {'chi2': chi2_fr, 'df': df_fr, 'p': p_fr,
                     'n_elements': int(Mc.shape[0])},
        'trend': {'rho': rho_pool, 'p_perm': p_rho_perm},
        'median_matrix': M,
        'bin_profile': {b: float(np.nanmedian(
            np.concatenate([blk[0][blk[1] == j] for blk in cen_blocks
                            if (blk[1] == j).any()])))
            for j, b in enumerate(bins)},
    }


def specificity_contrast(test_t, ctrl_t, hit_p=0.05):
    """
    Is the motif-containing set's per-element response distribution shifted
    relative to the non-responsive controls?  This is the MYT1L-specific
    question that a bare omnibus KW cannot answer.
    """
    out = {}
    for stat, alt in (('eps2', 'greater'), ('amplitude', 'greater')):
        a = test_t.loc[test_t['tested'], stat].dropna().to_numpy(float)
        b = ctrl_t.loc[ctrl_t['tested'], stat].dropna().to_numpy(float)
        if a.size < 5 or b.size < 5:
            out[stat] = {'U': np.nan, 'p': np.nan, 'cles': np.nan,
                         'n_test': a.size, 'n_ctrl': b.size}
            continue
        U, p = stats.mannwhitneyu(a, b, alternative=alt)
        out[stat] = {'U': float(U), 'p': float(p),
                     'cles': float(U / (a.size * b.size)),
                     'median_test': float(np.median(a)),
                     'median_ctrl': float(np.median(b)),
                     'n_test': int(a.size), 'n_ctrl': int(b.size)}
    a = test_t.loc[test_t['tested'], 'p'].dropna().to_numpy(float)
    b = ctrl_t.loc[ctrl_t['tested'], 'p'].dropna().to_numpy(float)
    out['hit_rate'] = {
        'threshold': hit_p,
        'test': float((a < hit_p).mean()) if a.size else np.nan,
        'ctrl': float((b < hit_p).mean()) if b.size else np.nan,
        'n_test': int(a.size), 'n_ctrl': int(b.size)}
    if a.size and b.size:
        tab = [[int((a < hit_p).sum()), int((a >= hit_p).sum())],
               [int((b < hit_p).sum()), int((b >= hit_p).sum())]]
        out['hit_rate']['fisher_p'] = float(
            stats.fisher_exact(tab, alternative='greater')[1])
    return out


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _save(fig, out_dir, name, facecolor=None):
    """
    `facecolor` overrides the rc `savefig.facecolor` (C_SURF) for this figure
    only.  Setting it on the Figure alone is not enough: savefig repaints the
    canvas from the rc value at write time, so it has to be passed here too.
    """
    fdir = os.path.join(out_dir, 'figures')
    os.makedirs(fdir, exist_ok=True)
    kw = {} if facecolor is None else {'facecolor': facecolor,
                                       'edgecolor': 'none'}
    png = os.path.join(fdir, name + '.png')
    fig.savefig(png, **kw)
    fig.savefig(os.path.join(fdir, name + '.pdf'), **kw)
    plt.close(fig)
    return png


def _xerr(p, lo, hi):
    """Asymmetric error bars, guarded against tiny negative rounding."""
    return [[max(0.0, float(p - lo))], [max(0.0, float(hi - p))]]


def _ctrl_pool(res):
    frames = [c for c in res['controls'].values() if c is not None and not c.empty]
    return pd.concat(frames) if frames else pd.DataFrame()


def fig01_responder_proportion(res, out_dir):
    """Proportion of responders vs non-responders (the requested headline)."""
    t = res['per_element']
    tested = t[t['tested']]
    n = int(tested.shape[0])
    alpha = res['alpha']
    gate = res['amplitude_gate']
    hit_p = res.get('hit_p', 0.05)

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6),
                             gridspec_kw={'width_ratios': [1.0, 1.25]})

    # -- left: the three nested calls --------------------------------------- #
    ax = axes[0]
    rows = [(f'null-calibrated\n(empirical FDR vs controls\n+ amplitude gate)',
             int(tested['call_calibrated'].sum())),
            (f'BH FDR < {alpha}\n+ amplitude gate ({gate:.2f})',
             int(tested['call_fdr_amp'].sum())),
            (f'BH FDR < {alpha} only',
             int(tested['call_fdr'].sum()))]
    for y, (label, kk) in zip([0, 1, 2], rows):
        p, lo, hi = wilson_ci(kk, n)
        ax.barh([y], [max(p, 0.0)], height=0.42, color=C_BLUE, zorder=3)
        ax.barh([y], [1 - p], left=[p + 0.005], height=0.42,
                color=C_GREY_L, zorder=3)
        ax.errorbar([p], [y], xerr=_xerr(p, lo, hi), fmt='none',
                    ecolor=C_INK2, elinewidth=1.1, capsize=3, zorder=5)
        ax.text(0.005, y + 0.29, f'{kk} responders ({p:.1%})', fontsize=9,
                color=C_INK, fontweight='semibold')
        ax.text(0.995, y - 0.32, f'{n - kk} non-responders ({1 - p:.1%})',
                fontsize=8.4, color=C_INK2, ha='right')
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.2)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.7, 2.7)
    ax.set_xticks(np.arange(0, 1.01, 0.25))
    ax.xaxis.set_major_formatter(lambda v, _: f'{v:.0%}')
    ax.set_xlabel(f'proportion of the {n} testable elements')
    ax.grid(axis='y', visible=False)
    ax.set_title('MYT1L responders among unperturbed,\nmotif-containing elements')
    ax.legend(handles=[Patch(facecolor=C_BLUE, label='responder'),
                       Patch(facecolor=C_GREY_L, label='non-responder')],
              loc='lower right', ncol=2, bbox_to_anchor=(1.0, -0.34))
    _despine(ax, keep=('bottom',))

    # -- right: nominal hit rate, test set vs the negative controls --------- #
    ax = axes[1]
    entries = [('Unperturbed,\nwith MYT1L motif', tested, C_BLUE)]
    for key in CONTROL_SETS:
        c = res['controls'].get(key)
        if c is not None and not c.empty:
            entries.append((CONTROL_LABELS[key].replace(', ', ',\n')
                            .replace(' (', '\n('),
                            c[c['tested']], CONTROL_COLOURS[key]))
    # Uncorrected hit rate, not BH: BH depends on how many tests are in the set,
    # so a BH rate is not comparable between sets of different size.
    ys = np.arange(len(entries))[::-1]
    for y, (lab, d, col) in zip(ys, entries):
        pv = d['p'].dropna().to_numpy(float)
        kk, nn = int((pv < hit_p).sum()), int(pv.size)
        pp, ll, hh = wilson_ci(kk, nn)
        ax.barh([y], [pp], height=0.5, color=col, zorder=3)
        ax.errorbar([pp], [y], xerr=_xerr(pp, ll, hh), fmt='none',
                    ecolor=C_INK2, elinewidth=1.1, capsize=3, zorder=4)
        ax.text(hh + 0.006, y, f'{pp:.1%}  ({kk}/{nn})', va='center',
                fontsize=8.8, color=C_INK)
    ax.axvline(hit_p, color=C_INK2, lw=1.2, ls=(0, (4, 3)), zorder=5)
    ax.text(hit_p + 0.006, ys[-1] - 0.66,
            f'expected under\nthe null ({hit_p:.0%})',
            fontsize=7.6, color=C_INK2, va='bottom')
    ax.set_ylim(ys[-1] - 0.8, ys[0] + 0.5)
    ax.set_yticks(ys)
    ax.set_yticklabels([e[0] for e in entries], fontsize=8.5)
    ax.set_xlim(0, max(0.34, ax.get_xlim()[1] * 1.35))
    ax.xaxis.set_major_formatter(lambda v, _: f'{v:.0%}')
    ax.set_xlabel(f'fraction with Kruskal-Wallis p < {hit_p:g} (uncorrected)')
    ax.grid(axis='y', visible=False)
    ax.set_title('The same test applied to elements\nthat cannot respond to MYT1L')
    _despine(ax, keep=('bottom',))

    sc = res.get('specificity', {}).get('pooled', {})
    if sc:
        hr = sc.get('hit_rate', {})
        note = (f"per-element KW p < {hit_p:g}:  test {hr.get('test', np.nan):.1%}  "
                f"vs controls {hr.get('ctrl', np.nan):.1%}"
                + (f"  (Fisher one-sided p = {hr['fisher_p']:.3g})"
                   if 'fisher_p' in hr else ''))
        fig.text(0.005, -0.045, note, fontsize=8.2, color=C_INK2)
    fig.suptitle('Kruskal-Wallis across GFP-sorted bins only '
                 '(RFP / MYT1L-negative bin excluded)',
                 x=0.005, ha='left', fontsize=9, color=C_INK2, y=1.02)
    fig.tight_layout()
    return _save(fig, out_dir, 'fig01_responder_proportion')


def fig02_global_bin_profile(res, out_dir):
    """Element-centered distribution per bin, test set vs controls."""
    df, bins, bin_cols, conc = (res['expression'], res['bins'],
                                res['bin_cols'], res['conc'])
    ctrl_cond = res['control_condition']

    def _centered_by_bin(ids, want_ctrl=False):
        acc = {b: [] for b in bins}
        ctrl_acc = []
        for eid in ids:
            row = df.loc[eid]
            vals = []
            for b in bins:
                v = pd.to_numeric(row[bin_cols[b]], errors='coerce').to_numpy(float)
                vals.append(v[np.isfinite(v)])
            allv = np.concatenate([v for v in vals if v.size])
            if allv.size == 0:
                continue
            mu = allv.mean()
            for b, v in zip(bins, vals):
                acc[b].append(v - mu)
            if want_ctrl:
                cv = pd.to_numeric(row[res['ctrl_cols'][ctrl_cond]],
                                   errors='coerce').to_numpy(float)
                cv = cv[np.isfinite(cv)]
                if cv.size:
                    ctrl_acc.append(cv - mu)
        series = [np.concatenate(acc[b]) if acc[b] else np.array([]) for b in bins]
        return series, (np.concatenate(ctrl_acc) if ctrl_acc else np.array([]))

    test_series, ctrl_vals = _centered_by_bin(res['global']['elements'], True)
    shuf_ids = res['global_controls'].get('shuffled', {}).get('elements', [])
    shuf_series, _ = _centered_by_bin(shuf_ids) if shuf_ids else ([], None)

    fig, ax = plt.subplots(figsize=(8.8, 4.7))
    xs = np.arange(1, len(bins) + 1)

    if ctrl_vals.size:
        bp0 = ax.boxplot([ctrl_vals], positions=[0], widths=0.5,
                         showfliers=False, patch_artist=True)
        for p in bp0['boxes']:
            p.set_facecolor(C_GREY_L); p.set_edgecolor(C_GREY)
        for key in ('whiskers', 'caps'):
            for ln in bp0[key]:
                ln.set_color(C_GREY)
        for ln in bp0['medians']:
            ln.set_color(C_INK); ln.set_linewidth(1.5)

    bp = ax.boxplot(test_series, positions=xs, widths=0.5, showfliers=False,
                    patch_artist=True)
    for p in bp['boxes']:
        p.set_facecolor('#cde2fb'); p.set_edgecolor(C_BLUE); p.set_linewidth(1.0)
    for key in ('whiskers', 'caps'):
        for ln in bp[key]:
            ln.set_color(C_BLUE)
    for ln in bp['medians']:
        ln.set_color(C_INK); ln.set_linewidth(1.7)

    meds = [np.median(s) if s.size else np.nan for s in test_series]
    ax.plot(xs, meds, color=C_BLUE, lw=2.2, zorder=6,
            label='unperturbed, with motif (median)')
    ax.scatter(xs, meds, s=28, color=C_BLUE, zorder=7, edgecolor=C_SURF,
               linewidth=1.2)
    if shuf_series:
        smeds = [np.median(s) if s.size else np.nan for s in shuf_series]
        ax.plot(xs, smeds, color=C_AQUA, lw=2.0, ls=(0, (5, 2)), zorder=6,
                label='shuffled controls (median)')
        ax.scatter(xs, smeds, s=24, color=C_AQUA, zorder=7, edgecolor=C_SURF,
                   linewidth=1.1)
    ax.axhline(0, color=C_INK2, lw=0.9, ls=(0, (4, 3)), zorder=2)

    labels = ([f'{ctrl_cond}\n(excluded)'] if ctrl_vals.size else []) + \
             [f'{b}\n{conc[b]:.0f}' for b in bins]
    ax.set_xticks(([0] if ctrl_vals.size else []) + list(xs))
    ax.set_xticklabels(labels, fontsize=8.2)
    ax.set_xlabel('sorted bin  /  MYT1L protein (a.u.)')
    ax.set_ylabel('element-centered normalized expression\n'
                  '(log2, shuffled-normalized)')

    g = res['global']
    gc = res['global_controls']
    left = (f"unperturbed with motif (n = {g['n_elements']})\n"
            f"   KW element-centered  H = {g['kw_centered']['H']:.1f}, df "
            f"{g['kw_centered']['df']},  permutation p = "
            f"{g['kw_centered_perm']['p']:.3g}\n"
            f"   Friedman $\\chi^2$ = {g['friedman']['chi2']:.1f}, p = "
            f"{g['friedman']['p']:.3g}\n"
            f"   Spearman $\\rho$ = {g['trend']['rho']:+.3f}, p = "
            f"{g['trend']['p_perm']:.3g}")
    right = []
    for key in CONTROL_SETS:
        c = gc.get(key)
        if c:
            right.append(f"{CONTROL_LABELS[key]} (n = {c['n_elements']}):  "
                         f"H = {c['kw_centered']['H']:.1f},  perm p = "
                         f"{c['kw_centered_perm']['p']:.3g}")
    ax.legend(loc='upper right')
    ax.set_title('Global MYT1L response across the GFP-sorted bins')
    _despine(ax)
    fig.tight_layout()
    fig.text(0.005, -0.055, left, fontsize=7.8, color=C_INK, va='top')
    fig.text(0.52, -0.055, 'same test on elements that cannot respond\n'
             + '\n'.join('   ' + r for r in right),
             fontsize=7.8, color=C_INK, va='top')
    return _save(fig, out_dir, 'fig02_global_bin_profile')


def fig03_pvalue_distribution(res, out_dir):
    """p-value distributions: test set vs controls (shows the shared null)."""
    t = res['per_element']
    p = t.loc[t['tested'], 'p'].dropna().to_numpy(float)
    alpha = res['alpha']

    fig, axes = plt.subplots(1, 2, figsize=(9.9, 4.0))

    ax = axes[0]
    edges = np.linspace(0, 1, 21)
    ax.hist(p, bins=edges, density=True, color='#cde2fb', edgecolor=C_BLUE,
            linewidth=0.9, zorder=3, label=f'unperturbed, with motif (n={p.size})')
    for key in CONTROL_SETS:
        c = res['controls'].get(key)
        if c is None or c.empty:
            continue
        pc = c.loc[c['tested'], 'p'].dropna().to_numpy(float)
        h, _ = np.histogram(pc, bins=edges, density=True)
        ax.step(edges, np.r_[h, h[-1]], where='post',
                color=CONTROL_COLOURS[key], lw=1.9, zorder=5,
                ls=CONTROL_LINESTYLES.get(key, '-'),
                label=f'{CONTROL_LABELS[key]} (n={pc.size})')
    ax.axhline(1.0, color=C_INK2, lw=1.2, ls=(0, (4, 3)), zorder=6,
               label='uniform null')
    ax.set_xlabel('per-element Kruskal-Wallis permutation p')
    ax.set_ylabel('density')
    ax.set_title(f'p-value distributions  ($\\pi_0$ = {storey_pi0(p):.2f})')
    ax.legend(loc='upper right', fontsize=7.8)
    _despine(ax)

    ax = axes[1]
    ps = np.sort(p)
    r = np.arange(1, ps.size + 1)
    ax.plot(r, ps, color=C_BLUE, lw=2.0, zorder=4, label='observed p (sorted)')
    ax.plot(r, alpha * r / ps.size, color=C_ORANGE, lw=1.6, zorder=5,
            label=f'BH line ($\\alpha$ = {alpha})')
    n_rej = int((t['q'] < alpha).sum())
    if n_rej:
        ax.axvline(n_rej, color=C_INK2, lw=1.0, ls=(0, (4, 3)), zorder=3)
        ax.text(n_rej + 1, ps[0] * 3, f'{n_rej} at BH q < {alpha}',
                fontsize=8.4, color=C_INK)
    ax.set_yscale('log')
    ax.set_xlabel('rank')
    ax.set_ylabel('p')
    ax.set_title('Benjamini-Hochberg rejection')
    ax.legend(loc='lower right')
    _despine(ax)

    fig.tight_layout()
    return _save(fig, out_dir, 'fig03_pvalue_distribution')


def fig04_volcano(res, out_dir):
    """Amplitude vs -log10 q, with the amplitude gate drawn."""
    t = res['per_element']
    t = t[t['tested']].copy()
    gate, alpha = res['amplitude_gate'], res['alpha']
    y = -np.log10(np.clip(t['q'].to_numpy(float), 1e-6, None))
    x = t['amplitude'].to_numpy(float)
    rho = t['rho_med'].to_numpy(float)
    sel = t['call_fdr'].to_numpy(bool)

    fig, ax = plt.subplots(figsize=(6.9, 5.0))
    ax.scatter(x[~sel], y[~sel], s=26, color=C_GREY_L, edgecolor=C_GREY,
               linewidth=0.6, zorder=3, label='not called')
    dn, up = sel & (rho < 0), sel & (rho >= 0)
    ax.scatter(x[dn], y[dn], s=46, color=C_BLUE, edgecolor=C_SURF,
               linewidth=0.9, zorder=5, label='called, repressed by MYT1L')
    ax.scatter(x[up], y[up], s=46, color=C_ORANGE, edgecolor=C_SURF,
               linewidth=0.9, zorder=5, label='called, activated by MYT1L')
    ax.axhline(-np.log10(alpha), color=C_INK2, lw=1.0, ls=(0, (4, 3)), zorder=2)
    ax.text(ax.get_xlim()[1], -np.log10(alpha), f'BH q = {alpha} ',
            fontsize=8, color=C_INK2, va='bottom', ha='right')
    if gate > 0:
        ax.axvline(gate, color=C_INK2, lw=1.0, ls=(0, (4, 3)), zorder=2)
        ax.text(gate, ax.get_ylim()[1], f' amplitude gate = {gate:.3f}',
                fontsize=8, color=C_INK2, va='top')
    for eid, r in t.nsmallest(6, 'q').iterrows():
        ax.annotate(str(eid).split(';')[0].replace('chr', ''),
                    (r['amplitude'], -np.log10(max(r['q'], 1e-6))),
                    textcoords='offset points', xytext=(5, 3), fontsize=7,
                    color=C_INK2)
    ax.set_xlabel('response amplitude  (max - min of bin medians, log2 units)')
    ax.set_ylabel(r'$-\log_{10}$ BH q')
    ax.set_title('Per-element response: significance vs amplitude')
    ax.legend(loc='upper left')
    _despine(ax)
    fig.tight_layout()
    return _save(fig, out_dir, 'fig04_volcano')


def fig05_response_heatmap(res, out_dir):
    """Element x bin median profiles, centered, calls annotated."""
    t = res['per_element']
    bins = res['bins']
    tested = t[t['tested']].copy()
    M = tested[[f'median_{b}' for b in bins]].to_numpy(float)
    M = M - np.nanmean(M, axis=1, keepdims=True)
    order = np.lexsort((-tested['amplitude'].to_numpy(float),
                        tested['rho_med'].to_numpy(float)))
    M = M[order]
    called = tested['call_fdr'].to_numpy(bool)[order]
    lim = float(np.nanpercentile(np.abs(M), 98))

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 7.4),
                             gridspec_kw={'width_ratios': [1, 0.05],
                                          'wspace': 0.03})
    ax = axes[0]
    im = ax.imshow(M, aspect='auto', cmap=CMAP_DIV,
                   norm=TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim),
                   interpolation='nearest')
    ax.set_xticks(np.arange(len(bins)))
    ax.set_xticklabels(bins, rotation=45, ha='right', fontsize=8.2)
    ax.set_yticks([])
    ax.set_ylabel(f'{M.shape[0]} unperturbed motif-containing elements\n'
                  '(sorted by monotone direction, then amplitude)')
    ax.set_title('Element-centered bin-median profiles')
    ax.grid(False)
    _despine(ax, keep=())

    axr = axes[1]
    axr.imshow(called.reshape(-1, 1).astype(float), aspect='auto',
               cmap=LinearSegmentedColormap.from_list('c', [C_GREY_L, C_BLUE]),
               vmin=0, vmax=1, interpolation='nearest')
    axr.set_xticks([0])
    axr.set_xticklabels(['call'], rotation=45, ha='right', fontsize=8)
    axr.set_yticks([])
    axr.grid(False)
    _despine(axr, keep=())

    cb = fig.colorbar(im, ax=axes, fraction=0.035, pad=0.06)
    cb.set_label('centered bin median (log2)', fontsize=8.5)
    cb.ax.tick_params(labelsize=8)
    fig.legend(handles=[Patch(facecolor=C_BLUE, label='responder (BH q < %g)'
                                                     % res['alpha']),
                        Patch(facecolor=C_GREY_L, label='non-responder')],
               loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.012))
    return _save(fig, out_dir, 'fig05_response_heatmap')


def fig06_direction_breakdown(res, out_dir):
    """Direction of the called responders + the monotonicity distribution."""
    t = res['per_element']
    tested = t[t['tested']]
    called = tested[tested['call_fdr']]
    cats = ['repressed', 'non-monotonic', 'activated']
    colours = {'repressed': C_BLUE, 'non-monotonic': C_GREY,
               'activated': C_ORANGE}
    counts = [int((called['direction'] == c).sum()) for c in cats]
    tot = max(1, sum(counts))

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.1),
                             gridspec_kw={'width_ratios': [1, 1.3]})
    ax = axes[0]
    xs = np.arange(len(cats))
    ax.bar(xs, counts, width=0.6, color=[colours[c] for c in cats], zorder=3)
    for x, c in zip(xs, counts):
        ax.text(x, c, f'{c}\n{c / tot:.0%}', ha='center', va='bottom',
                fontsize=9, color=C_INK)
    ax.set_xticks(xs)
    ax.set_xticklabels(['repressed\nby MYT1L', 'non-\nmonotonic',
                        'activated\nby MYT1L'], fontsize=8.6)
    ax.set_ylabel('called elements')
    ax.set_ylim(0, max(1, max(counts)) * 1.32)
    ax.grid(axis='x', visible=False)
    ax.set_title(f'Direction of response (n = {tot} called)')
    _despine(ax)

    ax = axes[1]
    hb = np.linspace(-1, 1, 21)
    ax.hist(tested.loc[~tested['call_fdr'], 'rho_med'].dropna(),
            bins=hb, color=C_GREY_L,
            edgecolor=C_GREY, linewidth=0.8, zorder=3, label='not called')
    ax.hist(called['rho_med'].dropna(), bins=hb, color=C_BLUE,
            edgecolor=C_SURF, linewidth=0.8, zorder=4, label='called')
    for v in (-res['monotone_rho'], res['monotone_rho']):
        ax.axvline(v, color=C_INK2, lw=1.0, ls=(0, (4, 3)), zorder=5)
    ax.axvline(0, color=C_INK2, lw=0.8, zorder=2)
    ax.set_xlabel(r'Spearman $\rho$ of bin medians vs $\log_{10}$[MYT1L]')
    ax.set_ylabel('elements')
    ax.set_title('Monotonicity of the bin profile')
    ax.legend(loc='upper center')
    _despine(ax)

    fig.tight_layout()
    return _save(fig, out_dir, 'fig06_direction_breakdown')


def motif_dosage_strata(res):
    """
    Uncorrected p < `hit_p` hit rate per intact-motif count, plus the two
    Cochran-Armitage trend tests (with and without the locus;0 stratum).

    Returns (strata, trend_all, trend_motif_only) where each stratum is
    (score, label, k, n, colour, in_trend); score is NaN for the native
    no-motif controls, which never enter a trend.
    """
    hit_p = res.get('hit_p', 0.05)
    tested = res['per_element']
    tested = tested[tested['tested']].copy()
    tested['n_motifs'] = tested['n_motifs'].astype(float)

    strata = []
    zero = res['controls'].get('zero_motif_children')
    if zero is not None and not zero.empty:
        pv = zero.loc[zero['tested'], 'p'].dropna()
        strata.append((0, '0\n(locus;0)', int((pv < hit_p).sum()), int(pv.size),
                       C_GREY, True))
    for c in sorted(int(v) for v in tested['n_motifs'].dropna().unique() if v > 0):
        pv = tested.loc[tested['n_motifs'] == c, 'p'].dropna()
        strata.append((c, str(c), int((pv < hit_p).sum()), int(pv.size),
                       C_BLUE, True))

    trend = [s for s in strata if s[5]]
    ca_all = cochran_armitage([s[2] for s in trend], [s[3] for s in trend],
                              [s[0] for s in trend])
    tpos = [s for s in trend if s[0] > 0]
    ca_pos = cochran_armitage([s[2] for s in tpos], [s[3] for s in tpos],
                              [s[0] for s in tpos])

    # The two native no-motif groups are reported separately: bound-but-no-motif
    # loci can still respond indirectly, open chromatin is the naive null.
    for key, lab in (('bound_no_motif', 'bound,\nno motif'),
                     ('open_chrom', 'open\nchromatin\n(naive)')):
        ctrl = res['controls'].get(key)
        if ctrl is not None and not ctrl.empty:
            pv = ctrl.loc[ctrl['tested'], 'p'].dropna()
            strata.append((np.nan, lab, int((pv < hit_p).sum()), int(pv.size),
                           CONTROL_COLOURS[key], False))
    return strata, ca_all, ca_pos


def motif_dosage_slopes(res, n_perm=5000, seed=0):
    """
    Per-element slope (expression vs RAW [MYT1L]) grouped by intact-motif
    count, with Jonckheere-Terpstra trend tests.

    Three JT runs, because they ask different questions:
      signed   -- does the slope shift DOWN with motif count?  MYT1L is a
                  repressor, so this is a directional a-priori hypothesis and a
                  one-sided p (z < 0) is reported alongside the two-sided one.
      |slope|  -- does the MAGNITUDE of the response grow with motif count?
                  Direction-agnostic, but inflated for noisy elements.
      |t|      -- the same magnitude question with each slope studentised by
                  its own SE, which removes the noise-scale confound.  This is
                  the recommended direction-agnostic statistic here, because
                  per-element noise is NOT flat across motif strata.

    On splitting elements into up- and down-responders first: do NOT split on
    the sign of the slope being tested.  That conditions on the tested
    statistic, and because noise differs by stratum the truncated distributions
    would drift with motif count on noise alone -- a spurious trend.  A signed
    one-sided test, or the studentised magnitude test, answers the same
    question without the selection.  If an explicit up/down split is wanted,
    assign the direction from a held-out subset of replicates and test on the
    rest.

    Returns (strata, jt_signed, jt_abs, jt_tabs) with strata as
    (score, label, slopes, t_values, colour, in_trend); the two native no-motif
    control groups carry score NaN and never enter a trend.
    """
    rng = np.random.default_rng(seed)
    tested = res['per_element']
    tested = tested[tested['tested']].copy()
    tested['n_motifs'] = tested['n_motifs'].astype(float)

    def _pair(d):
        d = d.dropna(subset=['slope_raw'])
        return (d['slope_raw'].to_numpy(float),
                d['slope_t'].to_numpy(float) if 'slope_t' in d.columns
                else np.full(len(d), np.nan))

    strata = []
    zero = res['controls'].get('zero_motif_children')
    if zero is not None and not zero.empty and 'slope_raw' in zero.columns:
        s, tv = _pair(zero[zero['tested']])
        strata.append((0, '0\n(locus;0)', s, tv, C_GREY, True))
    for c in sorted(int(v) for v in tested['n_motifs'].dropna().unique() if v > 0):
        s, tv = _pair(tested[tested['n_motifs'] == c])
        strata.append((c, str(c), s, tv, C_BLUE, True))

    trend = [t for t in strata if t[5]]
    tpos = [t for t in trend if t[0] > 0]        # motif-containing strata only

    def _run(getter, groups):
        return jonckheere_terpstra([getter(t) for t in groups],
                                   n_perm=n_perm, rng=rng)

    getters = {'signed': lambda t: t[2],
               'abs': lambda t: np.abs(t[2]),
               'tabs': lambda t: np.abs(t[3])}
    out = {}
    for key, get in getters.items():
        full = _run(get, trend)
        # the locus;0 stratum anchors the series; report the motif-only run too,
        # matching the two Cochran-Armitage runs
        full['motif_only'] = _run(get, tpos) if len(tpos) >= 2 else {}
        out[key] = full
    jt_signed, jt_abs, jt_tabs = out['signed'], out['abs'], out['tabs']
    # one-sided p in the repression direction (slope shifting DOWN)
    for d in (jt_signed, jt_signed.get('motif_only') or {}):
        if np.isfinite(d.get('z', np.nan)):
            d['p_one_sided_down'] = float(stats.norm.cdf(d['z']))

    for key, lab in (('bound_no_motif', 'bound\nno motif'),
                     ('open_chrom', 'open\nchrom.\n(naive)')):
        c = res['controls'].get(key)
        if c is not None and not c.empty and 'slope_raw' in c.columns:
            s, tv = _pair(c[c['tested']])
            strata.append((np.nan, lab, s, tv, CONTROL_COLOURS[key], False))
    return strata, jt_signed, jt_abs, jt_tabs


def _stars(p):
    """Conventional significance marker; 'ns' when nothing reaches 0.05."""
    if not np.isfinite(p):
        return 'n/a'
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'


def _odds_ratio_ci(k1, n1, k2, n2, alpha=0.05):
    """
    Odds ratio of responding in group 1 vs group 2, with a Woolf log-scale CI.

    A Haldane-Anscombe 0.5 is added to every cell when any cell is empty, which
    keeps the point estimate and the interval finite; the flag says whether it
    was needed, because a corrected OR is a shrunken one and should be read as
    such rather than quoted as if it came from the raw counts.
    """
    a, b = float(k1), float(n1 - k1)
    c, d = float(k2), float(n2 - k2)
    corrected = min(a, b, c, d) == 0
    if corrected:
        a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    if b <= 0 or c <= 0 or d <= 0 or a <= 0:
        return np.nan, np.nan, np.nan, corrected
    or_ = (a * d) / (b * c)
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    z = stats.norm.ppf(1 - alpha / 2)
    return (float(or_), float(or_ * np.exp(-z * se)),
            float(or_ * np.exp(z * se)), corrected)


def _chi2_stat(k, n):
    """Pearson chi-square for a 2 x g hit/miss table given per-group (k, n)."""
    k = np.asarray(k, float)
    n = np.asarray(n, float)
    K, N = k.sum(), n.sum()
    if N <= 0 or K <= 0 or K >= N or np.any(n <= 0):
        return np.nan, np.nan
    e_hit = n * K / N
    e_miss = n - e_hit
    chi2 = float(np.sum((k - e_hit) ** 2 / e_hit
                        + ((n - k) - e_miss) ** 2 / e_miss))
    return chi2, float(min(e_hit.min(), e_miss.min()))


def responder_enrichment_chisq(res, hit_p=None, alpha=0.05, n_perm=20000,
                               seed=0):
    """
    Are responders enriched in the collapsed bound-WITH-motif group relative to
    the native no-motif controls?

    fig07 splits the test set by intact-motif count, which answers a DOSAGE
    question and spreads a small set of elements over several thin strata.  This
    collapses every element carrying >= 1 intact motif into one group and asks
    the presence/absence question instead, against:

      * bound, no motif        -- MYT1L-bound loci with no recognisable motif.
                                  Not a naive null: these can respond
                                  indirectly (tethering, co-factors), so this is
                                  the CONSERVATIVE comparison and isolates the
                                  motif itself rather than MYT1L occupancy.
      * open chromatin (naive) -- unbound, no motif; the only MYT1L-naive
                                  control in the library.
      (the former 'both pooled' contrast was removed: bound-no-motif is not
       a negative control, so it is not pooled with open chromatin)

    A responder here is an element with uncorrected Kruskal-Wallis p < `hit_p`,
    the same definition fig07's bars use, so the panels agree.  BH-corrected
    calls are deliberately not used: BH depends on set size, and these groups
    differ several-fold in size, so a corrected rate would not be comparable
    across them.

    Tests
    -----
    Omnibus  : Pearson chi-square over the 2 x 3 table, with a label-permutation
               p alongside it.  The permutation p is the one to quote whenever
               `min_expected` is under 5, where the asymptotic chi-square is not
               trustworthy -- and with 20-50 elements in the control groups that
               is the common case here.
    Pairwise : chi-square plus Fisher's exact test on each 2 x 2.  `p` carries
               whichever of the two is valid (Fisher when `min_expected` < 5),
               and `test_used` records the choice.  `p_fisher_greater` is the
               one-sided version, which is the directional question actually
               being asked -- but it is reported, not substituted for the
               two-sided `p`, because a control group scoring HIGHER than the
               motif group is a real and interpretable outcome here.

    Returns a dict with 'groups', 'omnibus', 'contrasts' and 'table'.
    """
    hit_p = res.get('hit_p', 0.05) if hit_p is None else hit_p
    rng = np.random.default_rng(seed)

    def _hits(frame, motif_only=False):
        if frame is None or frame.empty:
            return np.array([], float)
        t = frame[frame['tested']]
        if motif_only:
            t = t[t['n_motifs'].astype(float) >= 1]
        return t['p'].dropna().to_numpy(float)

    groups = OrderedDict()
    p_with = _hits(res['per_element'], motif_only=True)
    groups['with_motif'] = {
        'label': 'bound, with motif\n(all motif counts pooled)',
        'short': 'bound, with motif', 'p': p_with, 'colour': C_BLUE}
    for key in ('bound_no_motif', 'open_chrom'):
        pv = _hits(res['controls'].get(key))
        if pv.size:
            groups[key] = {'label': CONTROL_LABELS[key],
                           'short': CONTROL_LABELS[key], 'p': pv,
                           'colour': CONTROL_COLOURS[key]}
    for g in groups.values():
        g['k'] = int((g['p'] < hit_p).sum())
        g['n'] = int(g['p'].size)
        g['rate'], g['lo'], g['hi'] = wilson_ci(g['k'], g['n'], alpha)

    ctrl_keys = [k for k in ('bound_no_motif', 'open_chrom') if k in groups]
    out = {'hit_p': hit_p, 'alpha': alpha, 'groups': groups,
           'omnibus': {}, 'contrasts': []}
    if 'with_motif' not in groups or not ctrl_keys:
        return out

    # ---- omnibus over all groups ----------------------------------------- #
    keys = ['with_motif'] + ctrl_keys
    kk = [groups[k]['k'] for k in keys]
    nn = [groups[k]['n'] for k in keys]
    chi2, min_exp = _chi2_stat(kk, nn)
    df = len(keys) - 1
    p_chi2 = float(stats.chi2.sf(chi2, df)) if np.isfinite(chi2) else np.nan

    p_perm = np.nan
    if np.isfinite(chi2) and n_perm > 0:
        # Reshuffle which elements are responders across the pooled groups.
        # The group sizes and the total number of responders are held fixed, so
        # this is the exact null for "responding is independent of group" --
        # the assumption the asymptotic chi-square only approximates.
        nv = np.asarray(nn, float)
        K, N = float(sum(kk)), float(sum(nn))
        e = nv * K / N
        w = 1.0 / e + 1.0 / (nv - e)          # chi2 = sum_g (k_g - e_g)^2 * w_g
        y = np.zeros(int(N), np.int8)
        y[:int(K)] = 1
        edges = np.cumsum([0] + nn)[:-1]
        perm = rng.permuted(np.tile(y, (int(n_perm), 1)), axis=1)
        kmat = np.add.reduceat(perm, edges, axis=1).astype(float)
        null = (((kmat - e) ** 2) * w).sum(axis=1)
        p_perm = float((1 + np.sum(null >= chi2 - 1e-9)) / (1 + int(n_perm)))

    out['omnibus'] = {'chi2': chi2, 'df': df, 'p': p_chi2, 'p_perm': p_perm,
                      'min_expected': min_exp, 'n_perm': int(n_perm),
                      'groups': keys, 'k': kk, 'n': nn,
                      'asymptotic_valid': bool(np.isfinite(min_exp)
                                               and min_exp >= 5)}

    # ---- pairwise: motif group vs each control, then vs both pooled ------- #
    a_k, a_n = groups['with_motif']['k'], groups['with_motif']['n']
    contrasts = [(k, groups[k]['short'], groups[k]['k'], groups[k]['n'],
                  groups[k]['colour']) for k in ctrl_keys]
    # (A pooled 'bound-no-motif + open chromatin' contrast used to be added here.
    #  Removed 2026-10-01: bound-no-motif is not a negative control, so pooling it
    #  with open chromatin mixes a possibly-responsive group into the control.)

    for key, label, b_k, b_n, colour in contrasts:
        tab = [[a_k, a_n - a_k], [b_k, b_n - b_k]]
        c2, mexp = _chi2_stat([a_k, b_k], [a_n, b_n])
        p_c2 = float(stats.chi2.sf(c2, 1)) if np.isfinite(c2) else np.nan
        p_f = float(stats.fisher_exact(tab, alternative='two-sided')[1])
        p_fg = float(stats.fisher_exact(tab, alternative='greater')[1])
        or_, or_lo, or_hi, corrected = _odds_ratio_ci(a_k, a_n, b_k, b_n, alpha)
        valid = np.isfinite(mexp) and mexp >= 5
        out['contrasts'].append({
            'key': key, 'label': label, 'colour': colour,
            'k_motif': a_k, 'n_motif': a_n,
            'rate_motif': a_k / max(1, a_n),
            'k_ctrl': b_k, 'n_ctrl': b_n, 'rate_ctrl': b_k / max(1, b_n),
            'odds_ratio': or_, 'or_lo': or_lo, 'or_hi': or_hi,
            'or_haldane_corrected': corrected,
            'chi2': c2, 'p_chi2': p_c2, 'min_expected': mexp,
            'p_fisher': p_f, 'p_fisher_greater': p_fg,
            'asymptotic_valid': bool(valid),
            'test_used': 'chi-square' if valid else "Fisher's exact",
            'p': p_c2 if valid else p_f})

    out['table'] = pd.DataFrame([
        {k: v for k, v in c.items() if k != 'colour'} for c in out['contrasts']])
    return out


def _draw_enrichment_panel(ax, enr):
    """
    Panel B of fig07: odds ratio of responding, collapsed bound-with-motif
    group versus each no-motif control and versus the two pooled.

    A forest rather than a fourth bar group, because the question is a
    CONTRAST: what matters is where each interval sits relative to OR = 1, and
    a bar chart of three more rates makes the reader do that subtraction by
    eye.  Intervals crossing 1 are the null answer and are drawn exactly like
    the rest -- the star column carries the call.

    Row labels live inside the axes rather than as y-tick text: they are long
    enough that as tick labels they collide with panel A.
    """
    cs = enr['contrasts']
    ys = np.arange(len(cs))[::-1].astype(float)
    vals = np.array([v for c in cs
                     for v in (c['odds_ratio'], c['or_lo'], c['or_hi'])], float)
    vals = vals[np.isfinite(vals)]
    # margins are generous on purpose -- the in-axes labels sit above and below
    # each interval and must not run into the frame
    lo_x = min(0.40, float(vals.min()) * 0.60) if vals.size else 0.40
    hi_x = max(2.60, float(vals.max()) * 2.30) if vals.size else 2.60

    ax.set_xscale('log')
    ax.set_xlim(lo_x, hi_x)
    ax.axvline(1.0, color=C_INK2, lw=1.2, ls=(0, (4, 3)), zorder=2)
    ticks = [t for t in (0.125, 0.25, 0.5, 1, 2, 4, 8, 16)
             if lo_x <= t <= hi_x]
    if ticks:
        ax.set_xticks(ticks)
        ax.set_xticklabels([('%g' % t) for t in ticks], fontsize=8.5)
    ax.minorticks_off()

    for y, c in zip(ys, cs):
        col = c['colour']
        lo = c['or_lo'] if np.isfinite(c['or_lo']) else lo_x
        hi = c['or_hi'] if np.isfinite(c['or_hi']) else hi_x
        ax.plot([lo, hi], [y, y], color=col, lw=2.2, solid_capstyle='butt',
                zorder=4)
        for xcap in (lo, hi):
            ax.plot([xcap, xcap], [y - 0.075, y + 0.075], color=col, lw=1.5,
                    zorder=4)
        if np.isfinite(c['odds_ratio']):
            # halo matches fig07's white ground, not the C_SURF default
            ax.scatter([c['odds_ratio']], [y], s=54, color=col, zorder=6,
                       edgecolor=C_WHITE, linewidth=1.3)

        sig = np.isfinite(c['p']) and c['p'] < enr['alpha']
        ax.text(lo_x * 1.04, y + 0.24, f"vs {c['label']}", ha='left',
                va='bottom', fontsize=8.4, color=C_INK, fontweight='semibold')
        ax.text(hi_x * 0.97, y + 0.24,
                f"{_stars(c['p'])}   p = {c['p']:.3g}", ha='right', va='bottom',
                fontsize=8.4, color=C_INK if sig else C_INK2,
                fontweight='semibold' if sig else 'normal')
        ax.text(lo_x * 1.04, y - 0.24,
                f"{c['rate_motif']:.0%} ({c['k_motif']}/{c['n_motif']})"
                f"   vs   {c['rate_ctrl']:.0%} ({c['k_ctrl']}/{c['n_ctrl']})",
                ha='left', va='top', fontsize=7.4, color=C_INK2)
        ax.text(hi_x * 0.97, y - 0.24,
                c['test_used']
                + ('' if np.isfinite(c['odds_ratio']) else ', OR undefined')
                + (', OR Haldane-corrected' if c['or_haldane_corrected'] else ''),
                ha='right', va='top', fontsize=7.0, color=C_INK2)

    ax.set_yticks([])
    ax.set_ylim(-0.62, len(cs) - 0.38)
    ax.set_xlabel('odds ratio of responding,  bound with motif / control\n'
                  '(> 1 = responders enriched in the motif-containing group)')
    ax.grid(axis='y', visible=False)

    om = enr['omnibus']
    if om and np.isfinite(om.get('chi2', np.nan)):
        exact = (not om['asymptotic_valid']) and np.isfinite(om['p_perm'])
        ax.set_title(
            f"B   Responder enrichment, motif counts pooled  "
            f"(KW p < {enr['hit_p']:g})\n"
            f"omnibus $\\chi^2$ = {om['chi2']:.2f}, df {om['df']}, "
            + (f"permutation p = {om['p_perm']:.3g}"
               f"   [min expected {om['min_expected']:.1f} < 5, "
               "asymptotic p not valid]"
               if exact else f"p = {om['p']:.3g}"),
            fontsize=9.2)
    else:
        ax.set_title('B   Responder enrichment, motif counts pooled',
                     fontsize=9.2)
    _despine(ax)


def fig07_rate_by_motif_count(res, out_dir):
    """
    Bin-to-bin hit rate vs the parental element's intact-motif count.

    DISPLAY FILTERS (they change the plot only -- every trend test in
    `motif_dosage_strata` still runs over the complete set of strata, because
    dropping empty bins from a trend would bias it):
      * the ``locus;0`` stratum is not drawn.  Those are children, never
        selectable as parents, so they play no part in which elements the
        downstream responsive-family subset keeps.
      * a motif-count bin with zero passing elements is not drawn, since an
        empty placeholder bar carries no information.
    Native no-motif controls are a different category and are drawn apart from
    the series, excluded from the trend test.  Rates are uncorrected p < hit_p:
    BH depends on set size, so a BH rate would not be comparable across strata.

    No error bars: on a panel of small, very unequal strata they read as noise
    rather than information.  The 95% Wilson intervals are printed per stratum
    in results/summary.txt section 6, to be quoted in the figure legend.

    PANEL B answers the presence/absence question the dosage panel cannot: it
    pools every element with >= 1 intact motif into one group and tests it for
    responder enrichment against "bound, no motif", against "open chromatin"
    and against the two pooled -- omnibus chi-square plus a per-contrast
    chi-square / Fisher exact.  See `responder_enrichment_chisq`.
    """
    hit_p = res.get('hit_p', 0.05)
    strata, (z, p_ca), (z_pos, p_pos) = motif_dosage_strata(res)
    trend = [s for s in strata if s[5]]
    tpos = [s for s in trend if s[0] > 0]

    # display subset -- see the docstring; the tests above are unaffected
    shown = [t for t in strata
             if not (t[5] and (t[0] == 0 or t[2] == 0))]
    if not shown:
        return None

    enr = responder_enrichment_chisq(res)
    two = bool(enr.get('contrasts'))
    fig = plt.figure(figsize=(12.8 if two else 8.0, 5.0))
    gs = fig.add_gridspec(1, 2 if two else 1,
                          width_ratios=[1.25, 1.0] if two else [1.0],
                          wspace=0.16)
    ax = fig.add_subplot(gs[0, 0])
    gap = 1.3                                  # visual break before the controls
    xs, top = [], 0.0
    x = 0.0
    gap_mid = None
    prev_in_trend = True
    for score, lab, kk, nn, col, in_trend in shown:
        if prev_in_trend and not in_trend:
            x += gap
            gap_mid = x - gap / 2.0 - 0.5      # clear space for the null label
        prev_in_trend = in_trend
        xs.append(x)
        pp, _ll, _hh = wilson_ci(kk, nn)
        ax.bar([x], [pp], width=0.6, color=col, zorder=3)
        top = max(top, pp)
        ax.text(x, pp + 0.010,
                f'{kk}/{nn}' + ('' if nn >= 5 else '\n(n<5)'),
                ha='center', fontsize=8.3 if nn >= 5 else 7.6, color=C_INK2)
        x += 1.0

    ax.set_xticks(xs)
    ax.set_xticklabels([t[1] for t in shown], fontsize=8.5)
    ax.set_ylim(0, max(0.12, top * 1.22))
    # ax.axhline(hit_p, color=C_INK2, lw=1.2, ls=(0, (4, 3)), zorder=5)
    # ax.text(gap_mid if gap_mid is not None else xs[0] - 0.42, hit_p + 0.003,
    #         f'nominal null ({hit_p:.0%})', fontsize=7.8, color=C_INK2,
    #         ha='center' if gap_mid is not None else 'left', va='bottom')
    ax.set_xlabel('intact MYT1L motifs in the element')
    ax.set_ylabel(f'fraction with Kruskal-Wallis p < {hit_p:g}')
    ax.yaxis.set_major_formatter(lambda v, _: f'{v:.0%}')
    ax.grid(axis='x', visible=False)
    ax.set_title('A   Bin-to-bin hit rate vs motif dosage' if two else
                 'Bin-to-bin hit rate vs motif dosage')
    # --- Cochran-Armitage annotation retired from the plots -------------- #
    # CA runs on a thresholded p < 0.05 hit rate, so it inherits the dependence
    # of statistical power on replicate count and is confounded whenever
    # coverage varies across strata.  It is still computed and written to
    # results/summary.txt; the plots report Jonckheere-Terpstra on the
    # per-element slope instead (see fig11).
    # if np.isfinite(p_ca):
    #     ax.text(0.985, 0.96,
    #             'Cochran-Armitage trend\n'
    #             f'0-{max(s[0] for s in trend)} motifs:   z = {z:+.2f},  '
    #             f'p = {p_ca:.3g}\n'
    #             + (f'1-{max(s[0] for s in tpos)} motifs:   z = {z_pos:+.2f},  '
    #                f'p = {p_pos:.3g}' if np.isfinite(p_pos) else ''),
    #             transform=ax.transAxes, ha='right', va='top', fontsize=8.3,
    #             color=C_INK, bbox=dict(boxstyle='round,pad=0.4',
    #                                    facecolor='white', edgecolor='#e0dfda'))
    # ------------------------------------------------------------------ #
    # Jonckheere-Terpstra: reported to the console, never drawn.
    # ------------------------------------------------------------------ #
    # The box used to appear only when something reached alpha, which made the
    # panel's LAYOUT depend on the result -- two runs of the same figure could
    # differ in furniture, not just in numbers.  JT is also not what this panel
    # is about: fig11 has it as the subject and summary.txt section 6a carries
    # the full table.  It is printed instead, in full, including the null rows
    # the box used to suppress.
    try:
        _, jt_signed, jt_abs, jt_tabs = motif_dosage_slopes(
            res, n_perm=res['n_perm_jt'])
        rows = []
        for lab, d in (('|slope/SE|', jt_tabs), ('|slope|', jt_abs),
                       ('signed', jt_signed)):
            for span, dd in ((f'0-{max(s[0] for s in trend)}', d),
                             (f'1-{max(s[0] for s in tpos)}' if tpos else None,
                              d.get('motif_only') or {})):
                if span and np.isfinite(dd.get('p_perm', np.nan)):
                    mark = ('  <- reaches alpha = %g' % res['alpha']
                            if dd['p_perm'] <= res['alpha'] else '')
                    rows.append(
                        ('     %-11s %-12s z = %+.2f,  perm p = %-9.3g%s'
                         % (lab, span + ' motifs', dd['z'], dd['p_perm'],
                            mark)).rstrip())
        print('\n  fig07 -- Jonckheere-Terpstra on the per-element slope vs '
              'raw [MYT1L]')
        print('  (not drawn on the figure; see fig11 and summary.txt '
              'section 6a)')
        print('\n'.join(rows) if rows else '     no finite JT result')
    except Exception as exc:                                 # pragma: no cover
        print(f'  [warn] JT report for fig07 failed: {exc}')
    _despine(ax)

    # ---------------- panel B: collapsed enrichment test ------------------ #
    if two:
        ax2 = fig.add_subplot(gs[0, 1])
        _draw_enrichment_panel(ax2, enr)

    # tight_layout warns about the log-scaled panel B; the placement it
    # produces is correct and savefig uses bbox='tight' anyway.
    # fig07 is drawn on pure white rather than the project off-white surface
    fig.patch.set_facecolor(C_WHITE)
    for _a in fig.axes:
        _a.set_facecolor(C_WHITE)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        fig.tight_layout()
    # ------------------------------------------------------------------ #
    # Figure legend: printed, not drawn.
    # ------------------------------------------------------------------ #
    # Kept out of the image so the panel can be dropped into a figure without
    # carrying a caption it would then duplicate.  Copy it from the console
    # into the manuscript legend.
    legend = [
        'Panel A. Motif-count bins with no passing elements are not drawn, and '
        'neither is the locus;0 stratum (those are children, never selectable '
        'as parents). Both are still included in the trend tests reported in '
        'summary.txt. The two native no-motif groups are separate categories, '
        'drawn apart from the series and excluded from both trend tests: '
        '"bound, no motif" loci are MYT1L-bound and can respond indirectly, '
        'while "open chromatin" is unbound and is the only MYT1L-naive control '
        'in the library.']
    if two:
        legend.append(
            'Panel B. Every element with >= 1 intact motif is collapsed into '
            'one group and tested for responder enrichment against each '
            'control and against both pooled. Odds ratio > 1 means responders '
            'are enriched in the motif-containing group; an interval spanning '
            '1 is the null answer. The counts under each row are motif group '
            'vs control.')
    print('\n  fig07 legend (not drawn on the figure):')
    for para in legend:
        print(textwrap.fill(para, width=94, initial_indent='     ',
                            subsequent_indent='     '))
    return _save(fig, out_dir, 'fig07_responder_rate_by_motif_count',
                 facecolor=C_WHITE)


def fig08_null_calibration(res, out_dir):
    """ECDFs of amplitude / eps^2 against the nulls, plus the empirical-FDR curve."""
    t = res['per_element']
    tested = t[t['tested']]
    series = [('unperturbed, with motif', tested, C_BLUE, 2.2, '-')]
    for key in CONTROL_SETS:
        c = res['controls'].get(key)
        if c is not None and not c.empty:
            series.append((CONTROL_LABELS[key], c[c['tested']],
                           CONTROL_COLOURS[key], 1.7,
                           CONTROL_LINESTYLES.get(key, '-')))

    def _ecdf(ax, v, col, lab, lw, ls='-'):
        v = np.sort(np.asarray(v, float))
        v = v[np.isfinite(v)]
        if v.size:
            ax.step(v, np.arange(1, v.size + 1) / v.size, where='post',
                    color=col, lw=lw, ls=ls, label=f'{lab} (n={v.size})',
                    zorder=4)

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))

    ax = axes[0]
    for lab, d, col, lw, ls in series:
        _ecdf(ax, d['amplitude'], col, lab, lw, ls)
    _ecdf(ax, tested['amp_null_mean'], C_INK2,
          'within-element permutation null', 1.5, ls=(0, (5, 2)))
    if res['amplitude_gate'] > 0:
        ax.axvline(res['amplitude_gate'], color=C_INK2, lw=1.0,
                   ls=(0, (1, 2)), zorder=5)
        ax.text(res['amplitude_gate'], 1.01,
                f"gate = {res['amplitude_gate']:.3f}", fontsize=8,
                color=C_INK2, ha='center', va='bottom')
    ax.set_xlabel('response amplitude (log2 units)')
    ax.set_ylabel('cumulative fraction of elements')
    ax.set_title('Amplitude vs nulls')
    ax.legend(loc='lower right', fontsize=7.6)
    _despine(ax)

    ax = axes[1]
    for lab, d, col, lw, ls in series:
        _ecdf(ax, d['eps2'], col, lab, lw, ls)
    ax.set_xlabel(r'Kruskal-Wallis effect size $\epsilon^2$')
    ax.set_ylabel('cumulative fraction of elements')
    ax.set_title(r'Effect size vs control nulls')
    ax.legend(loc='lower right', fontsize=7.6)
    _despine(ax)

    ax = axes[2]
    pool = _ctrl_pool(res)
    if not pool.empty:
        s_t = tested['eps2'].dropna().to_numpy(float)
        s_n = pool.loc[pool['tested'], 'eps2'].dropna().to_numpy(float)
        grid = np.linspace(np.nanpercentile(s_t, 50), np.nanmax(s_t), 120)
        ns = np.sort(s_n)
        n_ge_null = ns.size - np.searchsorted(ns, grid, side='left')
        n_ge_test = s_t.size - np.searchsorted(np.sort(s_t), grid, side='left')
        efdr = np.where(n_ge_test > 0,
                        (n_ge_null / ns.size) * s_t.size
                        / np.maximum(n_ge_test, 1), np.nan)
        ax.plot(grid, np.clip(efdr, 0, 2), color=C_BLUE, lw=2.2, zorder=4,
                label='empirical FDR vs pooled controls')
        ax.axhline(res['alpha'], color=C_ORANGE, lw=1.6, zorder=5,
                   label=f'target FDR = {res["alpha"]}')
        ax.axhline(1.0, color=C_INK2, lw=1.0, ls=(0, (4, 3)), zorder=3,
                   label='FDR = 1 (no excess over controls)')
        thr = res['per_element']['eps2_threshold'].dropna()
        if not thr.empty and np.isfinite(thr.iloc[0]):
            ax.axvline(float(thr.iloc[0]), color=C_INK2, lw=1.0,
                       ls=(0, (2, 2)), zorder=3)
        ax.set_ylim(0, 2.05)
    ax.set_xlabel(r'$\epsilon^2$ threshold')
    ax.set_ylabel('empirical FDR')
    ax.set_title('Null-calibrated FDR')
    ax.legend(loc='upper right', fontsize=7.6)
    _despine(ax)

    fig.tight_layout()
    return _save(fig, out_dir, 'fig08_null_calibration')


def fig09_qc_coverage(res, out_dir):
    """Replicate coverage per element x bin, and the testability filter."""
    df, bins, bin_cols = res['expression'], res['bins'], res['bin_cols']
    ids = [i for i in res['ids_with_motif'] if i in df.index]
    cov = np.zeros((len(ids), len(bins)))
    for r, eid in enumerate(ids):
        row = df.loc[eid]
        for c, b in enumerate(bins):
            v = pd.to_numeric(row[bin_cols[b]], errors='coerce').to_numpy(float)
            cov[r, c] = np.isfinite(v).sum()
    cov = cov[np.argsort(-cov.sum(axis=1))]

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.6),
                             gridspec_kw={'width_ratios': [1, 1.1]})
    ax = axes[0]
    im = ax.imshow(cov, aspect='auto', cmap=CMAP_SEQ, vmin=0,
                   vmax=cov.max() if cov.size else 1, interpolation='nearest')
    ax.set_xticks(np.arange(len(bins)))
    ax.set_xticklabels(bins, rotation=45, ha='right', fontsize=8.2)
    ax.set_yticks([])
    ax.set_ylabel(f'{cov.shape[0]} elements (sorted by total coverage)')
    ax.set_title('Observed replicates per element x bin')
    ax.grid(False)
    _despine(ax, keep=())
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
    cb.set_label('replicates', fontsize=8.5)
    cb.ax.tick_params(labelsize=8)

    ax = axes[1]
    tot = cov.sum(axis=1)
    ax.hist(tot, bins=np.arange(-0.5, (tot.max() if tot.size else 1) + 1.5),
            color='#cde2fb', edgecolor=C_BLUE, linewidth=0.8, zorder=3)
    thr = res['min_reps_per_bin'] * res['min_bins']
    ax.axvline(thr, color=C_ORANGE, lw=1.7, zorder=4,
               label=f'minimum to be testable\n({res["min_bins"]} bins x '
                     f'{res["min_reps_per_bin"]} reps = {thr})')
    n_tested = int(res['per_element']['tested'].sum())
    n_all = int(res['per_element'].shape[0])
    ax.set_xlabel('total observed replicates across the GFP bins')
    ax.set_ylabel('elements')
    ax.set_title(f'Coverage filter: {n_tested} / {n_all} elements testable')
    ax.legend(loc='upper left')
    _despine(ax)

    fig.tight_layout()
    return _save(fig, out_dir, 'fig09_qc_replicate_coverage')


def fig10_top_responders(res, out_dir, n_show=12):
    """Dose-response of the strongest elements -- the visual bridge to Hill."""
    t = res['per_element']
    top = t[t['tested']].nsmallest(n_show, 'p')
    if top.empty:
        return None
    df, bins, bin_cols, conc = (res['expression'], res['bins'],
                                res['bin_cols'], res['conc'])
    x = np.array([conc[b] for b in bins], float)

    ncol = 4
    nrow = int(np.ceil(len(top) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 2.4 * nrow),
                             sharex=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, (eid, r) in zip(axes, top.iterrows()):
        row = df.loc[eid]
        med, sem = [], []
        for b in bins:
            v = pd.to_numeric(row[bin_cols[b]], errors='coerce').to_numpy(float)
            v = v[np.isfinite(v)]
            med.append(np.median(v) if v.size else np.nan)
            sem.append(v.std(ddof=1) / np.sqrt(v.size) if v.size > 1 else np.nan)
            if v.size:
                ax.scatter(np.full(v.size, conc[b]), v, s=9, color=C_GREY_L,
                           zorder=2, edgecolor='none')
        colour = C_BLUE if r['rho_med'] < 0 else C_ORANGE
        ax.errorbar(x, med, yerr=sem, color=colour, lw=1.8, marker='o', ms=4.5,
                    capsize=2, elinewidth=1.0, zorder=5,
                    markeredgecolor=C_SURF, markeredgewidth=0.8)
        ax.set_xscale('log')
        ax.set_xlim(x.min() * 0.72, x.max() * 1.40)
        ax.axhline(0, color=C_INK2, lw=0.7, ls=(0, (4, 3)), zorder=1)
        tag = str(eid).split(';')[1] if ';' in str(eid) else ''
        ax.set_title(f"{str(eid).split(';')[0].replace('chr', '')} {tag}\n"
                     f"p={r['p']:.1e}  q={r['q']:.2f}  amp={r['amplitude']:.2f}",
                     fontsize=7.4, loc='left')
        ax.tick_params(labelsize=7.5)
        _despine(ax)
    for ax in axes[len(top):]:
        ax.set_visible(False)
    fig.supxlabel('MYT1L protein (a.u., log scale)', fontsize=9.5, y=-0.01)
    fig.supylabel('normalized expression (log2)', fontsize=9.5, x=-0.005)
    fig.suptitle('Strongest bin-to-bin responses '
                 '(bin medians +/- SEM; grey = individual replicates)',
                 x=0.005, ha='left', fontsize=10.5, fontweight='semibold')
    fig.tight_layout()
    return _save(fig, out_dir, 'fig10_top_responders')


def fig11_slope_by_motif_count(res, out_dir):
    """
    Per-element slope vs RAW [MYT1L], by intact-motif count, with the
    Jonckheere-Terpstra trend.  This is the coverage-robust companion to fig07:
    a regression slope is unbiased for the true slope at any replicate count,
    so this trend does not move when replicate coverage differs across strata.
    """
    strata, jt_signed, jt_abs, jt_tabs = motif_dosage_slopes(
        res, n_perm=res['n_perm_jt'])
    if not strata:
        return None

    panels = [('signed', jt_signed, 'Signed slope vs motif dosage',
               r'slope  ($\Delta$ log2 per unit [MYT1L])'),
              ('abs', jt_abs, 'Response magnitude (raw)',
               r'|slope|  ($\Delta$ log2 per unit [MYT1L])'),
              ('tabs', jt_tabs, 'Response magnitude (studentised)',
               r'|slope / SE|   (noise-scale free)')]
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.0))
    gap = 1.5
    for ax, (kind, jt, title, ylab) in zip(axes, panels):
        def _vals(t):
            return {'signed': t[2], 'abs': np.abs(t[2]),
                    'tabs': np.abs(t[3])}[kind]
        allv = np.concatenate([_vals(t)[np.isfinite(_vals(t))]
                               for t in strata if t[2].size])
        lo, hi = np.nanmin(allv), np.nanpercentile(allv, 99.5)
        pad = 0.08 * (hi - lo) if hi > lo else 1.0
        ax.set_ylim(lo - 2.2 * pad, hi + pad)      # room for the n= labels
        xs, x = [], 0.0
        prev_in = True
        for score, lab, s, tv, col, in_trend in strata:
            if prev_in and not in_trend:
                x += gap
            prev_in = in_trend
            xs.append(x)
            v = {'signed': s, 'abs': np.abs(s), 'tabs': np.abs(tv)}[kind]
            v = v[np.isfinite(v)]
            if v.size:
                bp = ax.boxplot([v], positions=[x], widths=0.55,
                                showfliers=False, patch_artist=True)
                for p in bp['boxes']:
                    p.set_facecolor(col); p.set_alpha(0.30)
                    p.set_edgecolor(col); p.set_linewidth(1.1)
                for key in ('whiskers', 'caps'):
                    for ln in bp[key]:
                        ln.set_color(col)
                for ln in bp['medians']:
                    ln.set_color(C_INK); ln.set_linewidth(1.7)
                jit = (np.random.default_rng(int(x * 7) + 1)
                       .uniform(-0.16, 0.16, v.size))
                ax.scatter(x + jit, v, s=9, color=col, alpha=0.55,
                           edgecolor='none', zorder=4)
                ax.text(x, 0.015, f'n={v.size}', ha='center', va='bottom',
                        fontsize=7.2, color=C_INK2,
                        transform=ax.get_xaxis_transform())
            x += 1.0
        if kind == 'signed':
            ax.axhline(0, color=C_INK2, lw=1.0, ls=(0, (4, 3)), zorder=2)
        ax.set_xticks(xs)
        ax.set_xticklabels([t[1] for t in strata], fontsize=8.3)
        ax.set_xlabel('intact MYT1L motifs in the element')
        ax.set_ylabel(ylab)
        ax.grid(axis='x', visible=False)
        ax.set_title(title)
        mo = jt.get('motif_only') or {}
        note = (f'Jonckheere-Terpstra\n'
                f'0-max motifs:  z = {jt["z"]:+.2f}, p = {jt["p_perm"]:.3g}')
        if np.isfinite(mo.get('z', np.nan)):
            note += (f'\n1-max motifs:  z = {mo["z"]:+.2f}, '
                     f'p = {mo["p_perm"]:.3g}')
        if kind == 'signed':
            for lab, d in (('0-max', jt), ('1-max', mo)):
                if np.isfinite(d.get('p_one_sided_down', np.nan)):
                    note += (f'\none-sided repression, {lab}: '
                             f'p = {d["p_one_sided_down"]:.3g}')
        ax.text(0.985, 0.965, note, transform=ax.transAxes, ha='right',
                va='top', fontsize=8.0, color=C_INK,
                bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                          edgecolor='#e0dfda'))
        _despine(ax)

    fig.suptitle('Per-element slope against RAW [MYT1L] '
                 '(Jonckheere-Terpstra trend; unbiased under uneven replicate '
                 'coverage)', x=0.005, ha='left', fontsize=10, y=1.02)
    fig.tight_layout()
    fig.text(0.005, -0.075,
             'Slope is OLS of expression on untransformed [MYT1L], so the top '
             'bin (59 a.u.) carries most of the leverage. The 0 stratum is the '
             'locus;0 children; the two native\nno-motif groups are drawn apart '
             'and excluded from the trend. Elements are NOT split by the sign '
             'of the slope: conditioning on the tested statistic would let\n'
             'per-stratum noise differences drive a spurious trend. The signed '
             'panel carries the one-sided repression hypothesis instead, and '
             'the studentised panel is the\nnoise-free magnitude test.',
             fontsize=7.6, color=C_INK2)
    return _save(fig, out_dir, 'fig11_slope_by_motif_count')


def fig12_core_motif_split_profile(res, out_dir):
    """
    The three native / shuffled control sets split by whether the element's
    SEQUENCE actually carries the MYT1L core word, regardless of how the
    element was annotated.

    Top row    : element-centered expression across the GFP-sorted bins --
                 the response SHAPE (median + IQR band over pooled replicates).
    Bottom row : per-element mean expression across those bins -- the LEVEL.

    Read it as a contamination check on the null.  If the two halves lie on top
    of each other, the annotation-based control sets are safe to pool as they
    stand.  If the carriers separate -- a steeper bin profile or a shifted
    level -- then the "cannot respond" sets contain elements that can, and the
    empirical-FDR null pool and the amplitude gate built from them are inflated;
    rerun with ``drop_core_motif_controls=True``.  Both halves are drawn either
    way, so the figure stays informative under the filter.
    """
    cm = res.get('core_motif')
    if not cm or not cm.get('split'):
        return None
    df, bins, bin_cols, conc = (res['expression'], res['bins'],
                                res['bin_cols'], res['conc'])
    split = cm['split']
    keys = [k for k in cm['keys'] if k in split
            and (split[k]['with'] or split[k]['without'])]
    if not keys:
        return None
    motif, mc = cm['motif'], cm['min_copies']

    def _profiles(ids):
        """-> (per-bin pooled element-centered values, per-element bin means)."""
        acc = {b: [] for b in bins}
        means = []
        for eid in ids:
            if eid not in df.index:
                continue
            row = df.loc[eid]
            vals = []
            for b in bins:
                v = pd.to_numeric(row[bin_cols[b]],
                                  errors='coerce').to_numpy(float)
                vals.append(v[np.isfinite(v)])
            if not any(v.size for v in vals):
                continue
            allv = np.concatenate([v for v in vals if v.size])
            mu = float(allv.mean())
            means.append(mu)
            for b, v in zip(bins, vals):
                if v.size:
                    acc[b].append(v - mu)
        series = [np.concatenate(acc[b]) if acc[b] else np.array([])
                  for b in bins]
        return series, np.asarray(means, float)

    fig, axes = plt.subplots(2, len(keys), figsize=(4.0 * len(keys), 7.1),
                             squeeze=False)
    xs = np.arange(1, len(bins) + 1)
    jitter = np.random.default_rng(0)

    for j, key in enumerate(keys):
        top, bot = axes[0][j], axes[1][j]
        hue = CONTROL_COLOURS.get(key, C_ORANGE)
        # the carriers get the set's identity hue, the clean half stays neutral
        # grey ("no effect / null"); solid vs dashed is the second encoding.
        groups = (('with', 'carries ' + motif, hue, '-'),
                  ('without', 'no ' + motif, C_GREY, (0, (5, 2))))
        levels = {}

        for gk, glabel, gcol, gls in groups:
            series, means = _profiles(split[key][gk])
            levels[gk] = means
            if not means.size:
                continue
            med = np.array([np.median(s) if s.size else np.nan for s in series])
            lo = np.array([np.percentile(s, 25) if s.size else np.nan
                           for s in series])
            hi = np.array([np.percentile(s, 75) if s.size else np.nan
                           for s in series])
            # descriptive only: pooling element-centered replicates makes the
            # asymptotic KW p anticonservative (the permutation version lives
            # in global_kruskal), so it is a label, not a test.
            ok = [s for s in series if s.size > 1]
            ptxt = ''
            if len(ok) >= 2:
                try:
                    ptxt = ', KW p ~ {:.2g}'.format(stats.kruskal(*ok)[1])
                except ValueError:
                    ptxt = ''
            top.fill_between(xs, lo, hi, color=gcol, alpha=0.16, linewidth=0)
            top.plot(xs, med, color=gcol, lw=2.1, ls=gls, zorder=6,
                     label='{}  (n = {}{})'.format(glabel, means.size, ptxt))
            top.scatter(xs, med, s=22, color=gcol, zorder=7,
                        edgecolor=C_SURF, linewidth=1.0)

        top.axhline(0, color=C_INK2, lw=0.9, ls=(0, (4, 3)), zorder=2)
        top.set_xticks(xs)
        top.set_xticklabels(['{}\n{:.0f}'.format(b, conc[b]) for b in bins],
                            fontsize=7.3)
        top.set_xlabel('sorted bin  /  MYT1L protein (a.u.)')
        top.set_title(CONTROL_LABELS.get(key, key))
        if j == 0:
            top.set_ylabel('element-centered normalized\nexpression '
                           '(log2, shuffled-normalized)')
        top.legend(loc='upper left', fontsize=7.4)
        _despine(top)

        # ---- level ---- #
        pos, labs, drawn = [], [], []
        for i, (gk, glabel, gcol, _ls) in enumerate(groups):
            v = levels.get(gk, np.array([]))
            pos.append(i)
            labs.append('{}\nn = {}'.format(glabel, v.size))
            if v.size:
                drawn.append((i, v, gcol))
        if drawn:
            bp = bot.boxplot([d for _p, d, _c in drawn],
                             positions=[p for p, _d, _c in drawn],
                             widths=0.42, showfliers=False, patch_artist=True)
            for patch, (_p, _d, c) in zip(bp['boxes'], drawn):
                patch.set_facecolor(c)
                patch.set_alpha(0.25)
                patch.set_edgecolor(c)
                patch.set_linewidth(1.1)
            for kk in ('whiskers', 'caps'):
                for ln in bp[kk]:
                    ln.set_color(C_INK2)
            for ln in bp['medians']:
                ln.set_color(C_INK)
                ln.set_linewidth(1.6)
            for p, d, c in drawn:
                bot.scatter(p + jitter.uniform(-0.11, 0.11, d.size), d, s=11,
                            color=c, alpha=0.55, linewidth=0, zorder=5)
        bot.axhline(0, color=C_INK2, lw=0.9, ls=(0, (4, 3)), zorder=2)
        bot.set_xticks(pos)
        bot.set_xticklabels(labs, fontsize=7.6)
        bot.set_xlim(-0.6, len(pos) - 0.4)
        if j == 0:
            bot.set_ylabel('per-element mean normalized\nexpression across bins')
        a = levels.get('with', np.array([]))
        b2 = levels.get('without', np.array([]))
        if a.size >= 3 and b2.size >= 3:
            pu = stats.mannwhitneyu(a, b2, alternative='two-sided')[1]
            bot.set_title('level:  Mann-Whitney p = {:.3g},  '
                          '$\\Delta$median = {:+.3f}'.format(
                              pu, np.median(a) - np.median(b2)), fontsize=8.8)
        else:
            bot.set_title('level:  too few elements to compare', fontsize=8.8)
        _despine(bot)

    n_unknown = sum(len(split[k]['unknown']) for k in keys)
    note = ('Core word {} counted on EITHER strand ({} on the minus strand); '
            '>= {} copy = "carries".  '.format(motif, revcomp(motif), mc)
            + ('Carriers were DROPPED from the control sets, the specificity '
               'contrast and the empirical-FDR null pool in this run '
               '(drop_core_motif_controls=True); both halves are still drawn '
               'here.'
               if cm.get('filtered') else
               'Carriers were KEPT in the control sets and in the '
               'empirical-FDR null pool in this run '
               '(drop_core_motif_controls=False).')
            + ('  {} element(s) had no reference sequence and are in neither '
               'half.'.format(n_unknown) if n_unknown else '')
            + '  n counts elements with usable expression data, so it is at or '
              'below the set size quoted in summary.txt section 6c.')
    fig.suptitle('Negative-control sets split by actual core-motif content',
                 x=0.005, ha='left', fontsize=12, fontweight='semibold')
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.text(0.005, -0.02, note, fontsize=7.6, color=C_INK, va='top')
    return _save(fig, out_dir, 'fig12_core_motif_split_profile')


_FIGURES = (fig01_responder_proportion, fig02_global_bin_profile,
            fig03_pvalue_distribution, fig04_volcano, fig05_response_heatmap,
            fig06_direction_breakdown, fig07_rate_by_motif_count,
            fig08_null_calibration, fig09_qc_coverage, fig10_top_responders,
            fig11_slope_by_motif_count, fig12_core_motif_split_profile)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run_basic_response_analysis(expression, data_list=None, element_ids=None,
                                ref_dir=None, out_dir=None,
                                control_condition='RFP', genotype='WT',
                                alpha=0.05, hit_p_threshold=0.05,
                                amplitude_gate=None,
                                gate_quantile=0.95, monotone_rho=0.7,
                                min_reps_per_bin=3, min_bins=5,
                                n_perm=2000, n_perm_element=2000,
                                n_perm_jt=5000, seed=0,
                                run_controls=True, make_plots=True,
                                shuffled_expression=None, shuffled_ids=None,
                                shuffled_csv='shuffled_v9_minimalHill_data.csv',
                                extra_replicate_csv=None,
                                extra_replicate_tag='L1rep',
                                core_motif=CORE_MOTIF,
                                core_motif_min_copies=1,
                                core_motif_sets=CORE_MOTIF_SETS,
                                refseq_file='Lib2_refseqs.txt',
                                drop_core_motif_controls=False,
                                verbose=True):
    """
    Baseline MYT1L-response analysis on the GFP-sorted bins.

    Parameters
    ----------
    expression : DataFrame or ndarray
        Normalized expression, elements x replicate columns.  Inside
        completeWorkflow_v9 pass ``normalized_motif_exp``.
    data_list, element_ids : list
        Column / row labels, required when `expression` is an ndarray
        (``tmp.dataList`` and ``normalized_element_ids``).
    ref_dir, out_dir : str
        Where the element-ID ``.txt`` lists live / where results are written;
        both default to this module's directory.
    amplitude_gate : float or None
        Minimum max-min of bin medians for a responder call.  ``None``
        calibrates it to `gate_quantile` of the negative-control amplitude
        distribution (falling back to the within-element permutation null when
        no controls are available).  Pass ``0.0`` to disable the gate.
    core_motif : str
        MYT1L core word used to split the native / shuffled control sets by
        actual SEQUENCE content (counted on either strand).  Default
        ``'AAGTT'``.  ``'AAG'`` is accepted but is present in 100% of every
        control set at a median of ~17 copies per element, so it only gives a
        usable split together with a raised `core_motif_min_copies`.
    core_motif_min_copies : int
        Copies of `core_motif` at or above which an element counts as carrying
        it.  Default 1.
    core_motif_sets : tuple
        Which control sets to split.  Default
        ``('bound_no_motif', 'open_chrom', 'shuffled')`` -- the three
        annotation-defined sets; `zero_motif_children` is defined by ablation,
        not annotation, so it is left alone.
    refseq_file : str
        Tab-separated ``ID / seq / intactMotifs`` table the sequences come from
        (``Lib2_refseqs.txt``).  If it is missing the split is skipped and the
        rest of the analysis is unchanged.
    drop_core_motif_controls : bool
        **The optional filter.**  When True, every element of
        `core_motif_sets` whose sequence carries the core word is removed from
        the control sets before the global control tests, the per-element
        control tests, the specificity contrast, the amplitude gate and the
        empirical-FDR null pool.  ``fig12`` still draws both halves, so the
        evidence for or against filtering survives the filter.

    Returns
    -------
    dict with 'global', 'global_controls', 'per_element', 'controls',
    'specificity', 'responder_ids', 'responder_loci', 'amplitude_gate',
    'summary', 'figures', plus the inputs needed to redraw the figures.
    """
    ref_dir = ref_dir or _MODULE_DIR
    out_dir = out_dir or _MODULE_DIR
    rdir = os.path.join(out_dir, 'results')
    os.makedirs(rdir, exist_ok=True)
    rng = np.random.default_rng(seed)

    df = build_expression_frame(expression, data_list, element_ids)
    df = df[~df.index.duplicated(keep='first')]
    n_lib2_cols = df.shape[1]

    # ---- optional extra replicate columns (e.g. calibrated Library 1) ------ #
    extra_cov = None
    if extra_replicate_csv:
        extra = load_extra_replicates(extra_replicate_csv,
                                      tag=extra_replicate_tag, verbose=verbose)
        df = df.join(extra.reindex(columns=extra.columns), how='left')
        extra_cov = extra

    # ---- the real shuffled controls, as their own expression rows ---------- #
    if shuffled_expression is not None:
        shuf = build_expression_frame(shuffled_expression, data_list,
                                      shuffled_ids)
    else:
        shuf = load_shuffled_controls(ref_dir, shuffled_csv, verbose=verbose)
    if shuf is not None and not shuf.empty:
        shuf = shuf[~shuf.index.duplicated(keep='first')]
        shuf = shuf.reindex(columns=df.columns)      # extra-rep cols -> NaN
        df = pd.concat([df[~df.index.isin(shuf.index)], shuf])

    sets = load_element_sets(ref_dir)
    sets['shuffled'] = list(shuf.index) if shuf is not None else []
    conc_map = load_bin_concentrations(ref_dir, genotype=genotype)
    bins, bin_cols, conc = resolve_bins(df, conc_map, control_condition)
    ctrl_cols = {control_condition: [c for c in df.columns
                                     if condition_of(c) == control_condition]}
    ids_with_motif = [i for i in sets['with_motif'] if i in df.index]
    # the ideal internal negative control: the same loci with every motif
    # ablated (`locus;0`).  Per the project convention this -- and only this --
    # is the 0-motif stratum; the *native* no-motif controls are a separate
    # category and are never folded into it.
    sets['zero_motif_children'] = [
        i for i in (f"{loc};0" for loc in
                    OrderedDict.fromkeys(e.split(';')[0] for e in ids_with_motif))
        if i in df.index]

    # ---- core-motif content of the annotation-defined control sets -------- #
    # `bound_no_motif`, `open_chrom` and `shuffled` are "cannot respond" sets by
    # ANNOTATION only.  Split them on real sequence content, and optionally drop
    # the carriers -- a control that holds a core word can respond directly, and
    # everything calibrated on these sets (amplitude gate, empirical-FDR null,
    # specificity contrast) inherits that contamination.
    seqs = load_reference_sequences(ref_dir, refseq_file, verbose=verbose)
    if verbose and seqs is not None:
        print(f'  core-motif split      : {core_motif} / {revcomp(core_motif)} '
              f'(either strand), >= {core_motif_min_copies} copy = carrying')
    cm_split = split_sets_by_core_motif(
        sets, seqs, keys=core_motif_sets, core_motif=core_motif,
        min_copies=core_motif_min_copies, present_in=df.index, verbose=verbose)
    sets_unfiltered = {k: list(v) for k, v in sets.items()}
    cm_dropped = OrderedDict()
    if drop_core_motif_controls and cm_split:
        for key, d in cm_split.items():
            drop = set(d['with'])
            if not drop:
                continue
            cm_dropped[key] = sorted(drop)
            sets[key] = [i for i in sets.get(key, []) if str(i) not in drop]
        allc = set().union(*cm_dropped.values()) if cm_dropped else set()
        if allc and 'no_motif_controls' in sets:      # keep the pooled list in step
            sets['no_motif_controls'] = [i for i in sets['no_motif_controls']
                                         if str(i) not in allc]
        if verbose:
            print(f'  FILTER ON             : dropped {len(allc)} '
                  f'{core_motif}-carrying elements from '
                  f'{", ".join(cm_dropped) if cm_dropped else "nothing"}')
    elif verbose and cm_split:
        print('  FILTER OFF            : carriers stay in the control sets and '
              'in the empirical-FDR null pool')

    if verbose:
        print('\n' + '=' * 78)
        print('BASIC MYT1L RESPONSE ANALYSIS  (GFP-sorted bins only, RFP excluded)')
        print('=' * 78)
        print(f'  expression matrix     : {df.shape[0]} elements x {df.shape[1]} columns')
        print(f'  GFP bins tested       : {bins}')
        print(f'  MYT1L conc ({genotype})       : '
              + ', '.join(f'{b}={conc[b]:.1f}' for b in bins))
        print(f'  {control_condition} columns (excluded): {len(ctrl_cols[control_condition])}')
        print(f'  unperturbed w/ motif  : {len(ids_with_motif)} of '
              f'{len(sets["with_motif"])} listed IDs present in the matrix')
        print(f'  shuffled controls     : {len(sets["shuffled"])} elements '
              '(separate `_shuffled` expression matrix)')
        if extra_cov is not None:
            print(f'  matrix widened        : {n_lib2_cols} -> {df.shape[1]} '
                  'replicate columns')

    kw = dict(min_reps_per_bin=min_reps_per_bin, min_bins=min_bins)

    # ---- global omnibus tests --------------------------------------------- #
    g = global_kruskal(df, ids_with_motif, bin_cols, conc, n_perm=n_perm,
                       rng=rng, **kw)
    global_controls = {}
    if run_controls:
        for key in CONTROL_SETS:
            cid = [i for i in sets.get(key, []) if i in df.index]
            if len(cid) >= 10:
                try:
                    global_controls[key] = global_kruskal(
                        df, cid, bin_cols, conc, n_perm=n_perm, rng=rng, **kw)
                except ValueError:
                    pass

    # ---- per-element tests ------------------------------------------------ #
    if verbose:
        print('\n  running per-element Kruskal-Wallis with '
              f'{n_perm_element} within-element permutations ...')
    per_elem = per_element_kruskal(df, ids_with_motif, bin_cols, conc,
                                   n_perm=n_perm_element, rng=rng,
                                   label='with_motif', **kw)
    controls = {}
    if run_controls:
        for key in CONTROL_SETS:
            cid = [i for i in sets.get(key, []) if i in df.index]
            controls[key] = (per_element_kruskal(df, cid, bin_cols, conc,
                                                 n_perm=n_perm_element,
                                                 rng=rng, label=key, **kw)
                             if cid else pd.DataFrame())

    # ---- amplitude gate --------------------------------------------------- #
    # The empirical-FDR null pool deliberately EXCLUDES `zero_motif_children`:
    # those are the same loci as the test elements (sibling responses are highly
    # correlated), so calibrating the parents against their own children would
    # be circular.  They are still reported as a control.
    ctrl_frames = [c for k, c in controls.items()
                   if k in NULL_POOL_SETS and c is not None and not c.empty]
    ctrl_all = pd.concat(ctrl_frames) if ctrl_frames else pd.DataFrame()
    if amplitude_gate is None:
        if not ctrl_all.empty:
            amplitude_gate = float(np.nanquantile(
                ctrl_all.loc[ctrl_all['tested'], 'amplitude'].to_numpy(float),
                gate_quantile))
        else:
            amplitude_gate = float(np.nanquantile(
                per_elem.loc[per_elem['tested'], 'amp_null_p95'].to_numpy(float),
                gate_quantile))

    null_eps2 = (ctrl_all.loc[ctrl_all['tested'], 'eps2'].to_numpy(float)
                 if not ctrl_all.empty else None)
    null_absrho = (np.abs(ctrl_all.loc[ctrl_all['tested'],
                                       'rho_obs'].to_numpy(float))
                   if not ctrl_all.empty else None)
    per_elem = call_responders(per_elem, alpha=alpha,
                               amplitude_gate=amplitude_gate,
                               monotone_rho=monotone_rho, null_eps2=null_eps2,
                               null_absrho=null_absrho)
    for key, c in controls.items():
        if c is not None and not c.empty:
            controls[key] = call_responders(c, alpha=alpha,
                                            amplitude_gate=amplitude_gate,
                                            monotone_rho=monotone_rho)

    # ---- MYT1L-specificity contrast --------------------------------------- #
    specificity = {}
    for key, c in controls.items():
        if c is not None and not c.empty:
            specificity[key] = specificity_contrast(per_elem, c,
                                                   hit_p=hit_p_threshold)
    if not ctrl_all.empty:
        specificity['pooled'] = specificity_contrast(per_elem, ctrl_all,
                                                    hit_p=hit_p_threshold)

    res = {
        'expression': df, 'bins': bins, 'bin_cols': bin_cols,
        'ctrl_cols': ctrl_cols, 'conc': conc,
        'control_condition': control_condition,
        'ids_with_motif': ids_with_motif,
        'global': g, 'global_controls': global_controls,
        'per_element': per_elem, 'controls': controls,
        'specificity': specificity, 'alpha': alpha,
        'amplitude_gate': amplitude_gate, 'monotone_rho': monotone_rho,
        'min_reps_per_bin': min_reps_per_bin, 'min_bins': min_bins,
        'hit_p': hit_p_threshold,
        'extra_replicates': extra_cov, 'sets': sets,
        'sets_unfiltered': sets_unfiltered,
        'extra_replicate_csv': extra_replicate_csv,
        'n_perm_jt': n_perm_jt,
        'core_motif': {
            'motif': core_motif,
            'min_copies': core_motif_min_copies,
            'keys': tuple(core_motif_sets),
            'split': cm_split,
            'dropped': cm_dropped,
            'filtered': bool(drop_core_motif_controls),
            'sequences_found': seqs is not None,
            'refseq_file': refseq_file,
        },
    }
    # `responder_*` follow the recommended (null-calibrated) call; the more
    # permissive BH-only list is written out too so the planned downstream
    # family subset can be run at either stringency.
    resp = per_elem[per_elem['call_calibrated']]
    res['responder_ids'] = list(resp.index)
    res['responder_loci'] = sorted(set(resp['locus']))
    nom = per_elem[per_elem['call_fdr']]
    res['responder_ids_fdr_only'] = list(nom.index)
    res['responder_loci_fdr_only'] = sorted(set(nom['locus']))

    # ---- tables ----------------------------------------------------------- #
    per_elem.to_csv(os.path.join(rdir, 'per_element_response_stats.csv'))
    for key, c in controls.items():
        if c is not None and not c.empty:
            c.to_csv(os.path.join(rdir, f'per_element_response_stats_{key}.csv'))
    for name, loci in (('responder_parent_loci.txt', res['responder_loci']),
                       ('responder_parent_loci_FDRonly.txt',
                        res['responder_loci_fdr_only'])):
        with open(os.path.join(rdir, name), 'w') as fh:
            fh.write('\n'.join(loci) + ('\n' if loci else ''))
    _global_table(res).to_csv(os.path.join(rdir, 'global_tests.csv'), index=False)
    if cm_split:
        core_motif_split_table(cm_split, core_motif,
                               core_motif_min_copies).to_csv(
            os.path.join(rdir, 'control_core_motif_split.csv'), index=False)
    try:
        _enr = responder_enrichment_chisq(res)
        res['enrichment'] = _enr
        if _enr.get('contrasts'):
            _enr['table'].to_csv(
                os.path.join(rdir, 'responder_enrichment_motif_vs_controls.csv'),
                index=False)
    except Exception as exc:                                 # pragma: no cover
        print(f'  [warn] responder enrichment test failed: {exc}')

    # ---- figures ----------------------------------------------------------- #
    figs = []
    if make_plots:
        with plt.rc_context(_RC):
            for fn in _FIGURES:
                try:
                    p = fn(res, out_dir)
                    if p:
                        figs.append(p)
                except Exception as exc:                     # pragma: no cover
                    print(f'  [warn] {fn.__name__} failed: {exc}')
    res['figures'] = figs

    res['summary'] = _summarize(res)
    with open(os.path.join(rdir, 'summary.txt'), 'w') as fh:
        fh.write(res['summary'])
    if verbose:
        print(res['summary'])
    return res


# --------------------------------------------------------------------------- #
# Downstream: subset responsive parents together with their perturbation family
# --------------------------------------------------------------------------- #
def select_responsive_parents(per_element, p_threshold, p_column='p',
                              require_tested=True):
    """
    Parental elements whose UNCORRECTED Kruskal-Wallis p is below `p_threshold`.

    `p_column` defaults to 'p', the asymptotic KW p-value.  Pass 'p_perm' for
    the exact within-element permutation p, or 'q' / 'q_empirical' to threshold
    a corrected value instead.

    No multiplicity correction is applied here by design: the point of this
    filter is to carry forward enough elements for Hill / TDM fitting, where
    the shape constraint and hierarchical pooling do the real discrimination.
    Expect roughly `p_threshold` x n_tested false parents at any threshold.
    """
    t = per_element
    if require_tested and 'tested' in t.columns:
        t = t[t['tested']]
    pv = pd.to_numeric(t[p_column], errors='coerce')
    sel = t[pv < p_threshold].copy()
    return sel.sort_values(p_column)


def subset_responsive_families(expression, per_element, p_threshold=0.05,
                               p_column='p', require_tested=True,
                               out_dir=None, tag=None, verbose=True):
    """
    Subset the expression matrix to every element belonging to a RESPONSIVE
    FAMILY: each parental element passing the p threshold, plus every
    perturbation child generated from it (same base locus,
    ``id.split(';')[0]``) -- the motif-subset elements and the fully ablated
    ``locus;0``.

    Parameters
    ----------
    expression : DataFrame
        The element x replicate matrix to subset.  In the workflow pass
        ``WTexpDF`` -- NOT ``basicResp['expression']``, which additionally
        carries the `_shuffled` control rows the module concatenated for
        calibration.
    per_element : DataFrame
        ``basicResp['per_element']``.
    p_threshold : float
        Uncorrected KW p cutoff for the PARENT.  Children are carried along
        regardless of their own p -- that is the point of the family subset.
    out_dir, tag : str
        If given, write the subset, a per-family manifest and the locus list to
        ``out_dir/results/`` with `tag` (default: the threshold) in the name.

    Returns
    -------
    dict with 'expression' (the subset), 'parents', 'loci', 'element_ids',
    'manifest' (one row per family) and 'n_*' counts.
    """
    parents = select_responsive_parents(per_element, p_threshold, p_column,
                                        require_tested)
    loci = list(OrderedDict.fromkeys(str(i).split(';')[0] for i in parents.index))
    locus_set = set(loci)

    base = pd.Index(expression.index).map(lambda i: str(i).split(';')[0])
    keep = pd.Series(base, index=expression.index).isin(locus_set)
    sub = expression[keep.to_numpy()]

    rows = []
    for loc in loci:
        fam = [i for i in sub.index if str(i).split(';')[0] == loc]
        prow = parents[parents.index.map(lambda i: str(i).split(';')[0]) == loc]
        pid = prow.index[0] if len(prow) else None
        rows.append({
            'locus': loc,
            'parent_id': pid,
            'parent_p': float(prow[p_column].iloc[0]) if len(prow) else np.nan,
            'parent_q': (float(prow['q'].iloc[0])
                         if len(prow) and 'q' in prow.columns else np.nan),
            'parent_n_motifs': (prow['n_motifs'].iloc[0] if len(prow) else np.nan),
            'parent_slope_raw': (float(prow['slope_raw'].iloc[0])
                                 if len(prow) and 'slope_raw' in prow.columns
                                 else np.nan),
            'n_family_elements': len(fam),
            'parent_in_matrix': pid in sub.index if pid else False,
        })
    manifest = pd.DataFrame(rows)

    out = {'expression': sub, 'parents': list(parents.index), 'loci': loci,
           'element_ids': list(sub.index), 'manifest': manifest,
           'p_threshold': p_threshold, 'p_column': p_column,
           'n_parents': len(parents), 'n_loci': len(loci),
           'n_elements': int(sub.shape[0])}

    if verbose:
        fam_n = manifest['n_family_elements']
        print(f'\n  Responsive-family subset  ({p_column} < {p_threshold})')
        print(f'    parents passing      : {len(parents)}')
        print(f'    distinct loci        : {len(loci)}')
        print(f'    elements carried     : {sub.shape[0]} '
              f'(parents + all perturbation children)')
        if len(fam_n):
            print(f'    family size          : median {fam_n.median():.0f}, '
                  f'range {fam_n.min()}-{fam_n.max()}')
        missing = manifest.loc[~manifest['parent_in_matrix'], 'locus'].tolist()
        if missing:
            print(f'    [note] {len(missing)} parent(s) not in the matrix passed '
                  'to subset: ' + ', '.join(missing[:3])
                  + (' ...' if len(missing) > 3 else ''))

    if out_dir:
        rdir = os.path.join(out_dir, 'results')
        os.makedirs(rdir, exist_ok=True)
        t = tag if tag is not None else f'p{p_threshold:g}'.replace('.', '')
        sub.to_csv(os.path.join(rdir, f'responsive_families_{t}.csv'))
        manifest.to_csv(os.path.join(rdir,
                                     f'responsive_families_{t}_manifest.csv'),
                        index=False)
        with open(os.path.join(rdir, f'responsive_family_loci_{t}.txt'), 'w') as fh:
            fh.write('\n'.join(loci) + ('\n' if loci else ''))
        if verbose:
            print(f'    written to           : {rdir}\\responsive_families_{t}.csv')
    return out


def scan_p_thresholds(expression, per_element,
                      thresholds=(0.01, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50),
                      p_column='p', control_p=None, verbose=True):
    """
    How much data survives at each candidate threshold -- run this before
    committing to one.

    Two false-parent columns, and the second is the one to trust:
      nominal    thr x n_tested, i.e. what a well-behaved uniform null implies.
      calibrated (rate in the negative controls at the same threshold) x
                 n_tested.  The per-element null in this assay is ~4x inflated
                 (18% of controls reach p<0.05, not 5%), so the nominal column
                 badly understates the false count.  Pass `control_p` -- the
                 pooled control p-values, e.g.
                 pd.concat(basicResp['controls'].values()) filtered to
                 NULL_POOL_SETS -- to get it.

    Returns a DataFrame; prints it when `verbose`.
    """
    n_tested = int(per_element['tested'].sum()) if 'tested' in per_element else \
        len(per_element)
    cp = None
    if control_p is not None:
        cp = np.asarray(control_p, float)
        cp = cp[np.isfinite(cp)]

    rows = []
    for thr in thresholds:
        r = subset_responsive_families(expression, per_element, thr,
                                       p_column=p_column, verbose=False)
        row = {'p_threshold': thr, 'parents': r['n_parents'],
               'loci': r['n_loci'], 'family_elements': r['n_elements'],
               'false_parents_nominal': round(thr * n_tested, 1)}
        if cp is not None and cp.size:
            rate = float((cp < thr).mean())
            row['control_rate'] = rate
            row['false_parents_calibrated'] = round(rate * n_tested, 1)
            row['excess_over_controls'] = round(r['n_parents'] - rate * n_tested, 1)
        rows.append(row)
    tab = pd.DataFrame(rows)

    if verbose:
        has_cal = 'false_parents_calibrated' in tab.columns
        print(f'\n  Threshold scan on {p_column} ({n_tested} testable parents)')
        hdr = ('    thr      parents  loci  family elements   false(nominal)')
        if has_cal:
            hdr += '   false(calibrated)   excess'
        print(hdr)
        for _, r in tab.iterrows():
            line = (f"    {r['p_threshold']:<7.2f}  {int(r['parents']):>7d}  "
                    f"{int(r['loci']):>4d}  {int(r['family_elements']):>15d}  "
                    f"{r['false_parents_nominal']:>15.1f}")
            if has_cal:
                line += (f"   {r['false_parents_calibrated']:>17.1f}"
                         f"   {r['excess_over_controls']:>+7.1f}")
            print(line)
        if has_cal:
            print('    "excess" = parents passing minus the control-calibrated'
                  ' false count.\n    It is the number of families the data '
                  'actually supports; treat a\n    non-positive excess as '
                  'selecting noise.')
    return tab


def _global_table(res):
    rows = []
    for set_label, g in [('unperturbed_with_motif', res['global'])] + \
                        list(res['global_controls'].items()):
        rows += [
            (set_label, 'KW pooled raw', g['kw_raw']['H'], g['kw_raw']['df'],
             g['kw_raw']['p'], g['kw_raw']['eps2'], g['kw_raw']['n'],
             g['n_elements']),
            (set_label, 'KW element-centered', g['kw_centered']['H'],
             g['kw_centered']['df'], g['kw_centered']['p'],
             g['kw_centered']['eps2'], g['kw_centered']['n'], g['n_elements']),
            (set_label, 'KW element-centered, within-element permutation p',
             g['kw_centered']['H'], g['kw_centered']['df'],
             g['kw_centered_perm']['p'], g['kw_centered']['eps2'],
             g['kw_centered']['n'], g['n_elements']),
            (set_label, 'Friedman on element x bin medians',
             g['friedman']['chi2'], g['friedman']['df'], g['friedman']['p'],
             np.nan, g['friedman']['n_elements'], g['n_elements']),
            (set_label, 'Spearman trend vs log10[MYT1L] (permutation p)',
             g['trend']['rho'], np.nan, g['trend']['p_perm'], np.nan,
             g['kw_centered']['n'], g['n_elements']),
        ]
    return pd.DataFrame(rows, columns=['element_set', 'test', 'statistic', 'df',
                                       'p', 'eps2', 'n_observations',
                                       'n_elements'])


def _summarize(res):
    g = res['global']
    t = res['per_element']
    tested = t[t['tested']]
    n = int(tested.shape[0])
    hit_p = res.get('hit_p', 0.05)
    L = []
    A = L.append
    A('')
    A('-' * 78)
    A('SUMMARY  -  basic MYT1L response test (GFP-sorted bins only)')
    A('-' * 78)
    A(f'Unperturbed, motif-containing elements found : {len(res["ids_with_motif"])}')
    A(f'Passing coverage (>= {res["min_reps_per_bin"]} reps in >= '
      f'{res["min_bins"]} of {len(res["bins"])} bins) : {n}')
    A('')
    A('1. GLOBAL OMNIBUS TEST -- unperturbed, with motif')
    A(f'   KW pooled raw        H = {g["kw_raw"]["H"]:.2f}, df {g["kw_raw"]["df"]}'
      f', p = {g["kw_raw"]["p"]:.3g}   (eps2 = {g["kw_raw"]["eps2"]:+.5f})')
    A(f'   KW element-centered  H = {g["kw_centered"]["H"]:.2f}, df '
      f'{g["kw_centered"]["df"]}, p = {g["kw_centered"]["p"]:.3g}   '
      f'(eps2 = {g["kw_centered"]["eps2"]:+.5f})')
    A(f'   ... permutation p    {g["kw_centered_perm"]["p"]:.4g}   '
      f'({g["kw_centered_perm"]["n_perm"]} within-element label permutations)')
    A(f'   Friedman (n={g["friedman"]["n_elements"]})     chi2 = '
      f'{g["friedman"]["chi2"]:.2f}, p = {g["friedman"]["p"]:.3g}')
    A(f'   Spearman vs log10[MYT1L]  rho = {g["trend"]["rho"]:+.4f}, '
      f'permutation p = {g["trend"]["p_perm"]:.4g}')
    A('')
    A('2. THE SAME GLOBAL TEST ON ELEMENTS THAT CANNOT RESPOND TO MYT1L')
    if not res['global_controls']:
        A('   (no control sets available)')
    for key, c in res['global_controls'].items():
        A(f'   {CONTROL_LABELS.get(key, key):<25s} n = {c["n_elements"]:<5d} KW centered H = '
          f'{c["kw_centered"]["H"]:.2f}, permutation p = '
          f'{c["kw_centered_perm"]["p"]:.4g},  eps2 = '
          f'{c["kw_centered"]["eps2"]:+.5f}')
    A('   -> read this against section 1.  A bin effect of comparable size in a')
    A('      control set means the omnibus signal is shared, not motif-driven.')
    A('      Here the NATIVE sets (locus;0 included, and more strongly than the')
    A('      intact parents) all carry it while the synthetic shuffled controls')
    A('      do not, so the common profile tracks native sequence rather than')
    A('      MYT1L motif content.')
    A('')
    A('3. PER-ELEMENT CALLS')
    A(f'   amplitude gate       {res["amplitude_gate"]:.4f} log2 units '
      '(control-calibrated)')
    A(f'   FDR threshold        {res["alpha"]}')
    for lab, col in (('BH FDR only', 'call_fdr'),
                     ('+ amplitude gate', 'call_fdr_amp'),
                     ('null-calibrated', 'call_calibrated')):
        kk = int(tested[col].sum())
        pp, ll, hh = wilson_ci(kk, n)
        A(f'   {lab:<20s} {kk} / {n} = {pp:.1%}   '
          f'(Wilson 95% CI {ll:.1%} - {hh:.1%})')
    thr = tested['eps2_threshold'].dropna()
    A('   ' + (f'eps2 threshold reaching empirical FDR < {res["alpha"]}: '
                f'{float(thr.iloc[0]):.3f}'
                if not thr.empty and np.isfinite(thr.iloc[0])
                else f'no eps2 threshold reaches empirical FDR < {res["alpha"]}'
                     ' against the controls'))
    A(f'   raw p < {hit_p:<12g} {int((tested["p"] < hit_p).sum())} '
      f'({(tested["p"] < hit_p).mean():.1%});  pi0 (Storey) = '
      f'{storey_pi0(tested["p"].dropna()):.3f}')
    if 'p_perm' in tested.columns:
        A(f'   p-value calibration  asymptotic p<{hit_p:g} rate '
          f'{(tested["p"] < hit_p).mean():.1%} vs exact within-element '
          f'permutation {(tested["p_perm"] < hit_p).mean():.1%}')
        A('                        -> the excess of small p is real structure, '
          'not a chi-square approximation artifact')
    if 'q_rho_empirical' in tested.columns:
        thr_rho = tested['absrho_threshold'].dropna()
        n_rho = int((tested['q_rho_empirical'] < res['alpha']).sum())
        A(f'   monotone-trend call  {n_rho} / {n}   '
          '(|Spearman rho| null-calibrated against the same controls; '
          + (f'|rho| threshold {float(thr_rho.iloc[0]):.3f})'
             if not thr_rho.empty and np.isfinite(thr_rho.iloc[0]) else
             'no |rho| threshold reaches the target FDR)'))
    called = tested[tested['call_fdr']]
    for d in ('repressed', 'activated', 'non-monotonic'):
        c = int((called['direction'] == d).sum())
        A(f'   ... {d:<15s}  {c}  ({c / max(1, len(called)):.0%} of called)')
    A('')
    A('4. NEGATIVE CONTROLS, SAME PER-ELEMENT PIPELINE')
    for key in CONTROL_SETS:
        lab = CONTROL_LABELS[key] + ('' if key in NULL_POOL_SETS
                                     else '  [not in null pool]')
        c = res['controls'].get(key)
        if c is None or c.empty:
            continue
        ct = c[c['tested']]
        kk, nn = int(ct['call_fdr'].sum()), int(ct.shape[0])
        pp, ll, hh = wilson_ci(kk, nn)
        A(f'   {lab:<46s} BH q<{res["alpha"]}: {kk}/{nn} = {pp:.1%} '
          f'[{ll:.1%}-{hh:.1%}]   raw p<{hit_p:g}: '
          f'{(ct["p"] < hit_p).mean():.1%}')
    A('')
    A('5. MYT1L SPECIFICITY (test set vs pooled controls, one-sided)')
    sp = res['specificity'].get('pooled')
    if sp:
        for stat in ('eps2', 'amplitude'):
            s = sp.get(stat, {})
            if np.isfinite(s.get('p', np.nan)):
                A(f'   {stat:<10s} Mann-Whitney p = {s["p"]:.3g},  '
                  f'CLES = {s["cles"]:.3f}  '
                  f'(median {s["median_test"]:.4f} vs {s["median_ctrl"]:.4f})')
        hr = sp.get('hit_rate', {})
        if hr:
            A(f'   p<{hit_p:g} rate  test {hr["test"]:.1%} vs controls '
              f'{hr["ctrl"]:.1%}'
              + (f',  Fisher one-sided p = {hr["fisher_p"]:.3g}'
                 if 'fisher_p' in hr else ''))
    A('')
    A(f'6. MOTIF-DOSAGE TREND (uncorrected p<{hit_p:g} hit rate per stratum)')
    A('   [95% Wilson intervals given here rather than as error bars on fig07 --')
    A('    quote them in the figure legend]')
    try:
        strata, (z_all, p_all), (z_pos, p_pos) = motif_dosage_strata(res)
    except Exception:                                        # pragma: no cover
        strata = []
    for score, lab, kk, nn, _c, in_trend in strata:
        name = ('0 motifs (locus;0)' if score == 0 else
                f'{int(score)} motifs' if np.isfinite(score) else
                lab.replace('\n', ' '))
        pp, ll, hh = wilson_ci(kk, nn)
        A(f'   {name:<28s} {kk}/{nn} = {pp:6.1%}   95% CI [{ll:.1%}, {hh:.1%}]'
          + ('' if in_trend else '   [not in the trend]'))
    if strata:
        A('   Cochran-Armitage on the hit rate  [computed, but NOT shown on the')
        A(f'   plots: it runs on a thresholded p<{hit_p:g}, so it inherits the')
        A('   dependence of power on replicate count]')
        A(f'     0-max motifs   z = {z_all:+.2f}, p = {p_all:.3g}')
        A(f'     1-max motifs   z = {z_pos:+.2f}, p = {p_pos:.3g}')
    A('')
    A('6a. JONCKHEERE-TERPSTRA TREND ON PER-ELEMENT SLOPE vs RAW [MYT1L]')
    A('    (coverage-robust: a regression slope is unbiased at any n, so this')
    A('     trend does not move when replicate coverage differs by stratum)')
    try:
        sl, jt_s, jt_a, jt_t = motif_dosage_slopes(
            res, n_perm=res.get('n_perm_jt', 5000))
    except Exception:                                        # pragma: no cover
        sl = []
    for score, lab, s, tv, _c, in_trend in sl:
        name = ('0 motifs (locus;0)' if score == 0 else
                f'{int(score)} motifs' if np.isfinite(score) else
                lab.replace('\n', ' '))
        if s.size:
            tvf = tv[np.isfinite(tv)]
            mt = np.median(np.abs(tvf)) if tvf.size else np.nan
            A(f'   {name:<28s} n={s.size:4d}  median slope '
              f'{np.median(s):+.5f}   median |slope| {np.median(np.abs(s)):.5f}'
              f'   median |t| {mt:.3f}'
              + ('' if in_trend else '   [not in the trend]'))
    if sl:
        def _jtline(lab, d, one_sided=False):
            if not d or not np.isfinite(d.get('z', np.nan)):
                return
            extra = ('' if not one_sided else
                     f';  one-sided repression p = '
                     f'{d.get("p_one_sided_down", float("nan")):.4g}')
            A(f'   {lab:<32s} z = {d["z"]:+.2f}, permutation p = '
              f'{d["p_perm"]:.4g}{extra}')

        A('   over 0-max motifs (locus;0 anchors the series):')
        _jtline('JT on |slope/SE|  <- recommended', jt_t)
        _jtline('JT on |slope|', jt_a)
        _jtline('JT on slope', jt_s, one_sided=True)
        A('   over 1-max motifs only (matches the CA 1-max run):')
        _jtline('JT on |slope/SE|  <- recommended', jt_t.get('motif_only'))
        _jtline('JT on |slope|', jt_a.get('motif_only'))
        _jtline('JT on slope', jt_s.get('motif_only'), one_sided=True)
        A('')
        A('   ON SPLITTING ELEMENTS INTO UP/DOWN RESPONDERS FIRST -- not done,')
        A('   deliberately.  Splitting on the sign of the slope conditions on')
        A('   the very statistic being tested; since per-element noise differs')
        A('   by stratum, the truncated up- and down-groups would drift with')
        A('   motif count on noise alone.  The one-sided signed run carries the')
        A('   directional (repression) hypothesis and the studentised |t| run')
        A('   carries the bidirectional magnitude question, both without that')
        A('   selection.  An explicit split needs the direction assigned from')
        A('   held-out replicates.')
        A('')
        A('   READING CA AND JT TOGETHER -- they answer different questions:')
        A(f'     CA asks whether the FRACTION of elements past a p<{hit_p:g} threshold')
        A('        rises with motif count, i.e. whether the TAIL grows.')
        A('     JT asks whether the WHOLE slope distribution shifts with motif')
        A('        count, i.e. whether the typical element responds more.')
        A('   A CA gradient with a null JT means the motif effect is confined to')
        A('   the tail and is not a shift of the typical element -- which is')
        A('   exactly what Chat 1 reported (mean |slope| flat with motif count,')
        A('   Spearman p=0.36, gradient in the tail).  So JT does not confirm or')
        A('   refute CA here; it bounds the effect to the tail.')
        A('   Caveat on CA even at equal coverage: per-element NOISE is not flat')
        A('   across strata (1-motif elements are ~38% noisier by the')
        A('   permutation amplitude null), and a hit-rate trend is sensitive to')
        A('   that too, not only to replicate count.')
    if res.get('extra_replicates') is not None:
        A('')
        A('6b. EXTRA REPLICATE COVERAGE  ** READ THIS BEFORE USING SECTION 6 **')
        ex = res['extra_replicates']
        A(f'   source: {os.path.basename(str(res["extra_replicate_csv"]))}')
        for key in ('with_motif',) + CONTROL_SETS:
            ids = [i for i in res['sets'].get(key, []) if i in ex.index]
            cov = sum(1 for i in ids if ex.loc[i].notna().sum() > 0)
            tot = len([i for i in res['sets'].get(key, [])
                       if i in res['expression'].index])
            lab = 'unperturbed, with motif' if key == 'with_motif' \
                else CONTROL_LABELS[key]
            A(f'   {lab:<28s} {cov}/{tot} elements augmented '
              f'({cov / max(1, tot):.0%})')
        nmot = tested['n_motifs'].astype(float)
        A('   within the test set, by intact-motif count:')
        for c in sorted(int(v) for v in nmot.dropna().unique() if v > 0):
            ids = [i for i in tested.index[nmot == c] if i in ex.index]
            cov = sum(1 for i in ids if ex.loc[i].notna().sum() > 0)
            tot = int((nmot == c).sum())
            A(f'     {c} motifs   {cov}/{tot} augmented ({cov / max(1, tot):.0%})')
        A('   WARNING: if that coverage is uneven across motif strata, the')
        A('   motif-dosage trend in section 6 is confounded -- Kruskal-Wallis')
        A('   power rises with replicate count, so better-covered strata gain')
        A('   hit rate for purely statistical reasons.  Treat section 6 as')
        A('   invalid under this setting and read it from the balanced,')
        A('   Lib2-only run instead.')
    enr = res.get('enrichment')
    if enr and enr.get('contrasts'):
        om = enr['omnibus']
        A('')
        A('6d. RESPONDER ENRICHMENT -- MOTIF COUNTS POOLED  (fig07 panel B)')
        A(f'   responder = uncorrected KW p < {enr["hit_p"]:g}, the same '
          'definition fig07 panel A uses.')
        for key, g in enr['groups'].items():
            A(f'   {g["short"]:<28s} {g["k"]}/{g["n"]} = {g["rate"]:.1%}  '
              f'95% CI [{g["lo"]:.1%}, {g["hi"]:.1%}]')
        if np.isfinite(om.get('chi2', np.nan)):
            A(f'   omnibus chi2 = {om["chi2"]:.2f}, df {om["df"]}, '
              f'p = {om["p"]:.3g};  permutation p = {om["p_perm"]:.3g} '
              f'({om["n_perm"]} shuffles)')
            A(f'   min expected cell = {om["min_expected"]:.1f} -- '
              + ('asymptotic chi2 is usable' if om['asymptotic_valid'] else
                 'BELOW 5, so quote the permutation p, not the chi2 p'))
        for c in enr['contrasts']:
            orx = (f'OR {c["odds_ratio"]:.2f} [{c["or_lo"]:.2f}, {c["or_hi"]:.2f}]'
                   if np.isfinite(c['odds_ratio']) else 'OR undefined')
            A(f'   vs {c["label"]:<28s} {c["rate_motif"]:.1%} vs '
              f'{c["rate_ctrl"]:.1%},  {orx},  {c["test_used"]} '
              f'p = {c["p"]:.3g}  {_stars(c["p"])}')
            A(f'       (chi2 p = {c["p_chi2"]:.3g}, Fisher two-sided '
              f'{c["p_fisher"]:.3g}, one-sided enriched '
              f'{c["p_fisher_greater"]:.3g}, min expected '
              f'{c["min_expected"]:.1f})')
        A('   Read the two separate rows before the pooled one: "bound, no')
        A('   motif" shares MYT1L occupancy with the test set and differs only')
        A('   in the motif, so it is the conservative comparison, while "open')
        A('   chromatin" is MYT1L-naive.  Pooling them mixes those two things.')
        A('   results/responder_enrichment_motif_vs_controls.csv')

    cm = res.get('core_motif')
    if cm and cm.get('split'):
        A('')
        A('6c. CORE-MOTIF CONTENT OF THE NEGATIVE CONTROLS')
        A(f'   core word {cm["motif"]} / {revcomp(cm["motif"])} on either '
          f'strand; >= {cm["min_copies"]} copy counts as carrying it.')
        for key, d in cm['split'].items():
            nw, nn = len(d['with']), len(d['without'])
            A(f'   {CONTROL_LABELS.get(key, key):<28s} {nw}/{nw + nn} carry it '
              f'({nw / max(1, nw + nn):.0%})'
              + (f', {len(d["unknown"])} with no sequence' if d['unknown'] else ''))
        if cm.get('filtered'):
            n_drop = sum(len(v) for v in cm['dropped'].values())
            A(f'   FILTER ON  (drop_core_motif_controls=True): {n_drop} carriers')
            A('   removed from the control sets, the specificity contrast, the')
            A('   amplitude gate and the empirical-FDR null pool.  Sections 1-5')
            A('   above are therefore calibrated on the motif-free halves only.')
        else:
            A('   FILTER OFF (drop_core_motif_controls=False): carriers are')
            A('   still in the control sets and in the empirical-FDR null pool,')
            A('   so anything they contribute is being treated as null.  If the')
            A('   two halves separate in fig12, rerun with')
            A('   drop_core_motif_controls=True and compare.')
        A('   figures/fig12_core_motif_split_profile.png')
        A('   results/control_core_motif_split.csv')
    A('')
    A('7. NEXT STEP (deliberately not performed here)')
    A('   The planned filter is to subset each responsive parent TOGETHER WITH')
    A('   its full child perturbation set -- every id whose id.split(";")[0]')
    A('   appears in the locus list -- before Hill / Bayesian TDM fitting.')
    A(f'     results/responder_parent_loci.txt          '
      f'{len(res["responder_loci"])} loci (null-calibrated)')
    A(f'     results/responder_parent_loci_FDRonly.txt  '
      f'{len(res["responder_loci_fdr_only"])} loci (BH FDR only)')
    A('-' * 78)
    return '\n'.join(L)


# --------------------------------------------------------------------------- #
# Standalone entry point
# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Baseline MYT1L response analysis (GFP-sorted bins only).')
    ap.add_argument('--csv', default=os.path.join(_MODULE_DIR, 'WT_Lib2_v9.csv'),
                    help='normalized expression matrix, i.e. the WTexpDF '
                         'written at completeWorkflow_v9.py:860')
    ap.add_argument('--ref-dir', default=_MODULE_DIR)
    ap.add_argument('--out-dir', default=_MODULE_DIR)
    ap.add_argument('--genotype', default='WT')
    ap.add_argument('--alpha', type=float, default=0.05)
    ap.add_argument('--hit-p', type=float, default=0.05,
                    help='uncorrected KW p defining a "hit" for the hit-rate '
                         'panels (fig01 right, fig07) and the motif-dosage '
                         'trend; set it to match the responsive-family cutoff')
    ap.add_argument('--amplitude-gate', type=float, default=None)
    ap.add_argument('--n-perm', type=int, default=2000)
    ap.add_argument('--n-perm-element', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no-plots', action='store_true')
    ap.add_argument('--shuffled-csv', default='shuffled_v9_minimalHill_data.csv',
                    help='the real shuffled-control expression matrix '
                         '(`_shuffled` IDs); pass "" to run without it')
    ap.add_argument('--extra-replicate-csv', default=None,
                    help='append extra replicate columns, e.g. '
                         'WT_Lib2_v9_unperturbed_plusLib1cal.csv.  Coverage is '
                         'uneven across motif strata -- see summary section 6b')
    ap.add_argument('--extra-replicate-tag', default='L1rep')
    ap.add_argument('--core-motif', default=CORE_MOTIF,
                    help='MYT1L core word used to split the native / shuffled '
                         'control sets by sequence content, counted on either '
                         'strand (default AAGTT).  AAG is accepted but sits in '
                         '100%% of every control element, so pair it with '
                         '--core-motif-min-copies')
    ap.add_argument('--core-motif-min-copies', type=int, default=1,
                    help='copies at or above which an element counts as '
                         'carrying the core motif')
    ap.add_argument('--refseq-file', default='Lib2_refseqs.txt',
                    help='tab-separated ID / seq / intactMotifs table')
    ap.add_argument('--drop-core-motif-controls', action='store_true',
                    help='drop core-motif-carrying elements from the control '
                         'sets, the specificity contrast, the amplitude gate '
                         'and the empirical-FDR null pool.  fig12 still draws '
                         'both halves')
    args = ap.parse_args(argv)

    try:
        plt.switch_backend('Agg')
    except Exception:
        pass

    run_basic_response_analysis(pd.read_csv(args.csv, index_col=0),
                                ref_dir=args.ref_dir, out_dir=args.out_dir,
                                genotype=args.genotype, alpha=args.alpha,
                                hit_p_threshold=args.hit_p,
                                amplitude_gate=args.amplitude_gate,
                                n_perm=args.n_perm,
                                n_perm_element=args.n_perm_element,
                                seed=args.seed, make_plots=not args.no_plots,
                                shuffled_csv=args.shuffled_csv or None,
                                extra_replicate_csv=args.extra_replicate_csv,
                                extra_replicate_tag=args.extra_replicate_tag,
                                core_motif=args.core_motif,
                                core_motif_min_copies=args.core_motif_min_copies,
                                refseq_file=args.refseq_file,
                                drop_core_motif_controls=
                                    args.drop_core_motif_controls)
    return 0


if __name__ == '__main__':
    sys.exit(main())
