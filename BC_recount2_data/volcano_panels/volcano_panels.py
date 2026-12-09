"""
volcano_panels.py
=================

One 3 x 3 figure combining the three per-element-type views:

    columns : 'MYT1L-bound, with motif' | 'MYT1L-bound, no motif' | 'Open chromatin'
              (whatever order `element_groups` has)
    row 1   : expression-vs-shuffled volcano      (analyze_expression_vs_shuffled_volcano)
    row 2   : activated / repressed counts per [MYT1L] condition (plot_significance_counts)
    row 3   : cond_a vs cond_b boxplots of the activated elements (run_activated_element_followup)

The original functions each open their own figure and call plt.show(), so they
cannot draw into a shared grid.  The ax-level drawers below reproduce their
styling one panel at a time; the statistics are NOT re-implemented - they come
from the same functions the originals use (volcano_stat_fn,
count_significant_by_condition, select_activated, compare_two_conditions), so
the numbers match the stand-alone figures exactly.

Usage (from a volcano.py cell, after the normalization block has run)
-----
    sys.path.insert(0, r"C:\\Users\\jdlab\\Desktop\\myt1l\\lentiMPRA\\sortSeq_all\\all_posthoc_and_plotting\\volcano_panels")
    import volcano_panels, importlib; importlib.reload(volcano_panels)

    panel = volcano_panels.plot_three_group_panel(
        element_groups=element_groups,
        normalized_motif_exp=normalized_motif_exp,
        normalized_element_ids=normalized_element_ids,
        normalization_results=normalization_results,
        sample_names=tmp.dataList,
        conditions=conditions,
        volcano_stat_fn=calculate_expression_vs_shuffled_volcano_statistics,
        volcano_condition='RFP',
        savepath=None)

Optional row 4 (rfp_bin_step_analysis panels A-C, titles off): pass
step_groups.  Everything can also be loaded from the exported CSVs in WT/ or
G527R/, without running the workflow:

    d = volcano_panels.load_genotype_csvs(os.path.join(VP_DIR, 'G527R'))
    panel = volcano_panels.plot_three_group_panel(
        element_groups=element_groups,
        normalized_motif_exp=d['normalized_motif_exp'],
        normalized_element_ids=d['normalized_element_ids'],
        normalization_results=d['normalization_results'],
        sample_names=d['sample_names'],
        conditions=d['conditions'],
        volcano_stat_fn=calculate_expression_vs_shuffled_volcano_statistics,
        step_groups=d['step_groups'])
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))        # all_posthoc_and_plotting: shared palette
import fig_style as fs

# Manuscript display labels (figure text only; IDs/keys stay raw)
sys.path.insert(0, r"C:\Users\jdlab\Desktop\myt1l\lentiMPRA\sortSeq_all\all_posthoc_and_plotting\update_naming")
from gene_labels import condition_label, relabel_conditions

from activated_elements import (
    load_element_id_list,
    subset_by_element_ids,
    select_activated,
    compare_two_conditions,
    count_significant_by_condition,
    repel_labels,
    _obstacle_boxes,
    _display_id,
    _stars,
)


import rfp_bin_step_analysis as rfp_step


_XLABEL_VOLCANO ='Mean Normalized Expression\n[log2(RNA/DNA) − shuffled mean]'
_YLABEL_VOLCANO = '−log10(p-value)'


# =============================================================================
# loading from the exported CSVs (WT/ or G527R/), no workflow run needed
# =============================================================================

def _read_expression_csv(path):
    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(str)
    return df


def _find_csv(genotype_dir, include, exclude=()):
    hits = [f for f in os.listdir(genotype_dir) if f.endswith('.csv')
            and all(k in f for k in include) and not any(k in f for k in exclude)]
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one CSV in {genotype_dir} matching "
                                f"{include} (excluding {list(exclude)}), found {hits}")
    return os.path.join(genotype_dir, hits[0])


def _condition_means(df):
    """Average replicate columns to one mean per condition (rfp_bin_step_analysis)."""
    groups = {}
    for c in df.columns:
        groups.setdefault(c.split('_rep')[0], []).append(c)
    out = pd.DataFrame({k: df[v].mean(axis=1, skipna=True) for k, v in groups.items()})
    return out.reindex(columns=rfp_step.CONDS)


def load_genotype_csvs(genotype_dir):
    """
    Rebuild what plot_three_group_panel needs from the CSVs the workflow writes.

    The main CSV is `normalized_motif_exp` (WTexpDF) and the shuffled CSV is
    normalization_results['normalized_shuffled_expression'], i.e. raw shuffled
    minus the per-sample shuffled mean.  Handing the normalized shuffled matrix
    in as 'shuffled_expression' with every 'shuffled_means' = 0 gives the volcano
    reference distribution exactly (raw - mean == normalized - 0).
    'test_expression' (raw) is not exported, so value_source='raw' is unavailable.

    Returns dict with normalized_motif_exp, normalized_element_ids,
    normalization_results, sample_names, conditions, and step_groups (the five
    (label, condition-mean frame, colour) groups of rfp_bin_step_analysis.load()).
    """
    skip = ('unperturbed', 'openChrom', 'shuffled', 'responsiveFamilies', 'preNorm')
    main = _read_expression_csv(_find_csv(genotype_dir, ('Lib2',), skip))
    shuf = _read_expression_csv(_find_csv(genotype_dir, ('shuffled',)))
    withmotif = _read_expression_csv(_find_csv(genotype_dir, ('unperturbed',), ('NoMotif',)))
    nomotif = _read_expression_csv(_find_csv(genotype_dir, ('unperturbedNoMotif',)))
    openchrom = _read_expression_csv(_find_csv(genotype_dir, ('openChrom',), ('shuf_unpert',)))

    sample_names = list(main.columns)
    shuf = shuf.reindex(columns=sample_names)
    conditions = list(dict.fromkeys(s.split('_')[0] for s in sample_names))
    exp = main.values.astype(float)
    ids = list(main.index)
    normalization_results = {
        'normalized_expression': exp,
        'test_element_ids': ids,
        'shuffled_expression': shuf.values.astype(float),
        'normalized_shuffled_expression': shuf.values.astype(float),
        'shuffled_ids': list(shuf.index),
        'shuffled_means': {s: 0.0 for s in sample_names},
        'sample_names': sample_names,
    }

    # step-row groups, same definitions as rfp_bin_step_analysis.load()
    cm = _condition_means(main)
    idx = cm.index.to_series()
    ni = idx.map(rfp_step.nint)
    oc = idx.isin(set(openchrom.index))
    step_groups = [
        ('Unperturbed',            cm.loc[idx.isin(set(withmotif.index)).values], fs.TYPE['Unperturbed']),
        ('Fully Perturbed',        cm.loc[((~oc) & (ni == 0)).values],            fs.TYPE['Fully Perturbed']),
        ('MYT1L-bound, no motif',  cm.loc[idx.isin(set(nomotif.index)).values],   fs.TYPE['MYT1L-bound, no motif']),
        ('Open Chromatin Control', cm.loc[oc.values],                             fs.TYPE['Open Chromatin Control']),
        ('Shuffled Control',       _condition_means(shuf),                        fs.TYPE['Shuffled Control']),
    ]
    return dict(normalized_motif_exp=exp, normalized_element_ids=ids,
                normalization_results=normalization_results,
                sample_names=sample_names, conditions=conditions,
                step_groups=step_groups)


# =============================================================================
# ax-level drawers
# =============================================================================

def draw_volcano(ax, stats, effect_size_cutoff=0.25, pval_cutoff=0.05,
                 point_size=8, alpha=0.5, title=None, legend_loc='upper right',
                 label_ids=None, label_style='trim_motif', label_fontsize=6.5):
    """
    One expression-vs-shuffled volcano on `ax`; same marks as
    create_expression_vs_shuffled_volcano_plots() (single-axis path).

    label_ids : optional element IDs to ring and label with leader lines.  Call
    draw_volcano_labels() after the figure layout is final instead of passing
    them here if the panel will still be resized.
    """
    if not stats:
        ax.text(0.5, 0.5, 'No data', transform=ax.transAxes,
                ha='center', va='center')
        if title:
            ax.set_title(title, fontsize=10)
        return

    es = np.array([s['effect_size'] for s in stats])
    lp = np.array([s['log10_pvalue'] for s in stats], dtype=float)
    su = np.array([s['sig_up'] for s in stats])
    sd = np.array([s['sig_down'] for s in stats])
    ns = ~su & ~sd

    leg_labels = {
        fs.NS:  'Not significant',
        fs.ACT: f'Up (FC>{effect_size_cutoff}, p<{pval_cutoff})',
        fs.REP: f'Down (FC<-{effect_size_cutoff}, p<{pval_cutoff})',
    }
    for mask, c in [(ns, fs.NS), (sd, fs.REP), (su, fs.ACT)]:
        if mask.any():
            ax.scatter(es[mask], lp[mask], c=c, s=point_size, alpha=alpha,
                       linewidths=0, label=leg_labels[c])

    log10_thresh = -np.log10(pval_cutoff)
    ax.axhline(y=log10_thresh, color='black', linestyle=':', linewidth=1.2, alpha=0.8)
    ax.axvline(x=effect_size_cutoff, color='black', linestyle=':', linewidth=1.2, alpha=0.8)
    ax.axvline(x=-effect_size_cutoff, color='black', linestyle=':', linewidth=1.2, alpha=0.8)

    n_up, n_down = int(su.sum()), int(sd.sum())
    ax.text(0.02, 0.98,
            f'↑ {n_up}   ↓ {n_down}   ns {len(stats) - n_up - n_down}\n'
            f'n = {len(stats)} elements',
            transform=ax.transAxes, verticalalignment='top', fontsize=8,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    ax.set_xlabel(_XLABEL_VOLCANO, fontsize=9)
    ax.set_ylabel(_YLABEL_VOLCANO, fontsize=9)
    if title:
        ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, loc=legend_loc, framealpha=0.8)
    ax.grid(True, alpha=0.2)

    if label_ids:
        draw_volcano_labels(ax, stats, label_ids, point_size=point_size,
                            label_style=label_style, label_fontsize=label_fontsize)


def draw_volcano_labels(ax, stats, label_ids, point_size=8,
                        label_style='trim_motif', label_fontsize=6.5):
    """Ring + leader-line label the given IDs on a volcano drawn by draw_volcano()."""
    by_id = {str(s['element_id']): k for k, s in enumerate(stats)}
    idx = [by_id[str(i)] for i in label_ids if str(i) in by_id]
    if not idx:
        return []
    es = np.array([s['effect_size'] for s in stats])
    lp = np.array([s['log10_pvalue'] for s in stats], dtype=float)
    idx = [k for k in idx if np.isfinite(lp[k])]
    if not idx:
        return []
    avoid = _obstacle_boxes(ax)     # legend + count box, before labels exist
    ax.scatter(es[idx], lp[idx], s=point_size * 3.2, facecolors='none',
               edgecolors='black', linewidths=0.7, zorder=15)
    repel_labels(ax, es[idx], lp[idx],
                 [_display_id(stats[k]['element_id'], label_style) for k in idx],
                 all_x=es, all_y=lp, avoid_boxes=avoid, fontsize=label_fontsize)
    return [str(stats[k]['element_id']) for k in idx]


def draw_significance_counts(ax, counts_group, conditions,
                             value='count', style='diverging',
                             effect_size_cutoff=0.25, pval_cutoff=0.05,
                             color_up=fs.ACT, color_down=fs.REP, bar_alpha=0.9,
                             bar_height=0.62, annotate=True, xmax=None,
                             title=None, show_xlabel=True, show_ylabel=True):
    """
    One panel of plot_significance_counts() on `ax`.

    counts_group : rows of count_significant_by_condition() for ONE group.
    xmax : bar-length scale; pass the max over all groups to keep the row of
           panels on one scale (the stand-alone function's sharex=True).
    """
    if value == 'percent':
        up_col, dn_col, unit = 'pct_activated', 'pct_repressed', '%'
        xlabel = ('% of elements significant\n'
                  f'(|effect| > {effect_size_cutoff}, p < {pval_cutoff})')
    else:
        up_col, dn_col, unit = 'n_activated', 'n_repressed', ''
        xlabel = ('Number of elements\n'
                  f'(|effect| > {effect_size_cutoff}, p < {pval_cutoff})')

    def _fmt(v):
        return f'{v:.1f}{unit}' if value == 'percent' else f'{int(v)}'

    sub = counts_group.set_index('condition')
    n_cond = len(conditions)
    y_pos = np.arange(n_cond)[::-1].astype(float)   # first condition on top
    up = np.array([sub.loc[c, up_col] if c in sub.index else 0.0
                   for c in conditions], dtype=float)
    dn = np.array([sub.loc[c, dn_col] if c in sub.index else 0.0
                   for c in conditions], dtype=float)
    lim = xmax if xmax is not None else max(1.0, np.nanmax(np.r_[up, dn]))

    if style == 'grouped':
        off = bar_height / 4.0
        ax.barh(y_pos + off, up, height=bar_height / 2.0, color=color_up,
                alpha=bar_alpha, edgecolor='black', linewidth=0.5, label='Activated')
        ax.barh(y_pos - off, dn, height=bar_height / 2.0, color=color_down,
                alpha=bar_alpha, edgecolor='black', linewidth=0.5, label='Repressed')
        ax.set_xlim(0, lim * 1.18)
        if annotate:
            for ys, vals in ((y_pos + off, up), (y_pos - off, dn)):
                for y, v in zip(ys, vals):
                    if v > 0:
                        ax.text(v, y, ' ' + _fmt(v), va='center', ha='left', fontsize=7)
    else:
        ax.barh(y_pos, up, height=bar_height, color=color_up, alpha=bar_alpha,
                edgecolor='black', linewidth=0.5, label='Activated')
        ax.barh(y_pos, -dn, height=bar_height, color=color_down, alpha=bar_alpha,
                edgecolor='black', linewidth=0.5, label='Repressed')
        ax.axvline(0.0, color='black', lw=0.9)
        ax.set_xlim(-lim * 1.22, lim * 1.22)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{abs(v):g}'))
        if annotate:
            for y, v in zip(y_pos, up):
                if v > 0:
                    ax.text(v, y, ' ' + _fmt(v), va='center', ha='left', fontsize=7)
            for y, v in zip(y_pos, dn):
                if v > 0:
                    ax.text(-v, y, _fmt(v) + ' ', va='center', ha='right', fontsize=7)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(relabel_conditions(conditions), fontsize=8)
    ax.set_ylim(-0.7, n_cond - 0.3)
    if show_ylabel:
        ax.set_ylabel('[MYT1L] condition', fontsize=9)
    if show_xlabel:
        ax.set_xlabel(xlabel, fontsize=9)
    if title:
        ax.set_title(title, fontsize=10)
    ax.grid(True, axis='x', alpha=0.2)
    ax.set_axisbelow(True)


def draw_condition_boxplots(ax, expression, element_ids, sample_names, elements,
                            stats_df, cond_a='RFP', cond_b='bin1-1', offset_a=0.0,
                            label_style='trim_motif', color_a=fs.COND_A,
                            color_b=fs.COND_B, annotate='p', show_points=True,
                            ylabel=None, title=None, show_legend=True,
                            tick_fontsize=7, annot_fontsize=6.5,
                            empty_message='No activated elements'):
    """
    All `elements` of plot_condition_boxplots() on a single `ax` (the
    stand-alone function wraps every 8 elements onto a new row).

    Returns the y-range the panel needs (lo, hi), so a row of panels can be put
    on a common scale afterwards.
    """
    def _cols(cond):
        return np.array([i for i, s in enumerate(sample_names)
                         if str(s).split('_')[0] == cond], dtype=int)

    elements = [str(e) for e in elements if stats_df is not None
                and len(stats_df) and str(e) in stats_df.index]
    if title:
        ax.set_title(title, fontsize=10)
    ax.set_ylabel(ylabel or 'Normalized expression\n[log2(RNA/DNA) − shuffled mean]',
                  fontsize=9)
    if not elements:
        ax.text(0.5, 0.5, empty_message, transform=ax.transAxes,
                ha='center', va='center', fontsize=9, color='0.35')
        ax.set_xticks([])
        return None

    # A cell is one panel wide, so thin the annotation as elements pile up:
    # 'p' text up to 14 elements, stars up to 30, no brackets beyond that.
    n_el = len(elements)
    if annotate == 'p' and n_el > 14:
        annotate = 'stars' if n_el <= 30 else None
    if n_el > 20:
        tick_fontsize = max(4.5, tick_fontsize * 20 / n_el)

    id_index = {str(e): i for i, e in enumerate(element_ids)}
    cols_a, cols_b = _cols(cond_a), _cols(cond_b)
    rng = np.random.default_rng(0)   # deterministic jitter

    pos_a, pos_b, data_a, data_b = [], [], [], []
    for k, eid in enumerate(elements):
        r = id_index[eid]
        a = expression[r, cols_a].astype(float)
        b = expression[r, cols_b].astype(float)
        data_a.append(a[~np.isnan(a)] - offset_a)
        data_b.append(b[~np.isnan(b)])
        pos_a.append(k - 0.19)
        pos_b.append(k + 0.19)

    for data, pos, col in ((data_a, pos_a, color_a), (data_b, pos_b, color_b)):
        bp = ax.boxplot(data, positions=pos, widths=0.32, patch_artist=True,
                        showfliers=False, medianprops=dict(color='black', lw=1.2))
        for patch in bp['boxes']:
            patch.set_facecolor(col)
            patch.set_alpha(0.85)
            patch.set_edgecolor('black')
            patch.set_linewidth(0.8)

    if show_points:
        for k in range(len(elements)):
            for vals, x0 in ((data_a[k], pos_a[k]), (data_b[k], pos_b[k])):
                if len(vals):
                    jit = rng.uniform(-0.075, 0.075, size=len(vals))
                    ax.scatter(x0 + jit, vals, s=10, color='black', alpha=0.6,
                               zorder=4, linewidths=0)

    all_vals = np.concatenate([v for v in data_a + data_b if len(v)])
    lo, hi = float(np.nanmin(all_vals)), float(np.nanmax(all_vals))
    span = (hi - lo) or 1.0
    top_used = hi
    if annotate:
        gap = span * 0.06
        for k, eid in enumerate(elements):
            vmax = max(np.nanmax(data_a[k]) if len(data_a[k]) else -np.inf,
                       np.nanmax(data_b[k]) if len(data_b[k]) else -np.inf)
            y = vmax + gap
            row = stats_df.loc[eid]
            if annotate == 'stars':
                txt = row['stars']
            elif annotate == 'bh':
                txt = f"q={row['pvalue_BH']:.2g}\n{_stars(row['pvalue_BH'])}"
            else:
                txt = f"p={row['pvalue']:.2g}\n{row['stars']}"
            ax.plot([pos_a[k], pos_a[k], pos_b[k], pos_b[k]],
                    [y, y + gap * 0.35, y + gap * 0.35, y], lw=0.9, color='black')
            ax.text(k, y + gap * 0.45, txt, ha='center', va='bottom',
                    fontsize=annot_fontsize, linespacing=0.95)
            top_used = max(top_used, y + gap * (1.8 if annotate == 'stars' else 3.2))

    ax.axhline(0.0, color='0.5', lw=0.8, ls=':')
    ax.set_xticks(range(len(elements)))
    ax.set_xticklabels([_display_id(e, label_style) for e in elements],
                       rotation=45, ha='right', fontsize=tick_fontsize)
    ax.set_xlim(-0.6, len(elements) - 0.4)
    ax.grid(True, axis='y', alpha=0.2)
    if show_legend:
        handles = [plt.Rectangle((0, 0), 1, 1, facecolor=color_a, edgecolor='black',
                                 lw=0.8, label=condition_label(cond_a)),
                   plt.Rectangle((0, 0), 1, 1, facecolor=color_b, edgecolor='black',
                                 lw=0.8, label=condition_label(cond_b))]
        ax.legend(handles=handles, fontsize=7, loc='lower right',
                  framealpha=0.9, ncol=2)
    pad = span * 0.05
    lo_need = lo - pad
    ax.set_ylim(lo_need, top_used)
    return lo_need, top_used


# =============================================================================
# the 3 x 3 figure
# =============================================================================

def plot_three_group_panel(
    element_groups,
    normalized_motif_exp, normalized_element_ids, normalization_results,
    sample_names, conditions,
    volcano_stat_fn,
    volcano_condition='RFP',
    effect_size_cutoff=0.25,
    pval_cutoff=0.05,
    # row 2 (plot_significance_counts)
    count_value='count',
    count_style='diverging',
    # row 3 (run_activated_element_followup boxplots)
    cond_a='RFP', cond_b='bin1-1',
    select_condition=None,
    label_elements=None,
    max_box_elements=None,
    box_sort='cond_a',
    offset_a=0.0,
    value_source='normalized',
    annotate='p',
    label_style='trim_motif',
    # cross-panel options
    label_volcano=False,
    # row 4 (rfp_bin_step_analysis panels A-C); None = 3-row figure
    step_groups=None,
    step_row_height=5.8,
    step_compact=False,     # print-size marks in the step row (rfp_bin_step_analysis)
    share_volcano_axes=True,
    share_box_y=True,
    panel_letters=True,
    col_width=5.6,
    row_heights=(5.0, 3.6, 4.6),
    savepath=None,          # path, or list of paths (e.g. .png + .pdf)
    show=True,
):
    """
    3-column figure, one column per element group (in `element_groups` order).

    Row 1 : volcano of `volcano_condition` vs the shuffled baseline.  Each
            element type has one volcano per condition; one cell holds one of
            them.  Default 'RFP' is the panel that run_activated_element_followup
            selects the row-3 elements from, so the red points of row 1 are
            exactly the elements box-plotted in row 3.
    Row 2 : activated / repressed counts per condition (shared x scale).
    Row 3 : `cond_a` vs `cond_b` boxplots + Welch t-tests for the elements
            significantly up vs shuffled in `select_condition` (default
            `cond_a`), as run_activated_element_followup draws them.

    Parameters mirror run_activated_element_followup / plot_significance_counts:
    select_condition : None (= cond_a) | condition name | 'union'
    label_elements   : None | list of IDs | dict {group -> IDs}; overrides the
                       automatic row-3 selection, as in the follow-up function.
    max_box_elements : keep only the top N (by volcano p-value) per group in
                       row 3 - useful if a group has too many to read in one cell.
                       The cut is by volcano p-value, before box_sort reorders.
    box_sort         : row-3 order.  'cond_a' (default) = highest to lowest
                       mean `cond_a` expression (after offset_a); 'pvalue' =
                       most significant t-test first; None = selection order
                       (volcano p-value, or the caller's order if hand-picked).
    count_value      : 'count' | 'percent'
    label_volcano    : ring + label the row-3 elements on the row-1 volcano.
    share_volcano_axes, share_box_y : common x/y limits across each row.
    step_groups      : the five sequence-type groups of rfp_bin_step_analysis
                       (load_genotype_csvs()['step_groups']).  If given, a 4th
                       row adds that script's panels A (example sequences),
                       B (group averages) and C (per-element RFP -> bin1-1
                       step, ANOVA + Tukey HSD brackets), without titles.

    Returns
    -------
    dict {group -> {'volcano_stats', 'selected', 'ttests'}} plus
         '_counts' (count_significant_by_condition table),
         '_combined_ttests', and '_figure'.
    """
    groups = list(element_groups.keys())
    n_groups = len(groups)

    # ── statistics, per group ────────────────────────────────────────────────
    per_group = {}
    for group_name in groups:
        spec = element_groups[group_name]
        wanted = (load_element_id_list(spec) if isinstance(spec, str)
                  else [str(x) for x in spec])
        sub_exp, sub_ids, sub_norm = subset_by_element_ids(
            wanted, normalized_motif_exp, normalized_element_ids,
            normalization_results)
        vstats = volcano_stat_fn(
            normalized_motif_exp=sub_exp,
            normalized_element_ids=sub_ids,
            normalization_results=sub_norm,
            sample_names=sample_names,
            conditions=conditions)
        if volcano_condition not in vstats:
            raise ValueError(f"volcano_condition='{volcano_condition}' not in the "
                             f"volcano conditions for '{group_name}': {list(vstats)}")

        # row-3 element set: same rule as run_activated_element_followup
        if isinstance(label_elements, dict):
            picked = label_elements.get(group_name)
        else:
            picked = label_elements
        if picked is not None:
            if isinstance(picked, str):
                picked = load_element_id_list(picked)
            present = set(sub_ids)
            selected = [str(e) for e in dict.fromkeys(picked) if str(e) in present]
            what = 'selected'
        else:
            sel_cond = cond_a if select_condition is None else select_condition
            if sel_cond == 'union':
                conds_sel = list(vstats.keys())
                what = 'activated'
            else:
                conds_sel = [sel_cond]
                what = f'{condition_label(sel_cond)}-activated'
            best = {}
            for c in conds_sel:
                for s in select_activated(vstats[c]['stats'], effect_size_cutoff,
                                          pval_cutoff, direction='up'):
                    eid = str(s['element_id'])
                    best[eid] = min(best.get(eid, np.inf), s['pvalue'])
            selected = sorted(best, key=lambda e: best[e])
        if max_box_elements is not None and len(selected) > max_box_elements:
            print(f"  {group_name}: {len(selected)} elements, keeping the top "
                  f"{max_box_elements}")
            selected = selected[:max_box_elements]

        box_exp = sub_exp if value_source == 'normalized' else sub_norm['test_expression']
        tt = (compare_two_conditions(box_exp, sub_ids, sample_names, selected,
                                     cond_a=cond_a, cond_b=cond_b,
                                     offset_a=offset_a, group_label=group_name)
              if selected else pd.DataFrame())
        # left-to-right order of the row-3 boxes
        if not len(tt) or box_sort is None:
            box_order = selected
        elif box_sort == 'pvalue':
            box_order = list(tt.index)
        else:   # 'cond_a': highest to lowest mean cond_a expression
            box_order = list(tt[f'mean_{cond_a}']
                             .sort_values(ascending=False, kind='mergesort').index)

        per_group[group_name] = {'volcano_stats': vstats, 'selected': box_order,
                                 'ttests': tt, 'what': what,
                                 '_box_exp': box_exp, '_ids': sub_ids}

    counts = count_significant_by_condition(
        {g: v['volcano_stats'] for g, v in per_group.items()},
        conditions=conditions,
        effect_size_cutoff=effect_size_cutoff, pval_cutoff=pval_cutoff)

    # ── figure ───────────────────────────────────────────────────────────────
    heights = list(row_heights) + ([step_row_height] if step_groups is not None else [])
    n_rows = len(heights)
    fig = plt.figure(figsize=(col_width * n_groups, sum(heights)))
    gs = fig.add_gridspec(n_rows, n_groups, height_ratios=heights,
                          hspace=0.55, wspace=0.32)
    axes = np.array([[fig.add_subplot(gs[r, c]) for c in range(n_groups)]
                     for r in range(n_rows)])

    # row 1 - volcanoes
    for c, g in enumerate(groups):
        draw_volcano(axes[0, c], per_group[g]['volcano_stats'][volcano_condition]['stats'],
                     effect_size_cutoff=effect_size_cutoff, pval_cutoff=pval_cutoff,
                     title=f'{g}\n{condition_label(volcano_condition)} vs shuffled baseline')
    if share_volcano_axes:
        xs = [abs(s['effect_size']) for g in groups
              for s in per_group[g]['volcano_stats'][volcano_condition]['stats']]
        ys = [s['log10_pvalue'] for g in groups
              for s in per_group[g]['volcano_stats'][volcano_condition]['stats']
              if np.isfinite(s['log10_pvalue'])]
        if xs and ys:
            xm, ym = max(xs) * 1.08, max(max(ys), -np.log10(pval_cutoff)) * 1.08
            for ax in axes[0]:
                ax.set_xlim(-xm, xm)
                ax.set_ylim(-0.02 * ym, ym)

    # row 2 - significance counts
    up_col, dn_col = (('pct_activated', 'pct_repressed') if count_value == 'percent'
                      else ('n_activated', 'n_repressed'))
    xmax = max(1.0, float(np.nanmax(counts[[up_col, dn_col]].values))) if len(counts) else 1.0
    for c, g in enumerate(groups):
        cg = counts[counts['group'] == g]
        n_tested = int(cg['n_tested'].max()) if len(cg) else 0
        draw_significance_counts(axes[1, c], cg, conditions, value=count_value,
                                 style=count_style,
                                 effect_size_cutoff=effect_size_cutoff,
                                 pval_cutoff=pval_cutoff, xmax=xmax,
                                 title=f'Significant elements per condition\n'
                                       f'(n = {n_tested} tested)',
                                 show_ylabel=(c == 0))
    axes[1, 0].legend(fontsize=7, loc='lower right', framealpha=0.9)

    # row 3 - boxplots
    ylabel = ('Normalized expression\n[log2(RNA/DNA) − shuffled mean]'
              if value_source == 'normalized' else 'Expression [log2(RNA/DNA)]')
    ranges = []
    for c, g in enumerate(groups):
        pg = per_group[g]
        rng_ = draw_condition_boxplots(
            axes[2, c], pg['_box_exp'], pg['_ids'], sample_names, pg['selected'],
            pg['ttests'], cond_a=cond_a, cond_b=cond_b, offset_a=offset_a,
            label_style=label_style, annotate=annotate, ylabel=ylabel,
            title=f"{pg['what']} elements\n"
                  f"{condition_label(cond_a)} vs {condition_label(cond_b)}",
            empty_message=f"No {pg['what']} elements")
        if rng_ is not None:
            ranges.append(rng_)
    if share_box_y and ranges:
        lo = min(r[0] for r in ranges)
        hi = max(r[1] for r in ranges)
        for c, g in enumerate(groups):
            if per_group[g]['selected']:
                axes[2, c].set_ylim(lo, hi)

    # row 4 - RFP -> bin1-1 step (rfp_bin_step_analysis A-C, titles off)
    if step_groups is not None:
        if n_groups != 3:
            raise ValueError('the step row needs exactly 3 columns')
        ax_a, ax_b, ax_c = axes[3]
        rfp_step._draw_A(ax_a, step_groups, show_title=False, compact=step_compact)
        rfp_step._draw_B(ax_b, step_groups, show_title=False, legend_fs=7,
                         legend_kw=dict(loc='center right', bbox_to_anchor=(1.0, 0.62)),
                         compact=step_compact)
        rfp_step._draw_C(ax_c, step_groups, label_fs=8, show_title=False,
                         compact=step_compact)
        for ax in axes[3]:
            for lab in ax.get_xticklabels():
                lab.set_fontsize(8)
            ax.yaxis.label.set_size(9)

    if panel_letters:
        for k, ax in enumerate(axes.flat):
            ax.text(-0.14, 1.06, chr(ord('A') + k), transform=ax.transAxes,
                    fontsize=14, fontweight='bold', va='bottom', ha='left')

    fig.subplots_adjust(left=0.06, right=0.985, top=0.95 if n_rows == 3 else 0.965,
                        bottom=0.08 if n_rows == 3 else 0.06)

    # labels last, once the pixel geometry is final (repel solver measures it)
    if label_volcano:
        for c, g in enumerate(groups):
            draw_volcano_labels(axes[0, c],
                                per_group[g]['volcano_stats'][volcano_condition]['stats'],
                                per_group[g]['selected'], label_style=label_style)

    for sp in ([savepath] if isinstance(savepath, str) else (savepath or [])):
        fig.savefig(sp, dpi=300, bbox_inches='tight')   # .pdf/.svg stay vector
        print(f"  saved -> {sp}")
    if show:
        plt.show()

    combined = [v['ttests'].assign(group=g) for g, v in per_group.items()
                if len(v['ttests'])]
    out = {g: {k: v[k] for k in ('volcano_stats', 'selected', 'ttests')}
           for g, v in per_group.items()}
    out['_counts'] = counts
    out['_combined_ttests'] = pd.concat(combined) if combined else pd.DataFrame()
    out['_figure'] = fig
    return out
