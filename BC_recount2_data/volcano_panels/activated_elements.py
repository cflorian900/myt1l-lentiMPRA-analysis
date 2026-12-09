"""
activated_elements.py
=====================

Follow-up analysis for the per-element "expression vs shuffled baseline" volcano
plots produced by volcano.py.

Provides three things the base volcano.py does not:

  1. ID-labelled volcano plots.  Significantly activated elements are annotated
     with their element ID, connected to their data point by a leader line.
     Labels are placed by a lightweight repulsion solver (no adjustText needed).

  2. Side-by-side RFP vs bin1-1 boxplots for those annotated elements, one panel
     per element type, showing every replicate.

  3. Per-element Welch t-tests (RFP vs bin1-1) with Benjamini-Hochberg FDR
     correction, returned as a tidy DataFrame and drawn onto the boxplots.

Why a separate module: volcano.py contains bare top-level usage cells and cannot
be imported.  create_labeled_volcano_plots() below is derived from
create_expression_vs_shuffled_volcano_plots() and keeps the same layout,
colours, split-axis behaviour and keyword names, so it is a drop-in replacement.

IMPORTANT CAVEAT ON THE RFP -> bin1-1 COMPARISON
------------------------------------------------
Under the current shuffled-mean normalization the RFP column carries a known
positive offset of roughly +0.13 normalized log2 units (fam-clustered 95% CI
[0.11, 0.16]); ~45% of the apparent RFP -> bin1-1 drop is a CPM-composition
normalization artifact rather than a genuine expression change.  Part of any
"RFP > bin1-1" difference is therefore expected even for inert elements.
`compare_two_conditions()` and `plot_condition_boxplots()` accept an
`offset_a` argument for this; the returned DataFrame always reports BOTH the
uncorrected statistics and the statistics after subtracting `rfp_offset_ref`
(default 0.13) from the RFP replicates, so the two can be compared without
re-running anything.

Usage
-----
    import sys
    sys.path.insert(0, r"...\\RFP_bin_step\\generalized_analysis")
    from activated_elements import run_activated_element_followup

See the usage cells appended to volcano.py.
"""

import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
from scipy.stats import ttest_ind

# Manuscript display labels (figure text only; IDs/keys stay raw)
import sys; sys.path.insert(0, r"C:\Users\jdlab\Desktop\myt1l\lentiMPRA\sortSeq_all\all_posthoc_and_plotting\update_naming")
from gene_labels import gene_label, condition_label, relabel_conditions


# =============================================================================
# SECTION 1 - small helpers
# =============================================================================

# Default RFP offset (normalized log2 units) used for the *reference* corrected
# statistics that compare_two_conditions() always reports alongside the raw ones.
RFP_OFFSET_REF = 0.13


def _bh_fdr(pvals):
    """Benjamini-Hochberg FDR-adjusted p-values.  NaNs pass through as NaN."""
    p = np.asarray(pvals, dtype=float)
    q = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    n = pv.size
    if n == 0:
        return q
    order = np.argsort(pv)
    ranked = pv[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


def _stars(p):
    """Significance stars for a p-value."""
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return 'n/a'
    if p < 0.001:
        return '***'
    if p < 0.01:
        return '**'
    if p < 0.05:
        return '*'
    return 'ns'


def shorten_element_id(element_id, style='trim_motif', max_len=None):
    """
    Shorten an element ID for plotting.

    style
      'full'       : unchanged
      'trim_motif' : drop the trailing ';(...)' / ';N' motif-position suffix
                     e.g. 'chr2:11777684-11778278;(88)' -> 'chr2:11777684-11778278'
      'locus'      : chromosome + start only, e.g. 'chr2:11777684'
    max_len : optional hard truncation with an ellipsis.
    """
    s = str(element_id)
    if style in ('trim_motif', 'locus') and ';' in s:
        s = s.split(';')[0]
    if style == 'locus' and '-' in s:
        s = s.split('-')[0]
    if max_len is not None and len(s) > max_len:
        s = s[:max_len - 1] + '…'
    return s


def _display_id(eid, style='trim_motif', max_len=None):
    """Manuscript label for an element ID, falling back to the coordinate
    shortening for IDs that have no gene / control label."""
    lab = gene_label(eid, keep_suffix=(style == 'full'))
    return lab if lab != eid else shorten_element_id(eid, style, max_len)


def _get_renderer(fig):
    """Return a usable renderer for text-extent measurement across backends."""
    try:
        return fig.canvas.get_renderer()
    except AttributeError:
        pass
    try:
        return fig._get_renderer()          # matplotlib >= 3.6
    except AttributeError:
        pass
    fig.canvas.draw()
    return fig.canvas.get_renderer()


# =============================================================================
# SECTION 2 - leader-line label placement
# =============================================================================

def repel_labels(ax, xs, ys, labels,
                 all_x=None, all_y=None,
                 avoid_boxes=None,
                 fontsize=7,
                 n_iter=250,
                 pad_px=2.5,
                 initial_offset_pts=16.0,
                 spring=0.010,
                 step_frac=0.45,
                 max_step_px=6.0,
                 text_color='black',
                 arrow_color='0.35',
                 arrow_lw=0.7,
                 box_alpha=0.75,
                 zorder=20):
    """
    Annotate points (xs, ys) with `labels`, each connected to its point by a
    leader line, and iteratively push the labels apart so none overlap.

    A minimal stand-in for adjustText (which is not installed in the TDM env).
    Works entirely in display (pixel) coordinates; label positions are stored as
    'offset points' so they follow their anchor if the axes is redrawn.

    Parameters
    ----------
    ax : matplotlib Axes
    xs, ys : array-like, data coordinates of the anchor points
    labels : list of str
    all_x, all_y : array-like or None
        Every scatter point in the panel.  Labels are also pushed off these so
        text does not land on top of unrelated data.  Pass None to skip.
    avoid_boxes : list of matplotlib.transforms.Bbox (display coords) or None
        Rectangles the labels must stay out of - e.g. the panel legend and the
        up/down count annotation.  See _obstacle_boxes().
    fontsize : float
    n_iter : int
        Repulsion iterations.  250 is ample for <40 labels.
    pad_px : float
        Extra padding added around each label box during overlap tests.
    initial_offset_pts : float
        Radius of the initial offset from the anchor point.
    spring : float
        Strength of the weak pull holding each label near its anchor.
    step_frac, max_step_px : float
        Damping: fraction of the computed force applied per iteration, and the
        per-iteration cap in pixels.
    Returns
    -------
    list of matplotlib.text.Annotation
    """
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    if len(xs) == 0:
        return []

    fig = ax.figure
    fig.canvas.draw()
    renderer = _get_renderer(fig)
    px_per_pt = fig.dpi / 72.0

    # ── Initial offsets: fan the labels radially away from the point cloud's
    #    centroid so the solver starts from a sane configuration.
    anchors = ax.transData.transform(np.column_stack([xs, ys]))
    centroid = anchors.mean(axis=0)
    vec = anchors - centroid
    norm = np.hypot(vec[:, 0], vec[:, 1])
    # Points sitting at the centroid get a deterministic fan direction instead
    # of a zero vector.
    degenerate = norm < 1e-6
    if degenerate.any():
        ang = np.linspace(0, 2 * np.pi, degenerate.sum(), endpoint=False)
        vec[degenerate, 0] = np.cos(ang)
        vec[degenerate, 1] = np.sin(ang)
        norm[degenerate] = 1.0
    unit = vec / norm[:, None]
    # Bias upward: volcano labels read better above their point.
    unit[:, 1] = np.abs(unit[:, 1]) * 0.8 + 0.6
    unit /= np.hypot(unit[:, 0], unit[:, 1])[:, None]

    texts = []
    for i, lab in enumerate(labels):
        ann = ax.annotate(
            str(lab),
            xy=(xs[i], ys[i]),
            xytext=(unit[i, 0] * initial_offset_pts,
                    unit[i, 1] * initial_offset_pts),
            textcoords='offset points',
            fontsize=fontsize, color=text_color,
            ha='center', va='center',
            zorder=zorder, annotation_clip=False,
            bbox=dict(boxstyle='round,pad=0.18', facecolor='white',
                      edgecolor='none', alpha=box_alpha),
            arrowprops=dict(arrowstyle='-', color=arrow_color, lw=arrow_lw,
                            shrinkA=0.0, shrinkB=1.5,
                            connectionstyle='arc3,rad=0.0'),
        )
        texts.append(ann)

    # ── Obstacle points to avoid (all scatter points, if supplied) ───────────
    if all_x is not None and all_y is not None:
        pts = np.column_stack([np.asarray(all_x, float), np.asarray(all_y, float)])
        pts = pts[np.isfinite(pts).all(axis=1)]
        obstacles = ax.transData.transform(pts) if len(pts) else np.empty((0, 2))
    else:
        obstacles = anchors.copy()

    ax_bb = ax.get_window_extent(renderer)

    def _boxes():
        out = []
        for t in texts:
            b = t.get_window_extent(renderer)
            out.append(Bbox.from_extents(b.x0 - pad_px, b.y0 - pad_px,
                                         b.x1 + pad_px, b.y1 + pad_px))
        return out

    n = len(texts)
    for _ in range(n_iter):
        boxes = _boxes()
        centers = np.array([[(b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2] for b in boxes])
        half = np.array([[(b.x1 - b.x0) / 2, (b.y1 - b.y0) / 2] for b in boxes])
        force = np.zeros((n, 2))

        # label <-> label repulsion
        for i in range(n):
            for j in range(i + 1, n):
                d = centers[i] - centers[j]
                overlap = (half[i] + half[j]) - np.abs(d)
                if overlap[0] > 0 and overlap[1] > 0:
                    # push along the axis of least penetration (cheapest escape)
                    if overlap[0] < overlap[1]:
                        s = np.sign(d[0]) or 1.0
                        force[i, 0] += s * overlap[0] * 0.5
                        force[j, 0] -= s * overlap[0] * 0.5
                    else:
                        s = np.sign(d[1]) or 1.0
                        force[i, 1] += s * overlap[1] * 0.5
                        force[j, 1] -= s * overlap[1] * 0.5

        # label <-> data point repulsion
        if len(obstacles):
            for i in range(n):
                d = centers[i] - obstacles
                inside = (np.abs(d[:, 0]) < half[i, 0]) & (np.abs(d[:, 1]) < half[i, 1])
                if inside.any():
                    di = d[inside]
                    ov_y = half[i, 1] - np.abs(di[:, 1])
                    force[i, 1] += np.sign(di[:, 1].sum() or 1.0) * min(ov_y.max(), 8.0)
                    ov_x = half[i, 0] - np.abs(di[:, 0])
                    force[i, 0] += np.sign(di[:, 0].sum() or 1.0) * min(ov_x.max(), 8.0) * 0.4

        # label <-> reserved region (legend, count box) repulsion
        if avoid_boxes:
            for ab in avoid_boxes:
                ac = np.array([(ab.x0 + ab.x1) / 2, (ab.y0 + ab.y1) / 2])
                ah = np.array([(ab.x1 - ab.x0) / 2, (ab.y1 - ab.y0) / 2])
                d = centers - ac
                ov = (half + ah) - np.abs(d)
                hit = (ov[:, 0] > 0) & (ov[:, 1] > 0)
                for i in np.where(hit)[0]:
                    # eject along whichever axis needs the smaller move
                    if ov[i, 0] < ov[i, 1]:
                        force[i, 0] += (np.sign(d[i, 0]) or 1.0) * ov[i, 0]
                    else:
                        force[i, 1] += (np.sign(d[i, 1]) or 1.0) * ov[i, 1]

        # weak spring back toward the anchor so labels do not drift away
        force += (anchors - centers) * spring

        # apply, damped and capped
        step = force * step_frac
        mag = np.hypot(step[:, 0], step[:, 1])
        too_big = mag > max_step_px
        if too_big.any():
            step[too_big] *= (max_step_px / mag[too_big])[:, None]

        moved = False
        for i, t in enumerate(texts):
            if abs(step[i, 0]) < 0.05 and abs(step[i, 1]) < 0.05:
                continue
            moved = True
            new_center = centers[i] + step[i]
            # keep the whole box inside the axes
            new_center[0] = np.clip(new_center[0],
                                    ax_bb.x0 + half[i, 0], ax_bb.x1 - half[i, 0])
            new_center[1] = np.clip(new_center[1],
                                    ax_bb.y0 + half[i, 1], ax_bb.y1 - half[i, 1])
            off_px = new_center - anchors[i]
            t.set_position((off_px[0] / px_per_pt, off_px[1] / px_per_pt))
        if not moved:
            break

    return texts


# =============================================================================
# SECTION 3 - labelled volcano plots
# =============================================================================

def _obstacle_boxes(ax, pad_px=3.0):
    """
    Display-coordinate Bboxes of the panel furniture labels must avoid: the
    legend and any Text already drawn on the axes (the up/down count box).
    Call this BEFORE adding the ID labels, so the labels themselves are not
    treated as obstacles.
    """
    fig = ax.figure
    renderer = _get_renderer(fig)
    boxes = []
    leg = ax.get_legend()
    if leg is not None:
        try:
            boxes.append(leg.get_window_extent(renderer))
        except Exception:
            pass
    for t in ax.texts:
        try:
            boxes.append(t.get_window_extent(renderer))
        except Exception:
            pass
    return [Bbox.from_extents(b.x0 - pad_px, b.y0 - pad_px,
                              b.x1 + pad_px, b.y1 + pad_px) for b in boxes]


def select_activated(stats, effect_size_cutoff=None, pval_cutoff=None,
                     direction='up', use_stored_flags=True):
    """
    Pick the activated (or repressed) elements from one condition's `stats` list.

    use_stored_flags=True uses the 'sig_up'/'sig_down' booleans already stored by
    calculate_expression_vs_shuffled_volcano_statistics(), so the labelled
    elements are exactly the red (or blue) points on the plot.  Set it to False
    to re-threshold with the cutoffs given here.
    """
    key = 'sig_up' if direction == 'up' else 'sig_down'
    out = []
    for s in stats:
        if use_stored_flags:
            hit = bool(s.get(key, False))
        else:
            es, p = s['effect_size'], s['pvalue']
            if np.isnan(p):
                hit = False
            elif direction == 'up':
                hit = (es > effect_size_cutoff) and (p < pval_cutoff)
            else:
                hit = (es < -effect_size_cutoff) and (p < pval_cutoff)
        if hit:
            out.append(s)
    return out


def collect_activated_elements(volcano_results,
                               direction='up',
                               effect_size_cutoff=0.25,
                               pval_cutoff=0.05,
                               use_stored_flags=True,
                               conditions=None,
                               max_elements=None):
    """
    Union of significantly activated elements across conditions.

    Returns
    -------
    pandas.DataFrame indexed by element_id with columns
        n_conditions   : how many conditions the element is significant in
        conditions     : comma-joined list of those conditions
        best_pvalue    : smallest p across those conditions
        best_condition : condition giving best_pvalue
        max_effect     : largest effect size across those conditions
    Sorted by best_pvalue (most significant first).  `max_elements` truncates.
    """
    conds = list(volcano_results.keys()) if conditions is None else list(conditions)
    rec = {}
    for cond in conds:
        if cond not in volcano_results:
            continue
        for s in select_activated(volcano_results[cond]['stats'],
                                  effect_size_cutoff, pval_cutoff,
                                  direction, use_stored_flags):
            eid = str(s['element_id'])
            r = rec.setdefault(eid, {'conditions': [], 'best_pvalue': np.inf,
                                     'best_condition': None, 'max_effect': -np.inf})
            r['conditions'].append(cond)
            if s['pvalue'] < r['best_pvalue']:
                r['best_pvalue'] = s['pvalue']
                r['best_condition'] = cond
            r['max_effect'] = max(r['max_effect'], s['effect_size'])

    if not rec:
        return pd.DataFrame(columns=['n_conditions', 'conditions', 'best_pvalue',
                                     'best_condition', 'max_effect'])

    df = pd.DataFrame([
        {'element_id': eid,
         'n_conditions': len(v['conditions']),
         'conditions': ','.join(v['conditions']),
         'best_pvalue': v['best_pvalue'],
         'best_condition': v['best_condition'],
         'max_effect': v['max_effect']}
        for eid, v in rec.items()
    ]).set_index('element_id').sort_values('best_pvalue')

    if max_elements is not None and len(df) > max_elements:
        print(f"  NOTE: {len(df)} activated elements found; keeping the top "
              f"{max_elements} by p-value (raise max_labels to show more)")
        df = df.iloc[:max_elements]
    return df


def create_labeled_volcano_plots(
    volcano_results,
    effect_size_cutoff=0.25,
    pval_cutoff=0.05,
    point_size=8,
    alpha=0.5,
    plot_title_prefix="Expression vs Shuffled Baseline",
    split_axis=False,
    split_axis_threshold=None,
    dense_ratio=0.7,
    # ── labelling options ────────────────────────────────────────────────────
    label_mode='union',
    label_elements=None,
    max_labels=None,
    label_style='trim_motif',
    label_fontsize=6.5,
    label_max_len=None,
    highlight_labeled=True,
    legend_loc='lower right',
    savepath=None,
    ):
    """
    Volcano plots (one panel per condition) with activated elements ID-labelled,
    each label joined to its point by a leader line.

    Same layout / colours / split-axis behaviour as
    volcano.create_expression_vs_shuffled_volcano_plots(); the arguments above
    the labelling block are identical.

    With split_axis=True the labels live in the short upper (sparse) panel, so
    lower dense_ratio to ~0.55-0.6 to give them room; the legend is moved to the
    dense panel automatically.

    Labelling
    ---------
    label_mode :
      'union'     (default) label the same element set in EVERY panel, so a given
                  element can be tracked across the [MYT1L] series.  The set is
                  the union of elements significant in any condition, ranked by
                  best p-value.
      'per_panel' label only the elements significant in that panel.
      'given'     label exactly the IDs in `label_elements` - the way to thin out
                  a crowded panel down to a few tracked examples.  The IDs need
                  not be significant, and the list is never truncated.
    label_elements : list of IDs, or a path to a FASTA-header-style .txt list.
                  Required for label_mode='given'; in the other modes these IDs
                  are labelled in addition to the significant ones.
    max_labels : cap on the number of labelled elements.  None (default) labels
                  every activated element; set an integer to keep only the top N
                  by p-value.  Ignored when label_mode='given'.
    label_style : passed to shorten_element_id(): 'full' | 'trim_motif' | 'locus'.
    highlight_labeled : ring labelled points in black so they are findable even
                  in panels where they are not significant.
    legend_loc : legend position.  Defaults to 'lower right' rather than the base
                  function's 'upper right', because activated elements sit in the
                  upper-right corner and their labels need that space.  Labels are
                  pushed out of the legend and count boxes either way.
    savepath : optional path; the figure is saved there at 300 dpi.

    Returns
    -------
    dict with
        'labeled_elements' : list of element IDs labelled (union / given mode)
        'per_condition'    : {condition -> list of IDs labelled in that panel}
        'activated'        : DataFrame from collect_activated_elements()
        'figure'           : the matplotlib Figure
    """
    print("=== CREATING LABELLED EXPRESSION VS SHUFFLED VOLCANO PLOTS ===")

    conditions = list(volcano_results.keys())
    n_cond = len(conditions)
    if n_cond == 0:
        print("No conditions to plot")
        return None

    # ── Decide what gets labelled ────────────────────────────────────────────
    activated_df = collect_activated_elements(
        volcano_results, direction='up',
        effect_size_cutoff=effect_size_cutoff, pval_cutoff=pval_cutoff)

    forced = [str(e) for e in (resolve_id_spec(label_elements) or [])]
    if label_mode == 'given':
        if label_elements is None:
            raise ValueError("label_mode='given' needs label_elements: a list of "
                             "element IDs or a path to an ID .txt list")
        # An empty list is legitimate - it means "this element group contains
        # none of the picked IDs", so draw the volcano without labels.
        # Warn about IDs that are not in these volcano results at all, so a typo
        # or a wrong element group does not silently label nothing.
        known = {str(s['element_id'])
                 for cond in conditions for s in volcano_results[cond]['stats']}
        missing = [e for e in forced if e not in known]
        if missing:
            print(f"  WARNING: {len(missing)} of {len(forced)} requested ID(s) "
                  f"are not in these volcano results, e.g. {missing[:3]}")
        union_labels = forced
    elif label_mode == 'union':
        ranked = list(activated_df.index)
        if max_labels is not None and len(ranked) > max_labels:
            print(f"  {len(ranked)} activated elements across all conditions; "
                  f"labelling the top {max_labels} by p-value")
            ranked = ranked[:max_labels]
        union_labels = list(dict.fromkeys(forced + ranked))
    else:  # per_panel
        union_labels = forced

    print(f"  label_mode={label_mode}; {len(union_labels)} element(s) in the "
          f"tracked set")

    log10_thresh = -np.log10(pval_cutoff)
    cols = min(n_cond, 4)
    cond_rows = int(np.ceil(n_cond / cols))

    xlabel = 'Mean Normalized Expression\n[log2(RNA/DNA) − shuffled mean]'
    ylabel = '−log10(p-value)'
    leg_labels = {
        'gray': 'Not significant',
        'red':  f'Up (FC>{effect_size_cutoff}, p<{pval_cutoff})',
        'blue': f'Down (FC<-{effect_size_cutoff}, p<{pval_cutoff})'
    }

    def _y_break_marks(ax_bot, ax_top):
        d = 0.012
        kw = dict(color='k', clip_on=False, lw=1.2)
        for ax_, y0 in [(ax_bot, 1.0), (ax_top, 0.0)]:
            kw['transform'] = ax_.transAxes
            ax_.plot((-d, +d), (y0 - d, y0 + d), **kw)
            ax_.plot((1.0 - d, 1.0 + d), (y0 - d, y0 + d), **kw)

    def _scatter_on(ax_, es, lp, su, sd):
        ns_mask = ~su & ~sd
        for mask, c in [(ns_mask, 'gray'), (sd, 'blue'), (su, 'red')]:
            if mask.any():
                ax_.scatter(es[mask], lp[mask], c=c, s=point_size, alpha=alpha,
                            linewidths=0, label=leg_labels[c])

    per_condition = {}

    def _panel_label_set(condition, stats):
        """Element IDs to label in this panel, ordered by significance."""
        if label_mode == 'per_panel':
            sig = select_activated(stats, effect_size_cutoff, pval_cutoff, 'up')
            sig = sorted(sig, key=lambda s: s['pvalue'])
            ids = [str(s['element_id']) for s in sig]
            if max_labels is not None:
                ids = ids[:max_labels]
            return list(dict.fromkeys(forced + ids))
        return union_labels

    def _annotate_panel(ax_, stats, want_ids, es, lp, ylo, yhi):
        """Draw ring + labels for the wanted IDs whose point lies in [ylo, yhi]."""
        by_id = {str(s['element_id']): k for k, s in enumerate(stats)}
        idx = [by_id[i] for i in want_ids if i in by_id]
        idx = [k for k in idx
               if np.isfinite(lp[k]) and (ylo <= lp[k] <= yhi)]
        if not idx:
            return []
        lx = es[idx]
        ly = lp[idx]
        names = [_display_id(stats[k]['element_id'], label_style,
                             label_max_len) for k in idx]
        # harvest legend / count-box rectangles before any label is drawn
        avoid = _obstacle_boxes(ax_)
        if highlight_labeled:
            ax_.scatter(lx, ly, s=point_size * 3.2, facecolors='none',
                        edgecolors='black', linewidths=0.7, zorder=15)
        repel_labels(ax_, lx, ly, names, all_x=es, all_y=lp,
                     avoid_boxes=avoid, fontsize=label_fontsize)
        return [str(stats[k]['element_id']) for k in idx]

    # ══════════════════════════════════════════════════════════════════════
    # PATH A - split axis
    # ══════════════════════════════════════════════════════════════════════
    if split_axis:
        thr = split_axis_threshold if split_axis_threshold is not None else log10_thresh
        sparse_ratio = 1.0 - dense_ratio
        pad = max(thr * 0.04, 0.05)

        all_log10p = []
        for cond in conditions:
            st = volcano_results[cond]['stats']
            all_log10p.extend(s['log10_pvalue'] for s in st
                              if s['log10_pvalue'] is not None
                              and not np.isnan(s['log10_pvalue']))
        y_min_data = 0.0
        y_max_data = (max(all_log10p) * 1.05) if all_log10p else (thr * 3)

        all_es = []
        for cond in conditions:
            all_es.extend(s['effect_size'] for s in volcano_results[cond]['stats'])
        x_abs_max = max(abs(v) for v in all_es) * 1.08 if all_es else 1.0
        x_lim = (-x_abs_max, x_abs_max)

        spacer = 0.25
        hr = []
        for r in range(cond_rows):
            hr.extend([sparse_ratio, dense_ratio])
            if r < cond_rows - 1:
                hr.append(spacer)

        fig = plt.figure(figsize=(5.5 * cols,
                                  (dense_ratio + sparse_ratio) * 5.5 * cond_rows))
        gs = fig.add_gridspec(len(hr), cols, height_ratios=hr,
                              hspace=0.0, wspace=0.25)

        def _grid_rows_for_cond(ci):
            r, c = ci // cols, ci % cols
            return r * 3, r * 3 + 1, c

        axes_to_label = []
        for cond_idx, condition in enumerate(conditions):
            sparse_row, dense_row, col = _grid_rows_for_cond(cond_idx)
            ax_dense = fig.add_subplot(gs[dense_row, col])
            ax_sparse = fig.add_subplot(gs[sparse_row, col], sharex=ax_dense)
            stats = volcano_results[condition]['stats']

            if not stats:
                ax_sparse.set_visible(False)
                ax_dense.text(0.5, 0.5, f'No data\n{condition_label(condition)}',
                              transform=ax_dense.transAxes, ha='center', va='center')
                ax_dense.set_title(condition_label(condition), fontsize=10)
                per_condition[condition] = []
                continue

            es = np.array([s['effect_size'] for s in stats])
            lp = np.array([s['log10_pvalue'] for s in stats], dtype=float)
            su = np.array([s['sig_up'] for s in stats])
            sd = np.array([s['sig_down'] for s in stats])

            _scatter_on(ax_dense, es, lp, su, sd)
            _scatter_on(ax_sparse, es, lp, su, sd)

            ax_dense.set_xlim(x_lim)
            ax_sparse.set_xlim(x_lim)
            ax_dense.set_ylim(y_min_data - pad * 0.5, thr + pad)
            ax_sparse.set_ylim(thr - pad, y_max_data)

            ax_dense.axhline(y=log10_thresh, color='black', linestyle=':',
                             linewidth=1.2, alpha=0.8)
            for ax_ in (ax_dense, ax_sparse):
                ax_.axvline(x=effect_size_cutoff, color='black', linestyle=':',
                            linewidth=1.2, alpha=0.8)
                ax_.axvline(x=-effect_size_cutoff, color='black', linestyle=':',
                            linewidth=1.2, alpha=0.8)
                ax_.grid(True, alpha=0.2)

            ax_dense.spines['top'].set_visible(False)
            ax_sparse.spines['bottom'].set_visible(False)
            ax_sparse.xaxis.set_tick_params(labelbottom=False)
            ax_sparse.tick_params(axis='x', which='both', bottom=False)
            _y_break_marks(ax_dense, ax_sparse)

            ax_dense.set_xlabel(xlabel, fontsize=9)
            ax_dense.set_ylabel(ylabel, fontsize=9)
            ax_sparse.set_title(f'{plot_title_prefix}\n{condition_label(condition)}',
                                fontsize=10)

            n_up, n_down = int(su.sum()), int(sd.sum())
            ax_dense.text(0.02, 0.98,
                          f'↑ {n_up}   ↓ {n_down}   '
                          f'ns {len(stats) - n_up - n_down}\nn = {len(stats)}',
                          transform=ax_dense.transAxes, verticalalignment='top',
                          fontsize=8,
                          bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            # In split mode the sparse panel is short and is where the
            # activated points (and therefore the labels) live, so the
            # legend goes on the roomy dense panel instead.
            handles, hlabels = ax_sparse.get_legend_handles_labels()
            if not handles:
                handles, hlabels = ax_dense.get_legend_handles_labels()
            ax_dense.legend(handles, hlabels, fontsize=7, loc=legend_loc,
                            framealpha=0.8)

            axes_to_label.append((condition, stats, es, lp,
                                  ax_dense, ax_sparse, thr, pad,
                                  y_min_data, y_max_data))

        for cond_idx in range(n_cond, cond_rows * cols):
            sparse_row, dense_row, col = _grid_rows_for_cond(cond_idx)
            for gr in (sparse_row, dense_row):
                try:
                    fig.add_subplot(gs[gr, col]).set_visible(False)
                except Exception:
                    pass
        for r in range(cond_rows - 1):
            for c in range(cols):
                try:
                    fig.add_subplot(gs[r * 3 + 2, c]).set_visible(False)
                except Exception:
                    pass

        plt.subplots_adjust(left=0.1, right=0.97, top=0.95, bottom=0.08)

        # Labels are added last, once the layout (and therefore the pixel
        # geometry the repulsion solver measures) is final.
        for (condition, stats, es, lp, ax_dense, ax_sparse,
             thr_, pad_, ymin_, ymax_) in axes_to_label:
            want = _panel_label_set(condition, stats)
            done = _annotate_panel(ax_sparse, stats, want, es, lp,
                                   thr_ - pad_, ymax_)
            done += _annotate_panel(ax_dense, stats, want, es, lp,
                                    ymin_ - pad_ * 0.5, thr_ - pad_ - 1e-9)
            per_condition[condition] = done

    # ══════════════════════════════════════════════════════════════════════
    # PATH B - standard single axis
    # ══════════════════════════════════════════════════════════════════════
    else:
        fig, axes = plt.subplots(cond_rows, cols,
                                 figsize=(5.5 * cols, 5 * cond_rows))
        axes_flat = np.array(axes).flatten() if n_cond > 1 else [axes]
        axes_to_label = []

        for ax_idx, condition in enumerate(conditions):
            ax = axes_flat[ax_idx]
            stats = volcano_results[condition]['stats']
            if not stats:
                ax.text(0.5, 0.5, f'No data\n{condition_label(condition)}',
                        transform=ax.transAxes,
                        ha='center', va='center')
                ax.set_title(condition_label(condition))
                per_condition[condition] = []
                continue

            es = np.array([s['effect_size'] for s in stats])
            lp = np.array([s['log10_pvalue'] for s in stats], dtype=float)
            su = np.array([s['sig_up'] for s in stats])
            sd = np.array([s['sig_down'] for s in stats])

            _scatter_on(ax, es, lp, su, sd)
            ax.axhline(y=log10_thresh, color='black', linestyle=':',
                       linewidth=1.2, alpha=0.8)
            ax.axvline(x=effect_size_cutoff, color='black', linestyle=':',
                       linewidth=1.2, alpha=0.8)
            ax.axvline(x=-effect_size_cutoff, color='black', linestyle=':',
                       linewidth=1.2, alpha=0.8)

            n_up, n_down = int(su.sum()), int(sd.sum())
            ax.text(0.02, 0.98,
                    f'↑ {n_up}   ↓ {n_down}   '
                    f'ns {len(stats) - n_up - n_down}\nn = {len(stats)} elements',
                    transform=ax.transAxes, verticalalignment='top', fontsize=8,
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            ax.set_xlabel(xlabel, fontsize=9)
            ax.set_ylabel(ylabel, fontsize=9)
            ax.set_title(f'{plot_title_prefix}\n{condition_label(condition)}',
                         fontsize=10)
            ax.legend(fontsize=7, loc=legend_loc, framealpha=0.8)
            ax.grid(True, alpha=0.2)

            axes_to_label.append((condition, stats, es, lp, ax))

        for ax_idx in range(n_cond, len(axes_flat)):
            axes_flat[ax_idx].set_visible(False)

        plt.tight_layout()

        for condition, stats, es, lp, ax in axes_to_label:
            want = _panel_label_set(condition, stats)
            per_condition[condition] = _annotate_panel(
                ax, stats, want, es, lp, -np.inf, np.inf)

    if savepath:
        fig.savefig(savepath, dpi=300, bbox_inches='tight')
        print(f"  saved -> {savepath}")
    plt.show()

    return {'labeled_elements': union_labels,
            'per_condition': per_condition,
            'activated': activated_df,
            'figure': fig}


# =============================================================================
# SECTION 4 - RFP vs bin1-1 comparison
# =============================================================================

def _condition_columns(sample_names, condition):
    """Column indices whose sample name has `condition` as its prefix."""
    return np.array([i for i, s in enumerate(sample_names)
                     if str(s).split('_')[0] == condition], dtype=int)


def compare_two_conditions(expression, element_ids, sample_names, elements,
                           cond_a='RFP', cond_b='bin1-1',
                           offset_a=0.0,
                           rfp_offset_ref=RFP_OFFSET_REF,
                           group_label=None):
    """
    Per-element Welch t-test of `cond_a` replicates vs `cond_b` replicates.

    Parameters
    ----------
    expression : ndarray (n_elements x n_samples)
        Usually `normalized_motif_exp` (shuffled-normalized log2 RNA/DNA).
        Pass `normalization_results['test_expression']` for un-normalized values.
    element_ids : list of str, matching rows of `expression`.
    sample_names : list of str, matching columns (e.g. tmp.dataList).
    elements : list of element IDs to test.
    cond_a, cond_b : condition prefixes to compare.
    offset_a : float
        Subtracted from every `cond_a` replicate before testing.  Use 0.13 to
        remove the known RFP normalization offset (see module docstring).
    rfp_offset_ref : float
        The comparison offset used for the always-reported `*_corr` columns.

    Returns
    -------
    DataFrame, one row per element, sorted by p-value:
        n_A, n_B, mean_A, mean_B, sd_A, sd_B, delta (= mean_B - mean_A),
        t_stat, pvalue, pvalue_BH, stars,
        delta_corr, pvalue_corr, pvalue_corr_BH, stars_corr
        (the *_corr columns subtract `rfp_offset_ref` from cond_a)
    """
    id_index = {str(e): i for i, e in enumerate(element_ids)}
    cols_a = _condition_columns(sample_names, cond_a)
    cols_b = _condition_columns(sample_names, cond_b)
    if len(cols_a) == 0 or len(cols_b) == 0:
        raise ValueError(f"No samples matched '{cond_a}' ({len(cols_a)}) or "
                         f"'{cond_b}' ({len(cols_b)}) in sample_names")

    rows = []
    missing = []
    for eid in elements:
        key = str(eid)
        if key not in id_index:
            missing.append(key)
            continue
        r = id_index[key]
        a_raw = expression[r, cols_a].astype(float)
        b = expression[r, cols_b].astype(float)
        a_raw = a_raw[~np.isnan(a_raw)]
        b = b[~np.isnan(b)]

        def _test(a_vals):
            if len(a_vals) < 2 or len(b) < 2:
                return np.nan, np.nan
            t, p = ttest_ind(a_vals, b, equal_var=False)
            return float(t), float(p)

        a = a_raw - offset_a
        t_stat, p = _test(a)
        a_c = a_raw - rfp_offset_ref
        _, p_c = _test(a_c)

        rows.append({
            'element_id': key,
            'group': group_label,
            f'n_{cond_a}': len(a), f'n_{cond_b}': len(b),
            f'mean_{cond_a}': float(np.mean(a)) if len(a) else np.nan,
            f'mean_{cond_b}': float(np.mean(b)) if len(b) else np.nan,
            f'sd_{cond_a}': float(np.std(a, ddof=1)) if len(a) > 1 else np.nan,
            f'sd_{cond_b}': float(np.std(b, ddof=1)) if len(b) > 1 else np.nan,
            'delta': (float(np.mean(b) - np.mean(a))
                      if len(a) and len(b) else np.nan),
            't_stat': t_stat,
            'pvalue': p,
            'delta_corr': (float(np.mean(b) - np.mean(a_c))
                           if len(a_c) and len(b) else np.nan),
            'pvalue_corr': p_c,
        })

    if missing:
        print(f"  WARNING: {len(missing)} requested element(s) not found in "
              f"element_ids, e.g. {missing[:3]}")
    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows).set_index('element_id')
    df['pvalue_BH'] = _bh_fdr(df['pvalue'].values)
    df['pvalue_corr_BH'] = _bh_fdr(df['pvalue_corr'].values)
    df['stars'] = [_stars(p) for p in df['pvalue']]
    df['stars_corr'] = [_stars(p) for p in df['pvalue_corr']]
    return df.sort_values('pvalue')


def plot_condition_boxplots(expression, element_ids, sample_names, elements,
                            stats_df=None,
                            cond_a='RFP', cond_b='bin1-1',
                            offset_a=0.0,
                            title=None,
                            elements_per_row=8,
                            label_style='trim_motif',
                            color_a='0.78', color_b='#4C72B0',
                            annotate='p',
                            show_points=True,
                            ylabel=None,
                            savepath=None):
    """
    Side-by-side boxplots of `cond_a` vs `cond_b` replicates for each element.

    Every replicate is overlaid as a jittered point (n=7 per condition here, so
    the box alone would be misleading).  A bracket above each pair carries the
    Welch t-test result.

    annotate : 'p'  -> "p = 0.0031 **"
               'bh' -> BH-adjusted q-value and its stars
               'stars' -> stars only
               None -> no annotation
    stats_df : output of compare_two_conditions(); recomputed if not supplied.
    """
    elements = [str(e) for e in elements]
    if len(elements) == 0:
        print("  no elements to plot")
        return None

    if stats_df is None:
        stats_df = compare_two_conditions(expression, element_ids, sample_names,
                                          elements, cond_a, cond_b, offset_a)
    # keep the caller's element order, restricted to what we could test
    elements = [e for e in elements if e in stats_df.index]
    if not elements:
        print("  no testable elements to plot")
        return None

    id_index = {str(e): i for i, e in enumerate(element_ids)}
    cols_a = _condition_columns(sample_names, cond_a)
    cols_b = _condition_columns(sample_names, cond_b)

    n = len(elements)
    n_rows = int(np.ceil(n / elements_per_row))
    per_row = int(np.ceil(n / n_rows))
    fig_w = max(6.0, 1.15 * per_row + 1.5)
    fig, axes = plt.subplots(n_rows, 1, figsize=(fig_w, 4.4 * n_rows),
                             squeeze=False)
    axes = axes[:, 0]

    rng = np.random.default_rng(0)   # deterministic jitter

    for row_i, ax in enumerate(axes):
        chunk = elements[row_i * per_row:(row_i + 1) * per_row]
        if not chunk:
            ax.set_visible(False)
            continue

        pos_a, pos_b, data_a, data_b = [], [], [], []
        for k, eid in enumerate(chunk):
            r = id_index[eid]
            a = expression[r, cols_a].astype(float)
            a = a[~np.isnan(a)] - offset_a
            b = expression[r, cols_b].astype(float)
            b = b[~np.isnan(b)]
            data_a.append(a)
            data_b.append(b)
            pos_a.append(k - 0.19)
            pos_b.append(k + 0.19)

        bp_a = ax.boxplot(data_a, positions=pos_a, widths=0.32,
                          patch_artist=True, showfliers=False,
                          medianprops=dict(color='black', lw=1.2))
        bp_b = ax.boxplot(data_b, positions=pos_b, widths=0.32,
                          patch_artist=True, showfliers=False,
                          medianprops=dict(color='black', lw=1.2))
        for patch in bp_a['boxes']:
            patch.set_facecolor(color_a)
            patch.set_alpha(0.85)
            patch.set_edgecolor('black')
            patch.set_linewidth(0.8)
        for patch in bp_b['boxes']:
            patch.set_facecolor(color_b)
            patch.set_alpha(0.85)
            patch.set_edgecolor('black')
            patch.set_linewidth(0.8)

        if show_points:
            for k in range(len(chunk)):
                for vals, x0, col in ((data_a[k], pos_a[k], color_a),
                                      (data_b[k], pos_b[k], color_b)):
                    if len(vals) == 0:
                        continue
                    jit = rng.uniform(-0.075, 0.075, size=len(vals))
                    ax.scatter(x0 + jit, vals, s=13, color='black', alpha=0.6,
                               zorder=4, linewidths=0)

        # ── significance brackets ────────────────────────────────────────────
        if annotate:
            all_vals = np.concatenate([v for v in data_a + data_b if len(v)])
            span = (np.nanmax(all_vals) - np.nanmin(all_vals)) or 1.0
            gap = span * 0.06
            top_used = -np.inf
            for k, eid in enumerate(chunk):
                vmax = max(np.nanmax(data_a[k]) if len(data_a[k]) else -np.inf,
                           np.nanmax(data_b[k]) if len(data_b[k]) else -np.inf)
                y = vmax + gap
                row = stats_df.loc[eid]
                if annotate == 'stars':
                    txt = row['stars']
                elif annotate == 'bh':
                    q = row['pvalue_BH']
                    txt = f"q={q:.3g} {_stars(q)}"
                else:
                    p = row['pvalue']
                    txt = f"p={p:.3g} {row['stars']}"
                ax.plot([pos_a[k], pos_a[k], pos_b[k], pos_b[k]],
                        [y, y + gap * 0.35, y + gap * 0.35, y],
                        lw=0.9, color='black')
                ax.text(k, y + gap * 0.45, txt, ha='center', va='bottom',
                        fontsize=7)
                top_used = max(top_used, y + gap * 1.6)
            if np.isfinite(top_used):
                lo = ax.get_ylim()[0]
                ax.set_ylim(lo, max(ax.get_ylim()[1], top_used))

        ax.axhline(0.0, color='0.5', lw=0.8, ls=':')
        ax.set_xticks(range(len(chunk)))
        ax.set_xticklabels([_display_id(e, label_style) for e in chunk],
                           rotation=40, ha='right', fontsize=7)
        ax.set_xlim(-0.6, len(chunk) - 0.4)
        ax.set_ylabel(ylabel or
                      'Normalized expression\n[log2(RNA/DNA) − shuffled mean]',
                      fontsize=9)
        ax.grid(True, axis='y', alpha=0.2)
        if row_i == 0:
            handles = [plt.Rectangle((0, 0), 1, 1, facecolor=color_a,
                                     edgecolor='black', lw=0.8,
                                     label=condition_label(cond_a)),
                                                    # + (f' − {offset_a:g}'
                                                    # if offset_a else '')),
                       plt.Rectangle((0, 0), 1, 1, facecolor=color_b,
                                     edgecolor='black', lw=0.8,
                                     label=condition_label(cond_b))]
            ax.legend(handles=handles, fontsize=8, loc='upper right',
                      framealpha=0.9, ncol=2)
            if title:
                ax.set_title(title, fontsize=11)

    plt.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=300, bbox_inches='tight')
        print(f"  saved -> {savepath}")
    plt.show()
    return fig


# =============================================================================
# SECTION 5 - element-type subsetting and the end-to-end driver
# =============================================================================

def load_element_id_list(id_file):
    """Read a FASTA-header-style ID list ('>chr1:...') into a list of IDs."""
    ids = []
    with open(id_file) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            ids.append(line[1:] if line.startswith('>') else line)
    return ids


def resolve_id_spec(spec):
    """
    Normalize an element-ID specification into a list of ID strings.

    Accepts a path to a FASTA-header-style .txt list, an iterable of IDs, or
    None (returns None).
    """
    if spec is None:
        return None
    if isinstance(spec, str):
        return load_element_id_list(spec)
    if isinstance(spec, pd.DataFrame):      # e.g. the 'activated' table
        return [str(x) for x in spec.index]
    if isinstance(spec, pd.Index):
        return [str(x) for x in spec]
    return [str(x) for x in spec]


def subset_by_element_ids(wanted_ids, normalized_motif_exp,
                          normalized_element_ids, normalization_results):
    """
    Restrict the normalized expression matrix to `wanted_ids`.

    Returns (sub_exp, sub_ids, sub_normalization_results).  The returned
    normalization_results keeps 'shuffled_expression', 'shuffled_means' and
    'sample_names' intact (the shuffled reference must not be subset) and
    replaces only the test-element entries.

    Note: this fixes a bug in the inline cell at the bottom of volcano.py, which
    set 'test_element_ids' to the full requested-name list rather than to the
    subset that actually matched the expression matrix.
    """
    wanted = set(str(x) for x in wanted_ids)
    idx, ids = [], []
    for i, eid in enumerate(normalized_element_ids):
        if str(eid) in wanted:
            idx.append(i)
            ids.append(str(eid))
    if not idx:
        raise ValueError("None of the requested element IDs were found in "
                         "normalized_element_ids")
    print(f"  matched {len(idx)} / {len(wanted)} requested element IDs")

    sub_exp = np.take(normalized_motif_exp, idx, axis=0)
    sub = {}
    for key, val in normalization_results.items():
        if key == 'normalized_expression':
            sub[key] = sub_exp
        elif key == 'test_element_ids':
            sub[key] = ids
        elif key == 'test_expression':
            sub[key] = np.take(val, idx, axis=0)
        else:
            sub[key] = val
    return sub_exp, ids, sub


def run_activated_element_followup(
    element_groups,
    normalized_motif_exp, normalized_element_ids, normalization_results,
    sample_names, conditions,
    volcano_stat_fn,
    effect_size_cutoff=0.25,
    pval_cutoff=0.05,
    cond_a='RFP', cond_b='bin1-1',
    offset_a=0.0,
    label_mode='union',
    select_condition=None,
    label_elements=None,
    max_labels=None,
    label_style='trim_motif',
    split_axis=False,
    split_axis_threshold=None,
    dense_ratio=0.7,
    value_source='normalized',
    annotate='p',
    savedir=None,
    ):
    """
    End-to-end: for each element type, build the volcano statistics, draw the
    ID-labelled volcanoes, then draw RFP vs bin1-1 boxplots with t-tests for the
    annotated elements.

    Parameters
    ----------
    element_groups : dict {group_name -> id list OR path to an ID .txt file}
        e.g. {'MYT1L-bound, with motif' : 'unperturbed_with_motif.txt',
              'MYT1L-bound, no motif'   : 'unperturbed_noMotif.txt',
              'Open chromatin'          : 'openChrom_v2.txt'}
    volcano_stat_fn : callable
        Pass volcano.calculate_expression_vs_shuffled_volcano_statistics.
        (volcano.py cannot be imported, so hand the function in explicitly.)
    label_elements : None (default) | list of IDs | path to an ID .txt |
                     dict {group_name -> list of IDs or path}
        None keeps the default behaviour: every significantly activated element
        is labelled, and boxplots are drawn for all of them.

        Supplying anything else switches to a hand-picked set: exactly those IDs
        are labelled on every volcano panel of the group they belong to, and
        exactly those get boxplots and t-tests.  IDs need not be significant -
        pass any element you want to track.  A flat list is fine even with
        several groups: each ID is routed to whichever group contains it, and
        IDs matching no group are reported at the end.  Use the dict form to
        give different groups different hand-picked sets; a group left out of
        the dict falls back to the default (all activated).

        The full activated table is still computed and returned under
        ['<group>']['activated'] regardless, so the usual route is: run once
        with the default, read that table, then re-run with the IDs you want.
    select_condition : None (default) | condition name | 'union'
        Which panel decides the tracked set when `label_elements` is not
        given.  None means `cond_a`: only elements significantly UP vs the
        shuffled baseline in `cond_a` itself (the red points of that panel)
        are labelled and boxplotted.  'union' restores the old behaviour,
        the union of every condition's activated set - which lets in
        elements activated only in a MYT1L bin, whose `cond_a` expression
        can be at or below zero.  The full union table is returned under
        ['<group>']['activated'] either way.
    max_labels : None (default) = label every activated element.  Set an integer
        to keep only the top N by p-value when a panel is too crowded.  Ignored
        when `label_elements` is given (a hand-picked list is never truncated).
    value_source : 'normalized' uses the shuffled-normalized matrix for the
        boxplots (same scale as the volcano x-axis); 'raw' uses
        normalization_results['test_expression'] instead, which sidesteps the
        shuffled-mean composition artifact but changes the y-axis meaning.
    savedir : optional directory for 300-dpi PNGs.

    Returns
    -------
    dict {group_name -> {'volcano_stats', 'labels', 'activated', 'ttests'}}
    plus key '_combined_ttests' : all groups' t-tests in one DataFrame.
    """
    import os

    out = {}
    combined = []

    # ── Resolve the optional hand-picked label set ───────────────────────────
    # Either one flat list shared by every group (each ID routed to the group
    # that contains it) or a per-group dict.
    if isinstance(label_elements, dict):
        picked_by_group = {g: resolve_id_spec(v) for g, v in label_elements.items()}
        picked_flat = None
    else:
        picked_by_group = None
        picked_flat = resolve_id_spec(label_elements)
    unrouted = set(picked_flat) if picked_flat else set()

    for group_name, spec in element_groups.items():
        print("\n" + "=" * 78)
        print(f"GROUP: {group_name}")
        print("=" * 78)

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
        if not vstats:
            print(f"  no volcano statistics for '{group_name}' - skipping")
            continue

        safe = ''.join(c if c.isalnum() else '_' for c in group_name)
        vpath = os.path.join(savedir, f'volcano_labeled_{safe}.png') if savedir else None
        bpath = os.path.join(savedir, f'boxplots_{cond_a}_vs_{cond_b}_{safe}.png') if savedir else None

        # ── Which elements does this group annotate? ─────────────────────────
        # A hand-picked set overrides label_mode for this group; anything the
        # group does not contain is left for another group (or reported later).
        auto_sel_cond = None
        if picked_by_group is not None:
            picked = picked_by_group.get(group_name)
        elif picked_flat is not None:
            picked = picked_flat
        else:
            picked = None

        if picked is not None:
            present = set(sub_ids)
            picked_here = [e for e in dict.fromkeys(picked) if str(e) in present]
            unrouted -= set(picked_here)
            if picked_by_group is not None:
                miss = [e for e in picked if str(e) not in present]
                if miss:
                    print(f"  WARNING: {len(miss)} hand-picked ID(s) are not in "
                          f"'{group_name}', e.g. {miss[:3]}")
            print(f"  hand-picked label set: {len(picked_here)} element(s) in "
                  f"'{group_name}'")
            group_label_mode, group_max_labels = 'given', None
        else:
            sel_cond = cond_a if select_condition is None else select_condition
            if sel_cond == 'union':
                picked_here = None
                group_label_mode, group_max_labels = label_mode, max_labels
            elif sel_cond not in vstats:
                raise ValueError(
                    f"select_condition='{sel_cond}' is not among the volcano "
                    f"conditions for '{group_name}': {list(vstats)}")
            else:
                # Only the elements significantly UP vs shuffled in this one
                # panel; a union over conditions would also pull in elements
                # activated solely in a MYT1L bin.
                sel = select_activated(vstats[sel_cond]['stats'],
                                       effect_size_cutoff, pval_cutoff,
                                       direction='up')
                sel.sort(key=lambda s: (np.isnan(s['pvalue']), s['pvalue']))
                auto_ids = list(dict.fromkeys(str(s['element_id']) for s in sel))
                print(f"  {len(auto_ids)} element(s) significantly up vs "
                      f"shuffled in {sel_cond} "
                      f"(effect > {effect_size_cutoff}, p < {pval_cutoff})")
                if max_labels is not None and len(auto_ids) > max_labels:
                    print(f"  keeping the top {max_labels} by p-value")
                    auto_ids = auto_ids[:max_labels]
                picked_here = auto_ids
                auto_sel_cond = sel_cond
                group_label_mode, group_max_labels = 'given', None

        lab = create_labeled_volcano_plots(
            vstats,
            effect_size_cutoff=effect_size_cutoff,
            pval_cutoff=pval_cutoff,
            plot_title_prefix=f'{group_name}\nvs shuffled baseline',
            split_axis=split_axis,
            split_axis_threshold=split_axis_threshold,
            dense_ratio=dense_ratio,
            label_mode=group_label_mode,
            label_elements=picked_here,
            max_labels=group_max_labels,
            label_style=label_style,
            savepath=vpath)

        if group_label_mode == 'per_panel':
            tracked = list(dict.fromkeys(
                [e for v in lab['per_condition'].values() for e in v]))
        else:
            tracked = lab['labeled_elements']

        if not tracked:
            msg = (f"no elements significantly up vs shuffled in "
                   f"{auto_sel_cond}" if auto_sel_cond is not None else
                   "none of the hand-picked elements are in this group"
                   if picked_here is not None else
                   "no significantly activated elements")
            print(f"  {msg} in '{group_name}' - no boxplots drawn")
            out[group_name] = {'volcano_stats': vstats, 'labels': lab,
                               'activated': lab['activated'],
                               'ttests': pd.DataFrame()}
            continue

        box_exp = sub_exp if value_source == 'normalized' else sub_norm['test_expression']
        ylabel = ('Normalized expression\n[log2(RNA/DNA) − shuffled mean]'
                  if value_source == 'normalized'
                  else 'Expression [log2(RNA/DNA)]')

        tt = compare_two_conditions(box_exp, sub_ids, sample_names, tracked,
                                    cond_a=cond_a, cond_b=cond_b,
                                    offset_a=offset_a, group_label=group_name)
        print(f"\n  {cond_a} vs {cond_b} Welch t-tests ({len(tt)} elements):")
        if len(tt):
            show = [c for c in [f'mean_{cond_a}', f'mean_{cond_b}', 'delta',
                                'pvalue', 'pvalue_BH', 'stars',
                                'delta_corr', 'pvalue_corr', 'stars_corr']
                    if c in tt.columns]
            print(tt[show].to_string(float_format=lambda v: f'{v:.4g}'))

        # Hand-picked sets keep the caller's order; the default set is ordered
        # by p-value (most significant first).
        box_order = (tracked if picked_here is not None and auto_sel_cond is None
                     else list(tt.index))
        what = (f'{condition_label(auto_sel_cond)}-activated' if auto_sel_cond is not None
                else 'selected' if picked_here is not None else 'activated')

        plot_condition_boxplots(
            box_exp, sub_ids, sample_names,
            elements=box_order,
            stats_df=tt, cond_a=cond_a, cond_b=cond_b, offset_a=offset_a,
            title=(f'{group_name}: {what} elements, '
                   f'{condition_label(cond_a)} vs {condition_label(cond_b)}'),
            label_style=label_style, annotate=annotate, ylabel=ylabel,
            savepath=bpath)

        out[group_name] = {'volcano_stats': vstats, 'labels': lab,
                           'activated': lab['activated'], 'ttests': tt}
        if len(tt):
            combined.append(tt.assign(group=group_name))

    out['_combined_ttests'] = (pd.concat(combined) if combined
                               else pd.DataFrame())

    if unrouted:
        print(f"\nWARNING: {len(unrouted)} hand-picked ID(s) matched no element "
              f"group and were skipped:")
        for e in sorted(unrouted)[:10]:
            print(f"    {e}")
        if len(unrouted) > 10:
            print(f"    ... and {len(unrouted) - 10} more")

    print("\n" + "=" * 78)
    print("REMINDER: under the current shuffled-mean normalization the RFP")
    print("column carries a ~+0.13 log2-unit offset and ~45% of the")
    print(f"{cond_a} -> {cond_b} step is a CPM-composition artifact.  The")
    print("*_corr columns above repeat the test with +0.13 removed from RFP.")
    print("=" * 78)
    return out


# =============================================================================
# SECTION 6 - significant-element counts per condition
# =============================================================================

def _as_volcano_results_map(results):
    """
    Accept either the run_activated_element_followup() output
    ({group -> {'volcano_stats': ...}}, plus '_'-prefixed extras) or a plain
    {group -> volcano_results} mapping, and return {group -> volcano_results}.
    """
    out = {}
    for name, val in results.items():
        if str(name).startswith('_'):          # e.g. '_combined_ttests'
            continue
        if isinstance(val, dict) and 'volcano_stats' in val:
            out[name] = val['volcano_stats']
        elif isinstance(val, dict) and val and \
                all(isinstance(v, dict) and 'stats' in v for v in val.values()):
            out[name] = val
        else:
            print(f"  skipping '{name}': not a volcano-results mapping")
    return out


def count_significant_by_condition(results, conditions=None,
                                   effect_size_cutoff=0.25, pval_cutoff=0.05,
                                   use_stored_flags=True):
    """
    Tally activated and repressed elements per condition, per element type.

    Parameters
    ----------
    results : dict
        run_activated_element_followup() output, or {group -> volcano_results}.
    conditions : list of str or None
        Condition order (increasing [MYT1L]).  Defaults to the key order of the
        first group's volcano_results, which is already the sorted order.
    use_stored_flags : bool
        True uses the 'sig_up'/'sig_down' flags stored by
        calculate_expression_vs_shuffled_volcano_statistics, so the counts match
        the red/blue points on the volcanoes exactly.  False re-thresholds with
        the cutoffs given here.

    Returns
    -------
    DataFrame with columns: group, condition, n_activated, n_repressed,
    n_tested, pct_activated, pct_repressed.
    """
    vmap = _as_volcano_results_map(results)
    if not vmap:
        return pd.DataFrame(columns=['group', 'condition', 'n_activated',
                                     'n_repressed', 'n_tested',
                                     'pct_activated', 'pct_repressed'])

    if conditions is None:
        conditions = list(next(iter(vmap.values())).keys())

    rows = []
    for group, vres in vmap.items():
        for cond in conditions:
            if cond not in vres:
                print(f"  '{group}' has no condition '{cond}' - skipping")
                continue
            stats = vres[cond]['stats']
            n_up = len(select_activated(stats, effect_size_cutoff, pval_cutoff,
                                        'up', use_stored_flags))
            n_dn = len(select_activated(stats, effect_size_cutoff, pval_cutoff,
                                        'down', use_stored_flags))
            n_tot = len(stats)
            rows.append({
                'group': group,
                'condition': cond,
                'n_activated': n_up,
                'n_repressed': n_dn,
                'n_tested': n_tot,
                'pct_activated': 100.0 * n_up / n_tot if n_tot else np.nan,
                'pct_repressed': 100.0 * n_dn / n_tot if n_tot else np.nan,
            })
    return pd.DataFrame(rows)


def plot_significance_counts(results, conditions=None,
                             effect_size_cutoff=0.25, pval_cutoff=0.05,
                             use_stored_flags=True,
                             style='diverging',
                             value='count',
                             color_up='red', color_down='blue',
                             bar_alpha=0.8,
                             sharex=True,
                             annotate=True,
                             bar_height=0.62,
                             panel_height_per_condition=0.34,
                             fig_width=7.0,
                             title='Significant elements per [MYT1L] condition',
                             savepath=None):
    """
    Horizontal bar plot of activated / repressed element counts per condition,
    one panel per element type.

    Conditions run top-to-bottom in the order given (i.e. increasing [MYT1L]),
    so each panel reads as a dose series.

    Parameters
    ----------
    results : dict
        run_activated_element_followup() output, or {group -> volcano_results}.
    conditions : list of str or None
        Condition order; defaults to the volcano_results key order.
    style : 'diverging' (default) | 'grouped'
        'diverging' puts repressed to the left of zero and activated to the
        right - a back-to-back layout that makes the up/down balance obvious.
        The x tick labels stay positive on both sides.
        'grouped' draws two bars per condition, both from zero.
    value : 'count' (default) | 'percent'
        Bar length is the raw element count, or the percentage of that element
        type's tested elements.  Use 'percent' when the groups differ a lot in
        size (214 vs 91 vs 33 elements here) and you want them comparable.
    sharex : bool
        Share the x-axis across panels.  True keeps every panel on one scale, so
        a small group genuinely looks small; set False to let each panel
        auto-scale.
    annotate : bool
        Write the count (or percentage) at the end of each non-zero bar.
    savepath : optional path; the figure is saved there at 300 dpi.

    Returns
    -------
    (counts DataFrame from count_significant_by_condition(), matplotlib Figure)
    """
    counts = count_significant_by_condition(
        results, conditions=conditions,
        effect_size_cutoff=effect_size_cutoff, pval_cutoff=pval_cutoff,
        use_stored_flags=use_stored_flags)
    if counts.empty:
        print("No counts to plot")
        return counts, None

    groups = list(dict.fromkeys(counts['group']))
    if conditions is None:
        conditions = list(dict.fromkeys(counts['condition']))
    conditions = [c for c in conditions if c in set(counts['condition'])]

    if value == 'percent':
        up_col, dn_col, unit = 'pct_activated', 'pct_repressed', '%'
        xlabel = ('% of elements significant '
                  f'(|effect| > {effect_size_cutoff}, p < {pval_cutoff})')
    else:
        up_col, dn_col, unit = 'n_activated', 'n_repressed', ''
        xlabel = ('Number of elements '
                  f'(|effect| > {effect_size_cutoff}, p < {pval_cutoff})')

    n_cond = len(conditions)
    panel_h = max(1.8, panel_height_per_condition * n_cond + 1.0)
    fig, axes = plt.subplots(len(groups), 1,
                             figsize=(fig_width, panel_h * len(groups)),
                             sharex=sharex, squeeze=False)
    axes = axes[:, 0]

    # y descending so the first condition sits at the top of each panel
    y_pos = np.arange(n_cond)[::-1].astype(float)

    def _fmt(v):
        return f'{v:.1f}{unit}' if value == 'percent' else f'{int(v)}'

    # Shared limit so panels stay comparable when sharex=True
    global_max = max(1.0, float(np.nanmax(counts[[up_col, dn_col]].values)))

    for ax, group in zip(axes, groups):
        sub = counts[counts['group'] == group].set_index('condition')
        up = np.array([sub.loc[c, up_col] if c in sub.index else 0.0
                       for c in conditions], dtype=float)
        dn = np.array([sub.loc[c, dn_col] if c in sub.index else 0.0
                       for c in conditions], dtype=float)
        n_tested = int(sub['n_tested'].max()) if len(sub) else 0
        lim_src = global_max if sharex else max(1.0, np.nanmax(np.r_[up, dn]))

        if style == 'grouped':
            off = bar_height / 4.0
            ax.barh(y_pos + off, up, height=bar_height / 2.0, color=color_up,
                    alpha=bar_alpha, edgecolor='black', linewidth=0.5,
                    label='Activated')
            ax.barh(y_pos - off, dn, height=bar_height / 2.0, color=color_down,
                    alpha=bar_alpha, edgecolor='black', linewidth=0.5,
                    label='Repressed')
            ax.set_xlim(0, lim_src * 1.18)
            if annotate:
                for ys, vals in ((y_pos + off, up), (y_pos - off, dn)):
                    for y, v in zip(ys, vals):
                        if v > 0:
                            ax.text(v, y, ' ' + _fmt(v), va='center',
                                    ha='left', fontsize=7)
        else:   # diverging: repressed left of zero, activated right
            ax.barh(y_pos, up, height=bar_height, color=color_up,
                    alpha=bar_alpha, edgecolor='black', linewidth=0.5,
                    label='Activated')
            ax.barh(y_pos, -dn, height=bar_height, color=color_down,
                    alpha=bar_alpha, edgecolor='black', linewidth=0.5,
                    label='Repressed')
            ax.axvline(0.0, color='black', lw=0.9)
            ax.set_xlim(-lim_src * 1.22, lim_src * 1.22)
            # tick labels are magnitudes, so the left half does not read negative
            ax.xaxis.set_major_formatter(
                plt.FuncFormatter(lambda v, _: f'{abs(v):g}'))
            if annotate:
                for y, v in zip(y_pos, up):
                    if v > 0:
                        ax.text(v, y, ' ' + _fmt(v), va='center', ha='left',
                                fontsize=7)
                for y, v in zip(y_pos, dn):
                    if v > 0:
                        ax.text(-v, y, _fmt(v) + ' ', va='center', ha='right',
                                fontsize=7)

        ax.set_yticks(y_pos)
        ax.set_yticklabels(relabel_conditions(conditions), fontsize=8)
        ax.set_ylim(-0.7, n_cond - 0.3)
        ax.set_ylabel('[MYT1L] condition', fontsize=9)
        ax.set_title(f'{group}   (n = {n_tested} elements tested)', fontsize=10)
        ax.grid(True, axis='x', alpha=0.2)
        ax.set_axisbelow(True)

    axes[-1].set_xlabel(xlabel, fontsize=9)
    if sharex:
        for ax in axes[:-1]:
            ax.tick_params(axis='x', labelbottom=False)

    # One figure-level legend below the panels: a per-axes legend sits on top of
    # the bottom bar in 'grouped' style, and repeating it per panel is noise.
    handles, hlabels = axes[0].get_legend_handles_labels()
    fig.legend(handles, hlabels, fontsize=8, ncol=2, loc='lower center',
               bbox_to_anchor=(0.5, 0.0), framealpha=0.9)

    if title:
        fig.suptitle(title, fontsize=11)
        plt.tight_layout(rect=(0, 0.035, 1, 0.97))
    else:
        plt.tight_layout(rect=(0, 0.035, 1, 1))

    if savepath:
        fig.savefig(savepath, dpi=300, bbox_inches='tight')
        print(f"  saved -> {savepath}")
    plt.show()
    return counts, fig


# =============================================================================
# SECTION 7 - bin x element expression heatmap, clustered by element type
# =============================================================================

# Default block colours for the element-type bar drawn above the heatmap.
_GROUP_BAR_COLORS = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3']


def _lay_out_block_labels(ax, texts, pad_px=2.0, gap_px=7.0):
    """
    Keep the element-type block labels inside `ax` and clear of each other.

    A narrow block at the right edge ('Open chromatin' is 33 of ~339 columns)
    centres its label over the colour bar, and pulling it back in can push it
    into its left-hand neighbour.  One right-to-left pass fixes both: each
    label is moved left just far enough to clear the axes edge and the label
    after it, then everything is clamped to the left edge.
    """
    if not texts:
        return
    try:
        renderer = _get_renderer(ax.figure)
    except Exception:                     # no renderer -> leave the text alone
        return
    ax_bb = ax.get_window_extent(renderer)
    inv = ax.transData.inverted()

    def _shift(txt, dx_px):
        x_disp, y_disp = ax.transData.transform(txt.get_position())
        new_x, _ = inv.transform((x_disp + dx_px, y_disp))
        txt.set_position((new_x, txt.get_position()[1]))

    right_bound = ax_bb.x1 - pad_px
    for txt in reversed(texts):
        bb = txt.get_window_extent(renderer)
        if bb.x1 > right_bound:
            _shift(txt, right_bound - bb.x1)
            bb = txt.get_window_extent(renderer)
        right_bound = bb.x0 - gap_px

    # Left edge wins over the separation pass when the labels do not all fit.
    for txt in texts:
        bb = txt.get_window_extent(renderer)
        if bb.x0 < ax_bb.x0 + pad_px:
            _shift(txt, (ax_bb.x0 + pad_px) - bb.x0)


# Block / table label used when the heatmap is drawn without type grouping.
_ALL_ELEMENTS_LABEL = 'All elements'

# Strip / dendrogram colours for hierarchical clusters (distinct from the
# element-type colours so the two bars above the heatmap cannot be confused).
_CLUSTER_COLORS = ['#8172B3', '#937860', '#DA8BC3', '#CCB974', '#64B5CD',
                   '#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8C8C8C']


def _cluster_column_order(values, metric='euclidean', method='average',
                          cluster_on='values', optimal_leaf_order=True,
                          n_clusters=None, start_row=0):
    """
    Hierarchically cluster the COLUMNS of `values` (bins x elements) by their
    profile across bins, and return (perm, linkage, labels).

    cluster_on : 'values' clusters the plotted values (level and shape
        together); 'delta' subtracts the `start_row` bin from every bin first,
        so elements group by response regardless of where they start;
        'zscore' standardises each element across bins (shape only).
    metric, method : passed to scipy's pdist / linkage.  'euclidean' with
        'average' is the default; 'correlation' compares shape only and is
        undefined for a perfectly flat profile (those distances are set to the
        largest finite one, with a warning).
    optimal_leaf_order : reorder each merge so adjacent leaves are as similar
        as possible - the same tree, a more readable column order.
    n_clusters : cut the tree into this many clusters (labels 1..k), else None.

    Rows (bins) are never reordered: they carry the [MYT1L] series.
    """
    from scipy.cluster.hierarchy import (linkage, leaves_list, fcluster,
                                         optimal_leaf_ordering)
    from scipy.spatial.distance import pdist

    X = np.asarray(values, dtype=float).T          # rows = elements
    if cluster_on == 'delta':
        X = X - X[:, [start_row]]
    elif cluster_on == 'zscore':
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            mu = np.nanmean(X, axis=1, keepdims=True)
            sd = np.nanstd(X, axis=1, keepdims=True)
        sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
        X = (X - np.where(np.isfinite(mu), mu, 0.0)) / sd
    elif cluster_on != 'values':
        raise ValueError("cluster_on must be 'values', 'delta' or 'zscore'")

    # A partially-NaN element still has a usable profile: fill its gaps with
    # that bin's mean so one missing replicate set does not drop the element.
    bad = ~np.isfinite(X)
    if bad.any():
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            bin_mean = np.nanmean(X, axis=0)
        bin_mean = np.where(np.isfinite(bin_mean), bin_mean, 0.0)
        X[bad] = np.take(bin_mean, np.nonzero(bad)[1])

    if X.shape[0] < 3:
        return np.arange(X.shape[0]), None, None

    d = pdist(X, metric=metric)
    if not np.all(np.isfinite(d)):
        n_bad = int((~np.isfinite(d)).sum())
        fin = d[np.isfinite(d)]
        d = np.where(np.isfinite(d), d, fin.max() if fin.size else 1.0)
        print(f"  WARNING: {n_bad} undefined distance(s) under "
              f"metric='{metric}' (a flat profile has no variance) set to the "
              f"largest finite distance")
    Z = linkage(d, method=method)
    if optimal_leaf_order:
        Z = optimal_leaf_ordering(Z, d)
    perm = leaves_list(Z)
    labels = None
    if n_clusters:
        labels = fcluster(Z, t=int(n_clusters), criterion='maxclust')
    return perm, Z, labels


def build_bin_element_matrix(element_groups,
                             normalized_motif_exp, normalized_element_ids,
                             normalization_results, sample_names,
                             conditions=None,
                             value_source='normalized',
                             agg='mean',
                             offset_a=0.0, offset_condition='RFP',
                             sort_by='RFP', sort_ascending=True,
                             overlap='keep', drop_all_nan=True,
                             group_by_type=True,
                             cluster_metric='euclidean',
                             cluster_method='average',
                             cluster_on='values',
                             optimal_leaf_order=True,
                             n_clusters=None,
                             cluster_start=None):
    """
    Build a (conditions x elements) expression matrix with the columns blocked
    by element type and sorted within each block - or, with
    group_by_type=False, pooled into one block and sorted as a whole.

    Parameters
    ----------
    element_groups : dict {group_name -> id list OR path to an ID .txt file}
        Same argument as run_activated_element_followup().  Block order on the
        x-axis follows this dict's key order.
    conditions : list of condition prefixes, top-to-bottom on the y-axis.
        None = every condition present in `sample_names`, in order of first
        appearance.
    value_source : 'normalized' -> `normalized_motif_exp` (shuffled-normalized
        log2 RNA/DNA, the same scale as the volcano x-axis);
        'raw' -> normalization_results['test_expression'].
    agg : 'mean' | 'median' - how replicates are collapsed to one value per
        element per bin.
    offset_a, offset_condition : subtract `offset_a` from every replicate of
        `offset_condition` before aggregating.  Use offset_a=0.13 to remove the
        known RFP normalization offset (see the module docstring).  It is a
        constant shift, so it does not change the within-block sort order.
    sort_by : condition name (default 'RFP'), 'mean' (mean across the plotted
        conditions), or 'cluster'.  Columns are sorted by that value within
        each block, lowest first when `sort_ascending`.
        'cluster' instead orders the columns by hierarchical clustering of
        their profile across bins, so elements with a similar response sit
        together rather than being ranked by one bin.  Clustering runs inside
        each block, so one tree when group_by_type=False and one per type
        otherwise.  `sort_ascending` is ignored.
    cluster_metric, cluster_method, cluster_on, optimal_leaf_order,
    n_clusters, cluster_start : only used when sort_by='cluster'.
        cluster_on='values' (default) clusters the plotted values, so level
        and shape both count; 'delta' subtracts the `cluster_start` bin
        (default: the first plotted bin, i.e. RFP) from every bin first, which
        groups elements by response regardless of baseline; 'zscore'
        standardises each element across bins (shape only).
        n_clusters cuts each block's tree into that many clusters, adding an
        'cluster' column to order and a colour strip to the heatmap.
        See _cluster_column_order() for the rest.
    overlap : the ID lists are not disjoint - 32 of the 33 openChrom_v2
        elements are also in unperturbed_noMotif.  'keep' (default) gives a
        shared element one column in each group that lists it, so every block
        has the size it has in the volcano / boxplot analyses.  'first' assigns
        each element to the first group that lists it, which for these three
        lists collapses 'Open chromatin' to a single column.
    drop_all_nan : drop elements whose value is NaN in EVERY plotted condition
        (default True).  They carry no information and would otherwise be
        drawn as solid grey columns.  Elements NaN in only some bins are kept;
        those cells stay grey.
    group_by_type : True (default) blocks the columns by element type.  False
        pools every element of every list into one block labelled
        'All elements', each element ONCE (an ID in two lists is not
        duplicated; `overlap` is ignored), sorted by `sort_by` across the whole
        set.  order['element_types'] still records which list(s) each element
        came from.

    Returns
    -------
    dict with
        'matrix' : DataFrame (conditions x elements), columns in plot order
        'order'  : DataFrame, one row per column: element_id, group, sort_value
        'blocks' : list of (group_name, start_col, stop_col) half-open spans
        'dropped_all_nan' : DataFrame (element_id, group) of removed elements
        'value_source', 'offset_a', 'offset_condition', 'group_by_type' :
            as passed in
    order also carries 'element_types': every ID list containing the element,
    '; '-joined.
    """
    import warnings
    if value_source not in ('normalized', 'raw'):
        raise ValueError("value_source must be 'normalized' or 'raw'")
    expression = (normalized_motif_exp if value_source == 'normalized'
                  else normalization_results['test_expression'])
    expression = np.asarray(expression, dtype=float)

    sample_names = [str(s) for s in sample_names]
    if conditions is None:
        conditions = list(dict.fromkeys(s.split('_')[0] for s in sample_names))
    conditions = [str(c) for c in conditions]

    id_index = {str(e): i for i, e in enumerate(normalized_element_ids)}
    reducer = np.nanmedian if agg == 'median' else np.nanmean

    # -- per-condition replicate columns -------------------------------------
    cond_cols = {}
    for cond in conditions:
        cols = _condition_columns(sample_names, cond)
        if len(cols) == 0:
            print(f"  WARNING: no samples matched condition '{cond}' - skipped")
            continue
        cond_cols[cond] = cols
    conditions = [c for c in conditions if c in cond_cols]
    if not conditions:
        raise ValueError("None of the requested conditions matched sample_names")

    # -- resolve the groups ---------------------------------------------------
    # The ID lists are not disjoint: 32 of the 33 openChrom_v2 elements are also
    # in unperturbed_noMotif.  overlap='keep' (default) gives each group its own
    # column for a shared element, so every block keeps the same size it has in
    # the volcano / boxplot analyses (214 / 91 / 33).  overlap='first' assigns
    # each element to the first group that lists it, which would here collapse
    # 'Open chromatin' to a single column - use it only deliberately.
    if overlap not in ('keep', 'first'):
        raise ValueError("overlap must be 'keep' or 'first'")
    if not group_by_type:
        overlap = 'keep'        # record every list an element is in; the
                                # pooling step below then keeps it once
    dup_note = ('counted once' if not group_by_type
                else 'shown in both' if overlap == 'keep' else 'dropped here')
    ordered_ids, col_group = [], []
    claimed = set()
    for group_name, spec in element_groups.items():
        wanted = (load_element_id_list(spec) if isinstance(spec, str)
                  else [str(x) for x in spec])
        present, missing, dup = [], 0, 0
        for eid in dict.fromkeys(str(x) for x in wanted):
            if eid not in id_index:
                missing += 1
                continue
            if eid in claimed:
                dup += 1
                if overlap == 'first':
                    continue
            present.append(eid)
            claimed.add(eid)
        print(f"  {group_name}: {len(present)} elements"
              + (f", {missing} not in the expression matrix" if missing else "")
              + (f", {dup} also in an earlier group "
                 f"({dup_note})"
                 if dup else ""))
        if not present:
            continue
        ordered_ids.extend(present)
        col_group.extend([group_name] * len(present))
    if not ordered_ids:
        raise ValueError("No requested element IDs were found in "
                         "normalized_element_ids")

    types_of = {}
    for e, g in zip(ordered_ids, col_group):
        types_of.setdefault(e, []).append(g)

    # -- ungrouped: one pool, every element once ------------------------------
    if not group_by_type:
        ordered_ids = list(dict.fromkeys(ordered_ids))
        col_group = [_ALL_ELEMENTS_LABEL] * len(ordered_ids)
        print(f"  ungrouped: {len(ordered_ids)} unique elements in one block")

    # -- condition means, offset applied to `offset_condition` only -----------
    rows = np.empty((len(conditions), len(ordered_ids)), dtype=float)
    r_idx = np.array([id_index[e] for e in ordered_ids], dtype=int)
    for i, cond in enumerate(conditions):
        block = expression[np.ix_(r_idx, cond_cols[cond])]
        if offset_a and cond == offset_condition:
            block = block - offset_a
        with warnings.catch_warnings():      # all-NaN rows -> NaN, silently
            warnings.simplefilter('ignore', RuntimeWarning)
            rows[i, :] = reducer(block, axis=1)

    # -- drop elements with no finite value in any plotted bin ----------------
    all_nan = np.all(np.isnan(rows), axis=0)
    dropped = pd.DataFrame({'element_id': [e for e, k in zip(ordered_ids, all_nan) if k],
                            'group': [g for g, k in zip(col_group, all_nan) if k]})
    if drop_all_nan and all_nan.any():
        for group_name, n in dropped['group'].value_counts(sort=False).items():
            print(f"  {group_name}: dropped {n} element(s) that are NaN in "
                  f"every plotted bin")
        keep = ~all_nan
        rows = rows[:, keep]
        ordered_ids = [e for e, k in zip(ordered_ids, keep) if k]
        col_group = [g for g, k in zip(col_group, keep) if k]
        if not ordered_ids:
            raise ValueError("Every requested element is NaN in all plotted "
                             "conditions")
    elif not drop_all_nan:
        dropped = dropped.iloc[0:0]

    # -- within-block sort ----------------------------------------------------
    # Done on positional arrays, not on column labels: with overlap='keep' the
    # same element ID can head two columns.
    group_rank = {g: i for i, g in enumerate(element_groups)}
    grp_rank = np.array([group_rank.get(g, len(group_rank)) for g in col_group])
    linkages, cluster_labels = {}, None

    if str(sort_by) == 'cluster':
        # One tree per block, so blocks stay contiguous; with
        # group_by_type=False that is a single tree over every element.
        start_row = (conditions.index(str(cluster_start))
                     if cluster_start is not None and str(cluster_start) in conditions
                     else 0)
        sort_vals = np.full(rows.shape[1], np.nan)
        cluster_labels = np.zeros(rows.shape[1], dtype=int)
        col_group_arr = np.array(col_group, dtype=object)
        perm_parts, next_label = [], 0
        for group_name in dict.fromkeys(col_group):
            cols = np.flatnonzero(col_group_arr == group_name)
            p, Z, lab = _cluster_column_order(
                rows[:, cols], metric=cluster_metric, method=cluster_method,
                cluster_on=cluster_on, optimal_leaf_order=optimal_leaf_order,
                n_clusters=n_clusters, start_row=start_row)
            perm_parts.append(cols[p])
            linkages[group_name] = Z
            if lab is not None:
                cluster_labels[cols] = lab + next_label
                next_label += int(lab.max())
        perm = (np.concatenate(perm_parts) if perm_parts
                else np.arange(rows.shape[1]))
        if not n_clusters:
            cluster_labels = None
        on_txt = {'values': 'plotted values',
                  'delta': f'change from {conditions[start_row]}',
                  'zscore': 'z-scored profile'}[cluster_on]
        print(f"  clustered columns: metric='{cluster_metric}', "
              f"method='{cluster_method}', on {on_txt}"
              + (f", cut into {n_clusters} cluster(s) per block"
                 if n_clusters else ""))
    else:
        if sort_by == 'mean':
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                sort_vals = np.nanmean(rows, axis=0)
        elif str(sort_by) in conditions:
            sort_vals = rows[conditions.index(str(sort_by))].copy()
        else:
            raise ValueError(f"sort_by='{sort_by}' is not 'cluster', 'mean' or "
                             f"one of the plotted conditions {conditions}")

        key = sort_vals if sort_ascending else -sort_vals
        key = np.where(np.isnan(sort_vals), np.inf, key)  # NaNs to block's end
        perm = np.lexsort((key, grp_rank))                # last key is primary

    rows = rows[:, perm]
    ordered_ids = [ordered_ids[i] for i in perm]
    col_group = [col_group[i] for i in perm]

    mat = pd.DataFrame(rows, index=conditions, columns=ordered_ids)
    order = pd.DataFrame({'element_id': ordered_ids,
                          'group': col_group,
                          'sort_value': sort_vals[perm]})

    blocks, start = [], 0
    for group_name in dict.fromkeys(col_group):
        n = int(sum(g == group_name for g in col_group))
        blocks.append((group_name, start, start + n))
        start += n

    order['element_types'] = ['; '.join(types_of[e]) for e in order['element_id']]
    if cluster_labels is not None:
        order['cluster'] = cluster_labels[perm]

    return {'matrix': mat, 'order': order, 'blocks': blocks,
            'dropped_all_nan': dropped,
            'value_source': value_source,
            'offset_a': offset_a, 'offset_condition': offset_condition,
            'group_by_type': bool(group_by_type),
            'sort_by': sort_by, 'linkages': linkages,
            'cluster_on': cluster_on if str(sort_by) == 'cluster' else None}


# Row order of the transition table: the four asked-for classes first, then
# the two that complete the partition so each column sums to its group size.
_TRANSITION_CLASSES = [
    'Repressed -> more repressed',
    'Repressed -> activated',
    'Activated -> more activated',
    'Activated -> repressed',
    'Repressed -> less repressed (still < 0)',
    'Activated -> less activated (still > 0)',
    'Unclassified (0 or NaN in either bin)',
]


def classify_sign_transitions(start, end):
    """
    Classify each element by the sign of its start value and how its end value
    compares, with repressed = log2FC < 0 and activated = log2FC > 0.

        start < 0 : end < start       -> 'Repressed -> more repressed'
                    end > 0           -> 'Repressed -> activated'
                    start <= end <= 0 -> 'Repressed -> less repressed'
        start > 0 : end > start       -> 'Activated -> more activated'
                    end < 0           -> 'Activated -> repressed'
                    0 <= end <= start -> 'Activated -> less activated'
        start == 0, or NaN in either  -> 'Unclassified'

    Returns an object array of labels from _TRANSITION_CLASSES.
    """
    s = np.asarray(start, dtype=float)
    e = np.asarray(end, dtype=float)
    lab = np.full(s.shape, _TRANSITION_CLASSES[6], dtype=object)
    ok = np.isfinite(s) & np.isfinite(e)
    rep_ = ok & (s < 0)
    act = ok & (s > 0)
    lab[rep_ & (e < s)] = _TRANSITION_CLASSES[0]
    lab[rep_ & (e > 0)] = _TRANSITION_CLASSES[1]
    lab[rep_ & (e >= s) & (e <= 0)] = _TRANSITION_CLASSES[4]
    lab[act & (e > s)] = _TRANSITION_CLASSES[2]
    lab[act & (e < 0)] = _TRANSITION_CLASSES[3]
    lab[act & (e <= s) & (e >= 0)] = _TRANSITION_CLASSES[5]
    return lab


def count_sign_transitions(built, start_condition='RFP', end_conditions=None,
                           verbose=True):
    """
    Count, per element type, how elements move between the repressed (< 0) and
    activated (> 0) states from `start_condition` to each end condition.

    Parameters
    ----------
    built : output of build_bin_element_matrix() (or of
        plot_bin_element_heatmap()[0]).  Uses exactly the plotted values, so
        all-NaN elements are already gone and any `offset_a` is already applied
        to the RFP row.
    start_condition : the bin that defines the starting state (default 'RFP').
    end_conditions : None (default) = the last plotted bin, i.e. the highest
        [MYT1L]; a bin name; a list of bin names; or 'each' for every bin after
        `start_condition`.
    verbose : print one table per end condition.

    Returns
    -------
    dict {end_condition -> DataFrame}.  Rows are the transition classes plus
    'Total'; columns are the element types in block order plus 'All (unique)',
    which counts an element listed in two groups once.  An ungrouped heatmap
    (group_by_type=False) has one 'All elements' column and no 'All (unique)'.  Each element's class is
    also written into built['order'] as column 'transition_to_<end>'.
    """
    mat = built['matrix']
    order = built['order']
    conds = list(mat.index)
    if start_condition not in conds:
        raise ValueError(f"start_condition '{start_condition}' is not a "
                         f"plotted condition {conds}")
    if end_conditions is None:
        end_conditions = [conds[-1]]
    elif end_conditions == 'each':
        end_conditions = conds[conds.index(start_condition) + 1:]
    elif isinstance(end_conditions, str):
        end_conditions = [end_conditions]
    bad = [c for c in end_conditions if c not in conds]
    if bad:
        raise ValueError(f"end condition(s) {bad} not in plotted conditions {conds}")

    groups = list(dict.fromkeys(order['group']))
    vals = mat.values
    start = vals[conds.index(start_condition)]
    first_copy = ~order['element_id'].duplicated().values

    out = {}
    for end_cond in end_conditions:
        if end_cond == start_condition:
            continue
        labels = classify_sign_transitions(start, vals[conds.index(end_cond)])
        order[f'transition_to_{end_cond}'] = labels

        # The pooled column only adds information when there are several
        # groups; an ungrouped heatmap's single column already is the pool.
        pooled = ['All (unique)'] if len(groups) > 1 else []
        table = pd.DataFrame(0, index=_TRANSITION_CLASSES + ['Total'],
                             columns=groups + pooled, dtype=int)
        for g in groups:
            vc = pd.Series(labels[(order['group'] == g).values]).value_counts()
            table.loc[vc.index, g] = vc.values
        if pooled:
            vc = pd.Series(labels[first_copy]).value_counts()
            table.loc[vc.index, 'All (unique)'] = vc.values
        table.loc['Total'] = table.iloc[:-1].sum(axis=0)
        out[end_cond] = table

        if verbose:
            src = built.get('value_source', 'normalized')
            off = built.get('offset_a', 0.0)
            note = f", {built.get('offset_condition', 'RFP')} - {off:g}" if off else ''
            print("\n" + "=" * 78)
            print(f"SIGN TRANSITIONS  {start_condition} -> {end_cond}   "
                  f"[{src}{note}]")
            print("repressed = log2FC < 0, activated = log2FC > 0 "
                  f"(per-element {start_condition} vs {end_cond} values)")
            print("=" * 78)
            print(table.to_string())
            if src == 'raw':
                print("  NOTE: value_source='raw' - 0 here is log2(RNA/DNA) = 0, "
                      "not the shuffled baseline.")
    return out


def plot_bin_element_heatmap(element_groups=None,
                             normalized_motif_exp=None,
                             normalized_element_ids=None,
                             normalization_results=None,
                             sample_names=None,
                             conditions=None,
                             value_source='normalized',
                             agg='mean',
                             offset_a=0.0, offset_condition='RFP',
                             sort_by='RFP', sort_ascending=True,
                             cluster_metric='euclidean',
                             cluster_method='average',
                             cluster_on='values',
                             optimal_leaf_order=True,
                             n_clusters=None,
                             cluster_start=None,
                             show_dendrogram=True,
                             cluster_colors=None,
                             overlap='keep',
                             group_by_type=True,
                             drop_all_nan=True,
                             print_transitions=True,
                             transition_start='RFP',
                             transition_end=None,
                             cmap='RdBu_r',
                             center_zero=None,
                             vmin=None, vmax=None,
                             robust=(2.0, 98.0),
                             title=None,
                             cbar_label=None,
                             group_colors=None,
                             figsize=None,
                             matrix=None,
                             savepath=None):
    """
    Heatmap of expression per sorted bin (y-axis) x element (x-axis).

    One column per element and no element IDs on the plot.  Columns are
    clustered by element type ('MYT1L-bound, with motif' / 'MYT1L-bound, no
    motif' / 'Open chromatin') and, within each type, sorted from lowest to
    highest expression in `sort_by` (default the RFP bin).  Rows are the sorted
    bins in the order of `conditions`, i.e. increasing [MYT1L] downwards.

    Colour scale
    ------------
    center_zero : None (default) centres the scale on 0 when
        value_source='normalized' - those values are already differences from
        the shuffled baseline, so 0 is meaningful - and leaves it uncentred for
        'raw'.  Pass True/False to force it.
    robust : (lo_pct, hi_pct) percentiles used for the limits, so a handful of
        extreme elements do not wash out the panel.  Explicit vmin/vmax win.

    overlap : 'keep' (default) draws an element that is in two ID lists once
        per group, so each block keeps its usual size (214 / 91 / 33); 'first'
        assigns it to the first group only.  See build_bin_element_matrix().

    sort_by='cluster' orders the columns by hierarchical clustering of each
    element's profile across bins instead of ranking them by one bin; with
    group_by_type=False that is a single tree over every element, drawn with a
    dendrogram above the panel (show_dendrogram).  Set n_clusters to cut the
    tree and get a cluster colour strip plus an 'cluster' column in
    built['order'].  cluster_on='delta' clusters the change from the first bin
    rather than the values themselves.  See build_bin_element_matrix().

    group_by_type : True (default) = one block per element type with the
        coloured type bar above it.  False = every element in one block,
        each once, sorted by `sort_by` across the whole set, no type bar; the
        transition table then has a single 'All elements' column.

    drop_all_nan : omit elements that are NaN in every plotted bin (default
        True) instead of drawing them as grey columns.

    print_transitions, transition_start, transition_end : print the
        repressed/activated transition table (count_sign_transitions()) from
        `transition_start` to `transition_end` (None = last plotted bin,
        'each' = every later bin).  The tables land in built['transitions'].

    matrix : optional output of build_bin_element_matrix(), to re-plot with
        different colours without rebuilding the matrix.

    Returns
    -------
    (built, fig) where `built` is the build_bin_element_matrix() dict.
    """
    import matplotlib as mpl

    if matrix is None:
        built = build_bin_element_matrix(
            element_groups, normalized_motif_exp, normalized_element_ids,
            normalization_results, sample_names, conditions=conditions,
            value_source=value_source, agg=agg,
            offset_a=offset_a, offset_condition=offset_condition,
            sort_by=sort_by, sort_ascending=sort_ascending, overlap=overlap,
            drop_all_nan=drop_all_nan, group_by_type=group_by_type,
            cluster_metric=cluster_metric, cluster_method=cluster_method,
            cluster_on=cluster_on, optimal_leaf_order=optimal_leaf_order,
            n_clusters=n_clusters, cluster_start=cluster_start)
    else:
        built = matrix

    if print_transitions:
        built['transitions'] = count_sign_transitions(
            built, start_condition=transition_start,
            end_conditions=transition_end)

    mat = built['matrix']
    blocks = built['blocks']
    data = mat.values.astype(float)
    n_rows, n_cols = data.shape

    # -- colour limits --------------------------------------------------------
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        raise ValueError("The matrix contains no finite values")
    if center_zero is None:
        center_zero = (value_source == 'normalized')
    lo, hi = np.percentile(finite, robust)
    if center_zero:
        lim = float(max(abs(lo), abs(hi))) or 1.0
        auto_vmin, auto_vmax = -lim, lim
    else:
        auto_vmin, auto_vmax = float(lo), float(hi)
    given_vmin, given_vmax = vmin is not None, vmax is not None
    vmin = auto_vmin if vmin is None else vmin
    vmax = auto_vmax if vmax is None else vmax

    # Each figure derives its own limits from its own columns, so two panels
    # over different column sets are NOT on the same scale unless vmin/vmax are
    # passed explicitly.  Print what was used so two panels can be compared.
    src = []
    if not (given_vmin and given_vmax):
        src.append(f"{robust[0]:g}/{robust[1]:g} percentiles of {n_cols} columns")
        src.append('centred on 0' if center_zero else 'not centred')
    if given_vmin or given_vmax:
        src.append('explicit ' + ' and '.join(
            [s for s, g in (('vmin', given_vmin), ('vmax', given_vmax)) if g]))
    print(f"  colour limits: vmin = {vmin:.4g}, vmax = {vmax:.4g}  "
          f"({'; '.join(src)})")

    try:
        cmap_obj = mpl.colormaps[cmap].copy()
    except (AttributeError, TypeError, KeyError):
        cmap_obj = plt.get_cmap(cmap).copy()
    cmap_obj.set_bad('0.85')

    # -- figure ---------------------------------------------------------------
    clustered = str(built.get('sort_by')) == 'cluster'
    tree = built.get('linkages', {}).get(blocks[0][0]) if blocks else None
    want_dendro = bool(show_dendrogram and clustered and len(blocks) == 1
                       and tree is not None)
    if figsize is None:
        figsize = (max(7.0, min(16.0, 0.016 * n_cols + 4.5)),
                   2.2 + 0.34 * n_rows)
    if want_dendro:
        fig, (ax_d, ax) = plt.subplots(
            2, 1, figsize=(figsize[0], figsize[1] + 1.15),
            gridspec_kw={'height_ratios': [0.30, 1.0], 'hspace': 0.05})
    else:
        ax_d = None
        fig, ax = plt.subplots(figsize=figsize)

    im = ax.imshow(np.ma.masked_invalid(data), aspect='auto',
                   cmap=cmap_obj, vmin=vmin, vmax=vmax,
                   interpolation='nearest', origin='upper')

    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(relabel_conditions(list(mat.index)), fontsize=9)
    ax.set_xticks([])
    sort_txt = ('mean expression' if sort_by == 'mean'
                else f'{condition_label(sort_by)} expression')
    grouped = built.get('group_by_type', True)
    if clustered:
        on_txt = {'values': 'values', 'delta': 'change from the first bin',
                  'zscore': 'z-scored profile'}.get(built.get('cluster_on'),
                                                    'values')
        how = (f'hierarchically clustered ({cluster_metric}, {cluster_method}, '
               f'on {on_txt})')
        ax.set_xlabel(f'Elements (n = {n_cols}'
                      + ('' if grouped else ', all types pooled') + '), '
                      + how + (' within each type' if grouped else ''),
                      fontsize=9)
    elif grouped:
        ax.set_xlabel(f'Elements (n = {n_cols}), grouped by type and sorted by '
                      f'{sort_txt} within each type', fontsize=9)
    else:
        ax.set_xlabel(f'Elements (n = {n_cols}, all types pooled), sorted by '
                      f'{sort_txt}', fontsize=9)
    ax.set_ylabel('Sorted bin', fontsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # -- strips above the panel: clusters, then element types -----------------
    # Each strip sits a row-height above the one below it.  The type strip is
    # skipped when ungrouped (a single bar would only repeat the x-label) and
    # the cluster strip only exists when the tree was cut (n_clusters).
    bar_h, bar_gap = 0.34, 0.16              # row units
    strips = []
    if 'cluster' in built['order'].columns:
        labs = built['order']['cluster'].values
        edges = [0] + list(np.flatnonzero(np.diff(labs)) + 1) + [len(labs)]
        spans = [(str(labs[a]), a, b) for a, b in zip(edges[:-1], edges[1:])]
        strips.append(('cluster', spans, cluster_colors or _CLUSTER_COLORS))
    if grouped:
        strips.append(('type', blocks, group_colors or _GROUP_BAR_COLORS))

    block_texts = []
    top = -0.5
    for kind, spans, palette in strips:
        bar_bottom = top - bar_gap - bar_h
        for k, (name, start, stop) in enumerate(spans):
            if start > 0:
                ax.axvline(start - 0.5, color='white',
                           lw=1.6 if kind == 'type' else 1.0, zorder=3)
            col = palette[k % len(palette)]
            ax.add_patch(mpl.patches.Rectangle(
                (start - 0.5, bar_bottom), stop - start, bar_h,
                facecolor=col, edgecolor='none', clip_on=False, zorder=4))
            if kind == 'type':
                block_texts.append(ax.text(
                    (start + stop) / 2.0 - 0.5, bar_bottom - 0.10,
                    f'{name}\n(n = {stop - start})',
                    ha='center', va='bottom', fontsize=8.5, color=col,
                    fontweight='bold', clip_on=False))
            elif (stop - start) >= max(5, 0.035 * n_cols):
                ax.text((start + stop) / 2.0 - 0.5, bar_bottom + bar_h / 2.0,
                        name, ha='center', va='center', fontsize=7,
                        color='white', fontweight='bold', zorder=5)
        top = bar_bottom - (0.85 if kind == 'type' else 0.0)
    ax.set_ylim(n_rows - 0.5, top - 0.10 if strips else -0.5)

    # -- dendrogram over the single clustered block ---------------------------
    if ax_d is not None:
        from scipy.cluster.hierarchy import dendrogram, set_link_color_palette
        kw = dict(no_labels=True, above_threshold_color='0.6')
        if n_clusters and tree.shape[0] >= int(n_clusters) > 1:
            set_link_color_palette(list(cluster_colors or _CLUSTER_COLORS))
            kw['color_threshold'] = tree[-(int(n_clusters) - 1), 2]
        else:
            kw['color_threshold'] = 0.0
        dendrogram(tree, ax=ax_d, **kw)
        set_link_color_palette(None)
        ax_d.set_xlim(0, 10 * n_cols)          # leaf i is centred at 10i + 5
        ax_d.set_xticks([])
        ax_d.set_yticks([])
        for sp in ax_d.spines.values():
            sp.set_visible(False)

    # -- colour bar -----------------------------------------------------------
    cbar = fig.colorbar(im, ax=ax, pad=0.015, fraction=0.035, aspect=14)
    cbar.set_label(cbar_label or
                   ('Normalized expression\n[log2(RNA/DNA) - shuffled mean]'
                    if value_source == 'normalized'
                    else 'Expression [log2(RNA/DNA)]'), fontsize=8.5)
    cbar.ax.tick_params(labelsize=8)

    if title is None:
        title = 'Per-element expression across sorted bins'
        if offset_a:
            title += f'  ({offset_condition} - {offset_a:g})'
    if title:
        title_ax = ax_d if ax_d is not None else ax
        title_ax.set_title(title, fontsize=11,
                           pad=10 if ax_d is not None
                           else (36 if grouped else 10))

    plt.tight_layout()

    # After the layout is settled: a narrow block near an edge - 'Open
    # chromatin' is 33 of ~339 columns - centres its label outside the panel,
    # where it collides with the colour bar.  Slide those back inside.
    _lay_out_block_labels(ax, block_texts)

    if savepath:
        fig.savefig(savepath, dpi=300, bbox_inches='tight')
        print(f"  saved -> {savepath}")
    plt.show()
    return built, fig


# =============================================================================
# SECTION 8 - is a transition class enriched in one element type?
# =============================================================================

# Every classified outcome is tested.  'Unclassified' (NaN in the start or end
# bin) is a data gap rather than an outcome, so it is left out of numerators
# and denominators alike.
_TESTED_TRANSITIONS = _TRANSITION_CLASSES[:6]

# Plot order: grouped by start state, crossings in the middle.
_TRANSITION_PLOT_ORDER = [
    'Repressed -> more repressed',
    'Repressed -> less repressed (still < 0)',
    'Repressed -> activated',
    'Activated -> repressed',
    'Activated -> less activated (still > 0)',
    'Activated -> more activated',
]

# Secondary encoding for element type, so identity is never colour alone.
_GROUP_MARKERS = ['o', 's', 'D', '^', 'v']


def _start_state(label):
    """'Repressed' / 'Activated' prefix of a transition class label."""
    return str(label).split(' -> ')[0]


def _log2_or_woolf(a, b, c, d, z=1.959963984540054):
    """
    log2 odds ratio of the 2x2 table [[a, b], [c, d]] with a Woolf (log-scale
    normal) 95% CI.  A Haldane +0.5 is added to every cell when any cell is 0,
    so the estimate and interval stay finite.
    """
    cells = np.array([a, b, c, d], dtype=float)
    if (cells == 0).any():
        cells = cells + 0.5
    a, b, c, d = cells
    log_or = np.log(a * d / (b * c))
    se = np.sqrt(1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d)
    k = 1.0 / np.log(2.0)
    return log_or * k, (log_or - z * se) * k, (log_or + z * se) * k


def test_transition_enrichment(built, end_condition=None, start_condition='RFP',
                               within_start_state=False, alpha=0.05,
                               verbose=True):
    """
    Test whether any transition class is over- or under-represented in one
    element type compared with all the other elements.

    For every (class, type) pair a 2x2 table is built,

                         in class   not in class
        this type           a            b
        all other types     c            d

    and tested with Fisher's exact test (two-sided).  Benjamini-Hochberg is
    applied across all class x type tests for this end condition.

    "All other types" means every plotted element that is NOT in this type,
    each counted once.  The ID lists overlap (32 of the 33 openChrom_v2
    elements are also in unperturbed_noMotif), so an element shared with this
    type is left out of the comparison set; that keeps each 2x2 table made of
    two disjoint sets.  Tests of two overlapping types are still not
    independent of each other - for these lists the 'no motif' and 'Open
    chromatin' rows test almost the same elements.

    Parameters
    ----------
    built : output of build_bin_element_matrix() / plot_bin_element_heatmap().
        Uses exactly the plotted values (all-NaN elements removed, any RFP
        offset applied), and reclassifies from them, so the result always
        matches `start_condition` / `end_condition` as given here.
    end_condition : bin the change is measured to; None = last plotted bin.
    within_start_state : False (default) - the denominator is every classified
        element of the type, so the six classes share one denominator.  A type
        that simply has more elements below 0 in RFP then shows the
        'Repressed -> ...' classes as enriched.
        True - each class is compared only among elements with the same start
        state (e.g. 'Repressed -> activated' among start-repressed elements).
        This separates "starts in a different place" from "responds
        differently once it is there".
    alpha : q-value threshold for the 'significant' column and the summary.

    Returns
    -------
    DataFrame, one row per (class, type): counts and percentages for the type
    and for the comparison set, log2 odds ratio with 95% CI, p, BH q, stars.
    Also stored in built['enrichment'][end_condition].
    """
    from scipy.stats import fisher_exact

    mat = built['matrix']
    order = built['order']
    conds = list(mat.index)
    if end_condition is None:
        end_condition = conds[-1]
    for c in (start_condition, end_condition):
        if c not in conds:
            raise ValueError(f"'{c}' is not a plotted condition {conds}")
    if start_condition == end_condition:
        raise ValueError("start_condition and end_condition are the same bin")

    labels = classify_sign_transitions(mat.loc[start_condition].values,
                                       mat.loc[end_condition].values)
    ids = order['element_id'].values.astype(str)
    grp = order['group'].values
    groups = list(dict.fromkeys(grp))
    if len(groups) < 2:
        raise ValueError(
            "Enrichment compares element types, so it needs at least two.  "
            "Pass the result of a grouped heatmap (group_by_type=True), not "
            "an ungrouped one.")
    classified = np.isin(labels, _TESTED_TRANSITIONS)
    start_state = np.array([_start_state(l) for l in labels])
    first_copy = ~pd.Series(ids).duplicated().values

    rows = []
    for g in groups:
        in_g = grp == g
        rest = first_copy & ~np.isin(ids, np.unique(ids[in_g]))
        n_classified_g = int((in_g & classified).sum())
        for cat in _TESTED_TRANSITIONS:
            pool = classified.copy()
            if within_start_state:
                pool &= start_state == _start_state(cat)
            hit = labels == cat
            n_g = int((in_g & pool).sum())
            k_g = int((in_g & pool & hit).sum())
            n_r = int((rest & pool).sum())
            k_r = int((rest & pool & hit).sum())
            a, b, c, d = k_g, n_g - k_g, k_r, n_r - k_r

            # No variation to test: one side empty, or the class is absent /
            # universal in the pooled table.
            if n_g == 0 or n_r == 0 or (a + c) == 0 or (b + d) == 0:
                p, l2, lo, hi = np.nan, np.nan, np.nan, np.nan
            else:
                _, p = fisher_exact([[a, b], [c, d]], alternative='two-sided')
                l2, lo, hi = _log2_or_woolf(a, b, c, d)

            rows.append({
                'start_condition': start_condition,
                'end_condition': end_condition,
                'category': cat,
                'group': g,
                'n_classified_group': n_classified_g,
                'n_group': n_g, 'k_group': k_g,
                'pct_group': 100.0 * k_g / n_g if n_g else np.nan,
                'n_rest': n_r, 'k_rest': k_r,
                'pct_rest': 100.0 * k_r / n_r if n_r else np.nan,
                'log2_or': l2, 'log2_or_ci_low': lo, 'log2_or_ci_high': hi,
                'pvalue': float(p) if np.isfinite(p) else np.nan,
            })

    res = pd.DataFrame(rows)
    res['qvalue'] = _bh_fdr(res['pvalue'].values)
    res['stars'] = [_stars(q) for q in res['qvalue']]
    res['significant'] = res['qvalue'] < alpha
    res['direction'] = np.where(res['log2_or'] > 0, 'enriched',
                                np.where(res['log2_or'] < 0, 'depleted', ''))
    res['within_start_state'] = bool(within_start_state)
    built.setdefault('enrichment', {})[end_condition] = res

    if verbose:
        n_tests = int(res['pvalue'].notna().sum())
        denom = ('elements of the type with the same start state'
                 if within_start_state else 'classified elements of the type')
        print("\n" + "=" * 78)
        print(f"TRANSITION-CLASS ENRICHMENT  {start_condition} -> {end_condition}")
        print(f"one type vs all other elements | Fisher's exact, two-sided | "
              f"BH over {n_tests} tests")
        print(f"percentages are of {denom}")
        print("=" * 78)
        show = pd.DataFrame({
            'class': res['category'],
            'type': res['group'],
            'type k/n': [f"{k}/{n} ({p:.0f}%)" if n else '-'
                         for k, n, p in zip(res['k_group'], res['n_group'],
                                            res['pct_group'])],
            'others k/n': [f"{k}/{n} ({p:.0f}%)" if n else '-'
                           for k, n, p in zip(res['k_rest'], res['n_rest'],
                                              res['pct_rest'])],
            'log2 OR [95% CI]': [
                f"{l:+.2f} [{lo:+.2f}, {hi:+.2f}]" if np.isfinite(l) else 'n/a'
                for l, lo, hi in zip(res['log2_or'], res['log2_or_ci_low'],
                                     res['log2_or_ci_high'])],
            'p': [f"{p:.3g}" if np.isfinite(p) else 'n/a' for p in res['pvalue']],
            'q (BH)': [f"{q:.3g}" if np.isfinite(q) else 'n/a'
                       for q in res['qvalue']],
            '': res['stars'].replace({'ns': '', 'n/a': ''}),
        })
        print(show.to_string(index=False))

        hits = res[res['significant']]
        if hits.empty:
            print(f"\n  No class is enriched or depleted in any type at "
                  f"q < {alpha:g}.")
        else:
            print(f"\n  Significant at q < {alpha:g}:")
            for _, r in hits.sort_values('qvalue').iterrows():
                print(f"    {r['category']:<42s} {r['direction']:<8s} in "
                      f"{r['group']}  ({r['pct_group']:.0f}% vs "
                      f"{r['pct_rest']:.0f}%, q = {r['qvalue']:.3g})")

        shared = int(pd.Series(ids).duplicated().sum())
        if shared:
            print(f"\n  NOTE: {shared} element(s) sit in more than one type.  "
                  f"Each is left out of the comparison set when its own type "
                  f"is tested,\n  so every 2x2 table is valid, but tests of "
                  f"overlapping types are not independent of each other.")
    return res


def plot_transition_enrichment(enrichment, alpha=0.05, group_colors=None,
                               or_cap=6.0, title=None, savepath=None):
    """
    Two-panel view of test_transition_enrichment() output, one row per class.

    Left  : % of each type's elements that fall in the class (the raw data).
    Right : log2 odds ratio (type vs all other elements) with 95% CI.
            Filled marker = BH q < alpha, hollow = not significant; stars at
            the right edge give the q-value level.

    Element types keep the colours of the heatmap's type bar and also get
    their own marker shape.  `or_cap` clips very wide CIs (log2 units); a
    clipped end is drawn as an arrowhead.
    """
    import matplotlib as mpl
    from matplotlib.lines import Line2D
    from matplotlib.transforms import blended_transform_factory

    res = enrichment
    if res is None or len(res) == 0:
        print("  nothing to plot")
        return None

    colors = group_colors or _GROUP_BAR_COLORS
    groups = list(dict.fromkeys(res['group']))
    cats = [c for c in _TRANSITION_PLOT_ORDER if c in set(res['category'])]
    n_g = len(groups)
    step = 0.8 / n_g
    offs = {g: (j - (n_g - 1) / 2.0) * step for j, g in enumerate(groups)}
    y_of = {c: i for i, c in enumerate(cats)}
    within = bool(res['within_start_state'].iloc[0])
    start_c = res['start_condition'].iloc[0]
    end_c = res['end_condition'].iloc[0]

    fig, (ax_p, ax_o) = plt.subplots(
        1, 2, figsize=(12.5, 1.2 + 0.72 * len(cats)), sharey=True,
        gridspec_kw={'width_ratios': [1.0, 1.25], 'wspace': 0.06})

    # -- left: percentages ----------------------------------------------------
    for j, g in enumerate(groups):
        sub = res[res['group'] == g].set_index('category')
        ys = [y_of[c] + offs[g] for c in cats]
        pcts = [sub.loc[c, 'pct_group'] for c in cats]
        ax_p.barh(ys, pcts, height=step * 0.82, color=colors[j % len(colors)],
                  edgecolor='none', zorder=3)
        # A 0% bar is invisible; label it so it cannot be read as missing.
        for y, pc, c in zip(ys, pcts, cats):
            if np.isfinite(pc) and sub.loc[c, 'k_group'] == 0:
                ax_p.text(0.6, y, '0', ha='left', va='center', fontsize=7.5,
                          color='0.35', zorder=4)
    ax_p.set_xlabel("% of the type's elements with the same "
                    f"{condition_label(start_c)} start state" if within else
                    "% of the type's classified elements", fontsize=9)
    ax_p.set_xlim(0, max(5.0, np.nanmax(res['pct_group'].values) * 1.12))

    # -- right: log2 odds ratio with CI --------------------------------------
    # CIs are clipped at `or_cap`, but every point estimate must stay inside:
    # a 0-count cell (Haldane-corrected) lands near +/-6.4, and clipping the
    # point itself would pin it onto the spine on top of its own arrowhead.
    ci = res[['log2_or_ci_low', 'log2_or_ci_high']].values
    ci = np.abs(ci[np.isfinite(ci)])
    pt = np.abs(res['log2_or'].values)
    pt = pt[np.isfinite(pt)]
    lim = min(or_cap, max(1.0, np.ceil((ci.max() if ci.size else 1.0)
                                       * 1.08 * 2) / 2))
    if pt.size:
        lim = max(lim, np.ceil((pt.max() + 0.35) * 2) / 2)
    edge_tf = blended_transform_factory(ax_o.transAxes, ax_o.transData)
    for j, g in enumerate(groups):
        col = colors[j % len(colors)]
        mk = _GROUP_MARKERS[j % len(_GROUP_MARKERS)]
        sub = res[res['group'] == g].set_index('category')
        for c in cats:
            r = sub.loc[c]
            y = y_of[c] + offs[g]
            if not np.isfinite(r['log2_or']):
                ax_o.text(0, y, 'n/a', ha='center', va='center',
                          fontsize=7, color='0.45')
                continue
            lo = max(r['log2_or_ci_low'], -lim)
            hi = min(r['log2_or_ci_high'], lim)
            ax_o.hlines(y, lo, hi, color=col, lw=2.0, zorder=3)
            if r['log2_or_ci_low'] < -lim:
                ax_o.plot(-lim, y, marker='<', color=col, ms=6, zorder=3)
            if r['log2_or_ci_high'] > lim:
                ax_o.plot(lim, y, marker='>', color=col, ms=6, zorder=3)
            sig = bool(r['significant'])
            ax_o.scatter(np.clip(r['log2_or'], -lim, lim), y, s=62, marker=mk,
                         facecolors=col if sig else 'white', edgecolors=col,
                         linewidths=1.6, zorder=4)
            if sig:
                ax_o.text(1.01, y, r['stars'], transform=edge_tf, ha='left',
                          va='center', fontsize=9, color='0.15')
    ax_o.axvline(0.0, color='0.45', lw=1.0, ls='--', zorder=2)
    ax_o.set_xlim(-lim, lim)
    ax_o.set_xlabel('log2 odds ratio, type vs all other elements (95% CI)',
                    fontsize=9)
    ax_o.text(0.0, -0.085, '← depleted', transform=ax_o.transAxes,
              ha='left', va='top', fontsize=8, color='0.4')
    ax_o.text(1.0, -0.085, 'enriched →', transform=ax_o.transAxes,
              ha='right', va='top', fontsize=8, color='0.4')

    # -- shared styling -------------------------------------------------------
    n_rep = sum(_start_state(c) == 'Repressed' for c in cats)
    for ax in (ax_p, ax_o):
        ax.set_ylim(len(cats) - 0.5, -0.5)
        if 0 < n_rep < len(cats):
            ax.axhline(n_rep - 0.5, color='0.75', lw=0.8, zorder=1)
        ax.grid(True, axis='x', color='0.9', lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        ax.spines['left'].set_color('0.6')
        ax.spines['bottom'].set_color('0.6')
        ax.tick_params(colors='0.25', labelsize=8.5)
    ax_p.set_yticks(range(len(cats)))
    ax_p.set_yticklabels([c.replace(' -> ', ' → ') for c in cats],
                         fontsize=9)

    # -- legend: identity (colour + shape) and significance (fill) ------------
    n_lab = res.groupby('group', sort=False)['n_classified_group'].first()
    handles = [Line2D([], [], ls='', marker=_GROUP_MARKERS[j % len(_GROUP_MARKERS)],
                      ms=8, mfc=colors[j % len(colors)],
                      mec=colors[j % len(colors)],
                      label=f"{g} (n = {n_lab[g]})")
               for j, g in enumerate(groups)]
    handles += [Line2D([], [], ls='', marker='o', ms=8, mfc='0.35', mec='0.35',
                       label=f'q < {alpha:g} (BH)'),
                Line2D([], [], ls='', marker='o', ms=8, mfc='white', mec='0.35',
                       mew=1.6, label='not significant')]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles),
               fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.01))

    if title is None:
        title = (f'Transition classes by element type, '
                 f'{condition_label(start_c)} → {condition_label(end_c)}'
                 + ('  (within start state)' if within else ''))
    fig.suptitle(title, fontsize=11.5, y=0.995)
    fig.text(0.5, 0.945, "Fisher's exact test, each type vs all other "
             "elements; Benjamini-Hochberg across all class x type tests",
             ha='center', fontsize=8.5, color='0.35')

    fig.subplots_adjust(left=0.2, right=0.965, top=0.87, bottom=0.2)
    if savepath:
        fig.savefig(savepath, dpi=300, bbox_inches='tight')
        print(f"  saved -> {savepath}")
    # plt.show()
    # return fig
