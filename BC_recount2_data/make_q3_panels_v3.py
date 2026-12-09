"""Q3 figure, version 3: per-element direction calls from all replicates (no replicate split).

Data and tests from ../q3_v3_per_element_test.py (v1 / v2 figures and scripts unchanged):
each element's per-replicate steps vs the pooled shuffled per-replicate steps (Welch t-test,
BH-FDR per genotype); called repressed / activated at q < 0.05, otherwise not significant.

  A (WT), B (G527R)   share of elements called repressed / not significant / activated, per
                      block x class; shuffled controls (bottom row) are the calibration: the
                      share of shuffled sequences called by the same test.
                      Brackets: RIS vs RLS share called repressed (family-label permutation).

Writes nonresponsive_step/figures/Q3_direction_per_element_v3.{pdf,png}.

Run with the TDM env:
    python make_q3_panels_v3.py [--out DIR] [--name NAME]
"""
import argparse
import os
import sys
import tempfile

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from make_step_panels import HERE, load_module

STEP_DIR = HERE                                          # BC_recount2_data (no figure_panels/ subdir)
ROOT = os.path.dirname(STEP_DIR)
sys.path[:0] = [STEP_DIR, ROOT]
import fig_style as fs                                   # noqa: E402
import q3_v3_per_element_test as v3t                     # noqa: E402

COLS = {"Repressed": fs.REP, "Not significant": "#D0D0D0", "Activated": fs.ACT}


def _p_txt(p):
    return "p<0.001" if p < 0.001 else f"p={p:.3f}" if p < 0.1 else f"p={p:.2f}"


def _layout(rows_g):
    """y positions: RIS / RLS pairs per block, gap between blocks, shuffled at the bottom."""
    ys, y, prev = [], 0.0, None
    for r in rows_g.itertuples():
        if prev is not None:
            y -= 1.0 if r.block == prev else 1.6
        ys.append(y); prev = r.block
    return np.array(ys)


def _labels(m, rows_g):
    return [(f"{r.block}: {r.group}" if r.group in m.RESP else "Shuffled controls")
            + f"  (n={r.n})" for r in rows_g.itertuples()]


def _boot(df, rng, n_boot=2000):
    """Mean of change (= -step) with a locus-cluster bootstrap 95% CI."""
    agg = df.assign(ch=-df.step).groupby("locus")["ch"].agg(["sum", "size"])
    s, n = agg["sum"].to_numpy(), agg["size"].to_numpy()
    idx = rng.integers(0, len(s), (n_boot, len(s)))
    bs = s[idx].sum(1) / n[idx].sum(1)
    return s.sum() / n.sum(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def _vbracket(ax, x, y1, y2, txt, sig, side, w):
    col = "#111" if sig else "#9a9a9a"
    d = -w if side == "left" else w
    ax.plot([x - d, x, x, x - d], [y1, y1, y2, y2], color=col, lw=0.7)
    ax.text(x + (-0.4 * w if side == "left" else 0.4 * w), (y1 + y2) / 2, txt, color=col,
            va="center", ha="right" if side == "left" else "left")


def draw_effect(ax, m, t_g, rows_g, rng):
    """Mean change (MYT1L bin 1 - no MYT1L = -step) of the elements called repressed /
    activated in each row, family-bootstrap 95% CI; shuffled row left empty (mean 0).
    Left brackets: RIS vs RLS size among repressed calls (family-label permutation)."""
    ys = _layout(rows_g)
    found, span_lo, span_hi = {}, [], []
    for yy, r in zip(ys, rows_g.itertuples()):
        if r.group not in m.RESP:
            ax.text(0.02, yy, "mean 0 by construction", transform=ax.get_yaxis_transform(),
                    va="center", ha="left", color="#888")
            continue
        types = dict(m.Q3_BLOCKS)[r.block]
        sub = t_g[t_g.type.isin(types) & (t_g.cls == r.group)]
        for dname, dy in (("Repressed", 0.17), ("Activated", -0.17)):
            h = sub[sub.call == dname]
            if len(h) >= m.MIN_DIR:
                mu, lo, hi = _boot(h, rng)
                ax.errorbar([mu], [yy + dy], xerr=[[mu - lo], [hi - mu]], fmt="o", ms=3,
                            color=m.DIR_COL[dname], capsize=2, lw=0.9)
                found[(r.block, r.group, dname)] = (yy + dy, lo, hi, h)
                span_lo.append(lo); span_hi.append(hi)
                if dname == "Activated":
                    ax.text(hi, yy + dy, f" n={len(h)}", va="center", ha="left",
                            color=m.DIR_COL[dname])
            elif dname == "Activated":
                ax.text(0.01, yy + dy, f" n={len(h)} (<{m.MIN_DIR})", va="center", ha="left",
                        color="#888")
    lo_all, hi_all = min(span_lo), max(span_hi)
    span = hi_all - lo_all
    for blk, _ in m.Q3_BLOCKS:
        a, b = found.get((blk, "RIS", "Repressed")), found.get((blk, "RLS", "Repressed"))
        if a is None or b is None:
            continue
        both = __import__("pandas").concat([a[3].assign(_ri=True), b[3].assign(_ri=False)])
        _, p = v3t.perm_share(both.assign(ch=-both.step), "ch", "_ri", rng)
        x = min(a[1], b[1]) - 0.03 * span
        _vbracket(ax, x, a[0], b[0], _p_txt(p), p < 0.05, "left", 0.012 * span)
    ax.axvline(0, color="#999", lw=0.8, ls=":")
    ax.set_xlim(lo_all - 0.35 * span, hi_all + 0.3 * span)
    ax.set_yticks(ys)
    ax.set_yticklabels(_labels(m, rows_g))
    ax.set_ylim(ys.min() - 0.7, ys.max() + 0.7)
    if rows_g.group.iloc[-1] not in m.RESP:         # separator above the shuffled row
        ax.axhline(ys[-1] + 0.8, color="#ccc", lw=0.6)
    ax.set_xlabel("Change (log$_2$)\nMYT1L bin 1 − no MYT1L")


def draw(ax, m, rows_g, tests_g, show_labels):
    ys = _layout(rows_g)
    for yy, r in zip(ys, rows_g.itertuples()):
        left = 0.0
        for call, frac, n in (("Repressed", r.frac_repressed, r.n_repressed),
                              ("Not significant", r.frac_ns, r.n_ns),
                              ("Activated", r.frac_activated, r.n_activated)):
            ax.barh(yy, frac, left=left, height=0.72, color=COLS[call], edgecolor="white", lw=0.6)
            if frac >= 0.12:
                ax.text(left + frac / 2, yy, str(n), ha="center", va="center",
                        color="white" if call != "Not significant" else "#333")
            left += frac
    # RIS vs RLS brackets (share called repressed)
    tg = tests_g.set_index("block")
    for blk, _ in m.Q3_BLOCKS:
        sel = np.where(rows_g.block.to_numpy() == blk)[0]
        if len(sel) != 2 or blk not in tg.index or not np.isfinite(tg.loc[blk, "p_rep_share"]):
            continue
        p = tg.loc[blk, "p_rep_share"]
        y1, y2 = ys[sel[0]], ys[sel[1]]
        col = "#111" if p < 0.05 else "#9a9a9a"
        ax.plot([1.02, 1.04, 1.04, 1.02], [y1, y1, y2, y2], color=col, lw=0.7, clip_on=False)
        ax.text(1.055, (y1 + y2) / 2, _p_txt(p), va="center", ha="left", color=col,
                clip_on=False)
    ax.set_yticks(ys)
    ax.set_yticklabels(_labels(m, rows_g) if show_labels else [])
    ax.set_ylim(ys.min() - 0.7, ys.max() + 0.7)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Proportion of elements")
    if rows_g.group.iloc[-1] not in m.RESP:         # separator above the shuffled row
        ax.axhline(ys[-1] + 0.8, color="#ccc", lw=0.6)


def build(out, name):
    m = load_module(tempfile.mkdtemp(prefix="q3v3_fig_"))
    P = m.prepare()
    t, rows, tests, _ = v3t.run(m, P)
    with fs.style():
        fig, axes = plt.subplots(1, 2, figsize=(fs.MAX_W, 3.9),
                                 gridspec_kw=dict(wspace=0.32, left=0.33, right=0.92,
                                                  top=0.89, bottom=0.13))
        for i, (ax, g) in enumerate(zip(axes, m.GENOTYPES)):
            draw(ax, m, rows[rows.genotype == g].reset_index(drop=True),
                 tests[tests.genotype == g], show_labels=(i == 0))
            ax.set_title(g, loc="left")
        fig.legend(handles=[Patch(color=c) for c in COLS.values()],
                   labels=["Repressed (q < 0.05)", "Not significant", "Activated (q < 0.05)"],
                   loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.6, 1.0))
        fs.normalize_fonts(fig)
        fs.panel_letters(fig, [axes[0]], letters="A")
        fs.panel_letters(fig, [axes[1]], letters="B", dx=0.2)   # B has no y labels
        fs.save(fig, out, name)
        plt.close(fig)


def build4(out, name):
    """4-panel version (as v1 / v2): A / C size of the change of the elements called
    repressed / activated (WT / G527R), B / D the share of each call.  Shuffled controls
    are not shown (calibration rates are in Q3v3_group_summary.csv and the 2-panel version)."""
    m = load_module(tempfile.mkdtemp(prefix="q3v3_fig4_"))
    P = m.prepare()
    t, rows, tests, _ = v3t.run(m, P)
    rng = np.random.default_rng(v3t.SEED + 1)
    with fs.style():
        fig = plt.figure(figsize=(fs.MAX_W, 6.3))
        gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], hspace=0.42, wspace=0.12,
                              left=0.3, right=0.89, top=0.92, bottom=0.08)
        axes = np.array([[fig.add_subplot(gs[r, c]) for c in range(2)] for r in range(2)])
        for r, g in enumerate(m.GENOTYPES):
            rg = rows[(rows.genotype == g) & rows.group.isin(m.RESP)].reset_index(drop=True)
            draw_effect(axes[r, 0], m, t[t.genotype == g], rg, rng)
            draw(axes[r, 1], m, rg, tests[tests.genotype == g], show_labels=False)
            axes[r, 0].set_title(g, loc="left")
        fig.legend(handles=[Patch(color=c) for c in COLS.values()],
                   labels=["Repressed (q < 0.05)", "Not significant", "Activated (q < 0.05)"],
                   loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.6, 1.0))
        fs.thin_marks(fig)
        fs.normalize_fonts(fig)
        fs.panel_letters(fig, list(axes.flat), letters="ABCD")
        fs.save(fig, out, name)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(STEP_DIR, "nonresponsive_step", "figures"))
    ap.add_argument("--layout", choices=["4", "2"], default="4",
                    help="4: effect size + proportions (A-D); 2: proportions only (A-B)")
    args = ap.parse_args()
    if args.layout == "4":
        build4(args.out, "Q3_direction_per_element_v3_4panel")
    else:
        build(args.out, "Q3_direction_per_element_v3")


if __name__ == "__main__":
    main()
