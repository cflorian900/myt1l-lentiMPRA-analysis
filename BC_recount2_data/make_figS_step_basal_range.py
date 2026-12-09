"""Supplementary figure: step vs basal expression and vs bin range (WT A-B, G527R C-D), at print
size (<= 6.5 x 8 in) with the shared style of ../../fig_style.py.

Writes nonresponsive_step/figures/FigS_step_vs_basal_and_range.{pdf,png}; the earlier
large-canvas version (from ../rfp_step_vs_change.py) is in nonresponsive_step/figures/_prestyle/.

The panels are drawn by rfp_step_vs_change.draw_panel(), so points, fits and slopes are the
script's own.  Lines are fitted to family means by default (FIT; --fit element for the pooled
line), i.e. the slope that rfp_step_vs_change.family_test() tests, as in Figure 5 L-O.  Conventions applied, as in Figure 5 D/E:
    RIS / RLS colours from fig_style (shuffled points and line removed); points faded, fit lines darker and opaque;
    slopes as coloured text instead of a legend; one step y-label; genotype as a plain title.

Run with the TDM env:
    python make_figS_step_basal_range.py [--out DIR] [--name NAME] [--fit family|element]
"""
import argparse
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
STEP_DIR = HERE                                          # BC_recount2_data (no figure_panels/ subdir)
ROOT = os.path.dirname(STEP_DIR)                         # all_posthoc_and_plotting
sys.path[:0] = [STEP_DIR, ROOT]
import fig_style as fs                                   # noqa: E402
import rfp_step_vs_change as vchange                     # noqa: E402

STEP_YLAB = "Step (log$_2$)\nno MYT1L − MYT1L bin 1"
XLAB = {"basal": "Basal expression, no MYT1L (log$_2$)",
        "range": "Bin range (log$_2$)\nmax − min, MYT1L bins 1–6"}
SHORT = {"immediate": "RIS", "late": "RLS", "Shuffled": "Shuffled"}
FIT = "family"                # fit line: "family" (family means, = the test) or "element" (pooled)


def _dark(c, f=0.35):
    r, g, b = mcolors.to_rgb(c)
    return (r * (1 - f), g * (1 - f), b * (1 - f))


def _finish(ax, key):
    """Faded points, dark opaque fit lines, slopes as coloured text (upper left)."""
    groups = {mcolors.to_hex(c).upper() for c in (fs.RIS, fs.RLS, fs.SHUF)}
    shuf = mcolors.to_hex(fs.SHUF).upper()
    for coll in list(ax.collections):                    # drop the shuffled points too
        fc = coll.get_facecolor()
        if len(fc) and mcolors.to_hex(fc[0], keep_alpha=False).upper() == shuf:
            coll.remove()
    import numpy as np
    ys = np.concatenate([c.get_offsets()[:, 1] for c in ax.collections])
    ys = ys[np.isfinite(ys)]
    pad = 0.05 * (ys.max() - ys.min())                  # re-fit y to the RIS/RLS points left
    ax.set_ylim(min(ys.min(), 0) - pad, ys.max() + pad)
    for coll in ax.collections:
        coll.set_alpha(0.2)
    for ln in list(ax.lines):                            # drop the shuffled fit line (RIS/RLS only)
        if mcolors.to_hex(ln.get_color(), keep_alpha=False).upper() == shuf:
            ln.remove()
    for ln in ax.lines:
        if mcolors.to_hex(ln.get_color(), keep_alpha=False).upper() in groups:
            ln.set_color(_dark(ln.get_color())); ln.set_alpha(1.0)
            ln.set_linewidth(1.5); ln.set_zorder(6)
    leg = ax.get_legend()
    rows = []
    for h, t in zip(leg.legend_handles, leg.get_texts()):
        s = t.get_text()
        cls = next((v for k, v in SHORT.items() if k in s), s.split(":")[0])
        if cls == "Shuffled":                            # no shuffled line, so no shuffled slope
            continue
        rows.append((cls, s.split("slope")[-1].strip(), h.get_color()))
    leg.remove()
    order = {"RIS": 0, "RLS": 1, "Shuffled": 2}
    rows.sort(key=lambda r: order.get(r[0], 9))
    for i, (cls, sl, col) in enumerate(rows):
        ax.text(0.02, 0.98 - 0.09 * i, "%s slope %s" % (cls, sl.replace("-", "−")),
                transform=ax.transAxes, ha="left", va="top", color=_dark(col))
    ax.set_xlabel(XLAB[key])
    ax.set_ylabel(STEP_YLAB)


def build(out, name, fit=FIT):
    m = vchange.m
    vchange.SHUF_COL = fs.SHUF                           # shared shuffled grey
    datas = {g: vchange.load_change_data(g) for g in m.GENOTYPES}
    with fs.style():
        fig, axes = plt.subplots(2, 2, figsize=(fs.MAX_W, 5.6),
                                 gridspec_kw=dict(hspace=0.55, wspace=0.38, left=0.12,
                                                  right=0.99, top=0.95, bottom=0.11))
        for r, g in enumerate(m.GENOTYPES):
            for c, key in enumerate(("basal", "range")):
                ax = axes[r, c]
                vchange.draw_panel(ax, datas[g], key, fit=fit)
                for coll in ax.collections:
                    coll.set_sizes([4])
                _finish(ax, key)
                ax.set_title(g, loc="left")
        fs.thin_marks(fig, lw_min=0.5)
        for ax in axes.flat:                             # thin_marks also thins the fits
            for ln in ax.lines:
                if ln.get_zorder() == 6:
                    ln.set_linewidth(1.5)
        fs.normalize_fonts(fig)
        fs.panel_letters(fig, list(axes.flat), letters="ABCD")
        fs.save(fig, out, name)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(STEP_DIR, "nonresponsive_step", "figures"))
    ap.add_argument("--name", default="FigS_step_vs_basal_and_range")
    ap.add_argument("--fit", choices=["family", "element"], default=FIT,
                    help="fit lines through family means (the tested slope) or all elements pooled")
    args = ap.parse_args()
    build(args.out, args.name, args.fit)


if __name__ == "__main__":
    main()
