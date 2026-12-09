"""Print-size (<= 6.5 x 8 in) version of myt1l_expression_by_type_per_condition_WT_G527R,
in the shared manuscript style (../fig_style.py), as the other main figures.

  A  WT      one violin panel per sorted condition (No MYT1L, MYT1L bins 1-6)
  B  G527R   same

Each panel: reporter expression of every sequence type (violin, dots = elements, black
bar = mean), dashed line = shuffled-control level (0), one-way ANOVA + all-pairs Tukey HSD
brackets (black stars significant, grey "ns" not), n per type under the axis.  Drawn with
the drawing / statistics helpers of WT/ and G527R/rfp_bin_step_analysis.py (each with its
own data), so the numbers match the large-canvas figures.  At print size the sequence
types are identified by colour (one key), not by x tick labels, and "ns" brackets carry
no p value (exact Tukey p are in the large-canvas figure and the console output).

Writes myt1l_expression_by_type_per_condition_WT_G527R_print.{pdf,png} in this folder.

Run with the TDM env:
    python make_combined_WT_G527R_print.py
"""
import importlib.util
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fig_style as fs                                   # noqa: E402

NAME = "myt1l_expression_by_type_per_condition_WT_G527R_print"


def _load(genotype):
    path = os.path.join(HERE, genotype, "rfp_bin_step_analysis.py")
    spec = importlib.util.spec_from_file_location(f"rfp_bin_step_{genotype}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def draw_block(fig, gs_block, m, groups):
    """2 x 4 grid of condition panels (8th slot returned empty)."""
    cols = [g[2] for g in groups]
    per_cond = {c: m.condition_values(groups, c) for c in m.CONDS}
    lo = min(v.min() for vs in per_cond.values() for v in vs)
    hi = max(v.max() for vs in per_cond.values() for v in vs)
    span = hi - lo
    y0, dy = hi + 0.05 * span, 0.12 * span
    sub = gs_block.subgridspec(2, 4, hspace=0.3, wspace=0.12)
    axes = [fig.add_subplot(sub[r, c]) for r in range(2) for c in range(4)]
    for ax in axes[1:]:
        ax.sharey(axes[0])
    top = y0
    for k, (ax, cond) in enumerate(zip(axes, m.CONDS)):
        data = per_cond[cond]
        m._region_shading(ax, groups)
        m._violin_points(ax, data, cols, s=0.8, point_alpha=0.35, mean_lw=1.0)
        ax.axhline(0, color="#888", lw=0.6, ls="--")
        top = max(top, m._annotate_pairs(ax, data, y0=y0, dy=dy, fs_sig=fs.ANNOT,
                                         fs_ns=fs.MIN_SIZE, ns_pvalue=False))
        for i, d in enumerate(data):
            ax.text(i, lo - 0.07 * span, str(len(d)), ha="center", va="top",
                    fontsize=fs.MIN_SIZE, color="#666")
        ax.set_xticks([])
        ax.set_xlim(-0.6, len(data) - 0.4)
        ax.set_title("No MYT1L" if cond == "RFP" else f"MYT1L bin {k}", loc="left")
        if k % 4 == 0:
            ax.set_ylabel("Expression (log$_2$)")
        else:
            ax.tick_params(labelleft=False)
        for t in ax.texts:     # asterisks sit high in their text box: centre them on the line
            if t.get_text() and set(t.get_text()) <= {"*"}:
                t.set_va("center")
        for ln in ax.lines:                            # brackets drawn for a 25 in canvas
            if ln.get_linewidth() > 1.0:
                ln.set_linewidth(0.5)
    for ax in axes[:len(m.CONDS)]:
        ax.set_ylim(lo - 0.19 * span, top + 0.03 * span)
    axes[-1].axis("off")
    return axes


def main():
    with fs.style():
        fig = plt.figure(figsize=(fs.MAX_W, fs.MAX_H - 0.3))
        outer = fig.add_gridspec(2, 1, hspace=0.22, left=0.09, right=0.99, top=0.95,
                                 bottom=0.03)
        blocks = {}
        for i, g in enumerate(("WT", "G527R")):
            m = _load(g)
            groups = m.load()
            blocks[g] = draw_block(fig, outer[i], m, groups)
        names, cols = [g[0] for g in groups], [g[2] for g in groups]
        # sequence-type key in WT's empty 8th slot; G527R's stays empty
        blocks["WT"][-1].legend([Patch(color=c, alpha=0.6) for c in cols], names,
                                loc="center left", frameon=False, title="Sequence type")
        # n row label, once per block
        fs.normalize_fonts(fig, keep=[t for g in blocks for a in blocks[g] for t in a.texts
                                      if t.get_fontsize() <= fs.MIN_SIZE])
        fig.canvas.draw()
        inv = fig.transFigure.inverted()
        for letter, g in zip("AB", ("WT", "G527R")):
            first = blocks[g][0]
            bb = first.get_tightbbox()
            x = inv.transform((bb.x0, 0))[0]
            y = inv.transform((0, max(a.get_tightbbox().y1 for a in blocks[g][:4])))[1]
            fig.text(x, y + 0.012, letter, fontsize=fs.LETTER, fontweight="bold",
                     ha="left", va="bottom")
            fs.header(fig, x + 0.03, y + 0.012, g)
        fs.save(fig, HERE, NAME)
        plt.close(fig)


if __name__ == "__main__":
    main()
