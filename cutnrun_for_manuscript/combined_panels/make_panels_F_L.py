"""Panels F-L: Mall OE / shRNA and E14 Het / Hom RNA-seq at MYT1L-bound promoters.

  Panel letters follow reading order (from --first-letter, default F).
  --layout v2 (default)
    row 1   F  OE vs shRNA logFC scatter, activator / repressor (shRNA on x, OE on y)
            G  E14 Het vs Hom logFC scatter, activator / repressor (no y = 2x line)
            H  OE logFC vs motif count violins
            I  shRNA logFC vs motif count violins
    row 2   J  % activator / repressor by motif-count bin
            K  |logFC| by motif-count bin, OE only, activator vs repressor
            L  mean |logFC| Het vs Hom, activator / repressor
  --layout v1   (the first version, saved as fig_panels_F_L_v1)
    row 1   F OE/shRNA scatter, G OE violins, H shRNA violins
    row 2   I % bar, J |logFC| boxplot
    row 3   K Het/Hom scatter, L Het/Hom bars

The data are built by running the ORIGINAL scripts' own data-preparation
statements, selected by line range from

    Mall/MallData_analysis_fixed_v3_boxStats.py   (OE / shRNA panels)
    myt1l_cr_rnaseq_posthoc_v3.py                 (Het / Hom panels)

so every column, filter and threshold is the scripts' own.  None of their
plotting or saving statements run (posthoc_v3's save_fig() would write into
figures_v2), and neither script nor any data file is modified.  The panels are
then redrawn here on one figure, copying each script's plotting code.

If either script is edited, re-check the line ranges in MALL_PREP / RNA_PREP.

Run with the TDM env:
    python make_panels_F_L.py [--out DIR] [--layout v1|v2] [--name NAME]
"""
import argparse
import ast
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import seaborn as sns
from scipy.stats import pearsonr, wilcoxon
from statsmodels.formula.api import ols

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                     # cutnrun_for_manuscript
import sys
sys.path.insert(0, os.path.dirname(ROOT))       # all_posthoc_and_plotting: shared palette
import fig_style as fs
MALL_SCRIPT = os.path.join(ROOT, "Mall", "MallData_analysis_fixed_v3_boxStats.py")
RNA_SCRIPT = os.path.join(ROOT, "myt1l_cr_rnaseq_posthoc_v3.py")

# Top-level statements to run, as inclusive (first, last) line ranges.  Only
# data preparation and helper definitions - no figures, no file writes.
MALL_PREP = [
    (8, 212),      # imports, helpers, load CSV + FASTA, PSSM, log2FC, act/rep calls
    (217, 219),    # plot_df (scatter subset; dr_df is built from it)
    (318, 343),    # dr_df, motif bins, palettes
    (440, 469),    # perc_act / perc_rep and exp_df (long |logFC| table)
    (494, 622),    # motif_count_anova, _p_stars, annotate_motif_anova, connect_box_medians
]
RNA_PREP = [
    (38, 91),      # imports, config constants (os.makedirs on line 92 skipped)
    (105, 197),    # helpers (save_fig on 98 skipped)
    (203, 278),    # load, sequences, PSSM, motif counts, FDR subsets
    (337, 345),    # neutral-threshold act/rep columns
    (421, 435),    # concordant Het/Hom act/rep calls
    (440, 441),    # plot_df, plot_df_filt
]


def run_prep(path, ranges):
    """Execute the top-level statements of `path` that start inside `ranges`,
    in a fresh namespace, and return that namespace."""
    with open(path, encoding="utf-8") as fh:
        src = fh.read()
    tree = ast.parse(src)
    keep = [n for n in tree.body
            if any(a <= n.lineno <= b for a, b in ranges)]
    for n in keep:      # a range must not cut a statement in half
        if not any(a <= n.lineno and n.end_lineno <= b for a, b in ranges):
            raise RuntimeError(f"{os.path.basename(path)}: statement at line "
                               f"{n.lineno}-{n.end_lineno} straddles a range "
                               f"edge; the script has changed, update the ranges")
    mod = ast.Module(body=keep, type_ignores=[])
    ns = {"__name__": "prep", "__file__": path}
    cwd = os.getcwd()
    try:
        exec(compile(mod, path, "exec"), ns)    # the scripts os.chdir() themselves
    finally:
        os.chdir(cwd)
    matplotlib.use("Agg")                       # in case a script reset the backend
    return ns


# =============================================================================
# panels
# =============================================================================
def panel_E(ax, m):
    """OE vs shRNA scatter (Mall cell at line 214), axes swapped: shRNA on x."""
    plot_df = m["plot_df"]
    colors_ar = plot_df["activator_repressor_OE"].map(
        {1: fs.ACT, -1: fs.REP, 0: fs.NS}).fillna("#CCCCCC")
    ax.scatter(plot_df["shRNA_log2FC"], plot_df["OE_log2FC"],
               c=colors_ar, alpha=0.6, s=14, linewidths=0)
    lim = max(plot_df["OE_log2FC"].abs().max(),
              plot_df["shRNA_log2FC"].abs().max()) * 1.1
    ax.plot([lim, -lim], [-lim, lim], "k--", linewidth=1)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("logFC (shRNA)")
    ax.set_ylabel("logFC (OE)")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.axvline(0, color="black", linewidth=0.5)
    r, p = pearsonr(plot_df["OE_log2FC"], plot_df["shRNA_log2FC"])
    ax.text(0.97, 0.96, f"r = {r:.3f}, p = {p:.2e}", transform=ax.transAxes,
            fontsize=8, ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7, ec="none"))
    ax.legend(handles=[
        mpatches.Patch(color=fs.ACT, label="Activated (OE and shRNA)"),
        mpatches.Patch(color=fs.REP, label="Repressed (OE and shRNA)"),
        Line2D([0], [0], color="k", linestyle="--", label="y = -x"),
    ], fontsize=7, loc="lower left")
    return r, p


def fmt_p(p):
    """'p=0.012', or scientific mathtext ('p=3.6×10⁻⁷') below 0.001 so small
    p-values never print as p=0.000."""
    if p >= 0.001:
        return f"p={p:.3f}"
    mant, exp = f"{p:.1e}".split("e")
    return rf"p=${mant}\times10^{{{int(exp)}}}$"


def panel_violin(ax, m, logfc_col, title):
    """logFC vs motif-count violins (Mall cell at line 391)."""
    df = m["plot_df"].dropna(subset=["motif_count", logfc_col]).copy()
    df = df[df["motif_count"] <= 4]
    sns.violinplot(data=df, x="motif_count", y=logfc_col,
                   color=fs.WT_LIGHT, ax=ax)
    medians = df.groupby("motif_count")[logfc_col].median()
    ax.plot(medians.index, medians.values, "-o", color=fs.DARK, linewidth=2, markersize=5,
            label="Median logFC")
    model = ols(f"{logfc_col} ~ motif_count", data=df).fit()
    x_range = np.linspace(df["motif_count"].min(), df["motif_count"].max(), 100)
    ax.plot(x_range, model.params["Intercept"] + model.params["motif_count"] * x_range,
            "k--", linewidth=1.5,
            label=f'OLS: β={model.params["motif_count"]:.3f}, '
                  f'{fmt_p(model.pvalues["motif_count"])}')
    ax.axhline(0, color="grey", linewidth=0.5)
    ax.set_xticks(range(5))
    ax.set_xlabel("MYT1L Motif Count")
    ax.set_ylabel(f"logFC ({title})")    # no panel titles; assay goes on the axis
    ax.legend(fontsize=7)
    return model.params["motif_count"], model.pvalues["motif_count"]


def panel_H(ax, m):
    """Stacked % activator / repressor by motif bin (Mall cell at line 472)."""
    order = m["MOTIF_BIN_ORDER"]
    ind = np.arange(len(order))
    ax.bar(ind, m["perc_act"], 0.6, color=fs.ACT, label="% Activated")
    ax.bar(ind, m["perc_rep"], 0.6, color=fs.REP, bottom=m["perc_act"],
           label="% Repressed")
    ax.set_ylabel("% Activated or Repressed")
    ax.set_xlabel("Motif Count (bin)")
    ax.set_xticks(ind)
    ax.set_xticklabels(order)
    ax.set_yticks(np.arange(0, 110, 25))
    ax.set_ylim(0, 100)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)


def panel_I(ax, m):
    """|logFC| by motif bin, OE only, activator vs repressor (Mall cell at 665)."""
    group_order = ["OE Activated", "OE Repressed"]
    group_colors = {"OE Activated": fs.ACT, "OE Repressed": fs.REP}
    order = m["MOTIF_BIN_ORDER"]
    # display labels: the source script names the classes Activator / Repressor
    exp_df = m["exp_df"].assign(group=m["exp_df"]["group"].replace(
        {"OE Activator": "OE Activated", "OE Repressor": "OE Repressed"}))
    sns.boxplot(data=exp_df, x="motif_bin", y="|logFC|", hue="group",
                hue_order=group_order, order=order, palette=group_colors,
                showfliers=False, ax=ax)
    ax.set_xlabel("Motif Count")
    ax.set_ylabel("|log₂FC|")
    ax.legend(title="Assay × Class", bbox_to_anchor=(0, 1), loc="upper left",
              fontsize=8, title_fontsize=8)
    print("\n=== ANOVA: motif count effect on |logFC| (OE only) ===")
    # Same statistics and text as the script's annotate_motif_anova(), but the
    # box is drawn once: in the original the ax.text call sits inside the
    # per-group loop, stacking one semi-transparent copy per group.
    res = m["motif_count_anova"](exp_df, group_order, value_col="|logFC|",
                                 bin_order=order)
    lines = [f"{g}: n/a" if res.get(g) is None else
             f"{g}: p={res[g]['p']:.2g} {m['_p_stars'](res[g]['p'])}"
             for g in group_order]
    ax.text(0.99, 0.98, "One-way ANOVA (|logFC| ~ motif bin)\n" + "\n".join(lines),
            transform=ax.transAxes, va="top", ha="right", fontsize=7.5,
            bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.85))
    m["connect_box_medians"](ax, exp_df, order, group_order, group_colors)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + (hi - lo) * 0.18)     # headroom for legend + ANOVA box
    return res


def panel_J(ax, e):
    """E14 Het vs Hom scatter (posthoc_v3 cell at line 437), y = 2x line removed."""
    plot_df = e["plot_df"]
    colors_ar = plot_df["activator_repressor_hom"].map(
        {1: fs.ACT, -1: fs.REP, 0: fs.NS}).fillna("#CCCCCC")
    ax.scatter(plot_df["logFC_genotypeHet"], plot_df["logFC_genotypeHom"],
               c=colors_ar, alpha=0.6, s=14, linewidths=0)
    lim = max(plot_df["logFC_genotypeHet"].abs().max(),
              plot_df["logFC_genotypeHom"].abs().max()) * 1.1
    ax.plot([-lim, lim], [-lim, lim], "k--", linewidth=1)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("logFC (Het/WT)")
    ax.set_ylabel("logFC (Hom/WT)")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.axvline(0, color="black", linewidth=0.5)
    r, p = pearsonr(plot_df["logFC_genotypeHet"], plot_df["logFC_genotypeHom"])
    ax.text(0.05, 0.93, f"r = {r:.3f}, p = {p:.2e}", transform=ax.transAxes,
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7, ec="none"))
    ax.legend(handles=[
        mpatches.Patch(color=fs.ACT, label="Activated (Het and Hom)"),
        mpatches.Patch(color=fs.REP, label="Repressed (Het and Hom)"),
        Line2D([0], [0], color="k", linestyle="--", label="y = x"),
    ], fontsize=7, loc="lower right")
    return r, p


def panel_K(ax, e):
    """Mean |logFC| Het vs Hom, activator / repressor (posthoc_v3 line 475)."""
    melted = e["plot_df_filt"][["logFC_genotypeHet", "logFC_genotypeHom",
                                "activator_repressor_hom"]].copy()
    melted["ar_label"] = melted["activator_repressor_hom"].map(
        {1: "Activated", -1: "Repressed"})
    melted["|logFC| Het"] = melted["logFC_genotypeHet"].abs()
    melted["|logFC| Hom"] = melted["logFC_genotypeHom"].abs()
    melted_long = melted[["ar_label", "|logFC| Het", "|logFC| Hom"]].melt(
        id_vars="ar_label", var_name="Genotype", value_name="|logFC|")
    order = ["Activated", "Repressed"]
    sns.barplot(data=melted_long, x="ar_label", y="|logFC|", hue="Genotype",
                palette=[fs.WT_LIGHT, fs.COND_B],  # Het / Hom: shades, not direction hues
                ax=ax, capsize=0.1,
                order=order, err_kws={"linewidth": 1.5}, seed=0)
    bar_patches = [p for p in ax.patches if p.get_height() > 1e-6]
    het_bars = bar_patches[:len(order)]
    hom_bars = bar_patches[len(order):2 * len(order)]
    ax.set_ylim(bottom=0)
    ax.figure.canvas.draw()
    pvals = {}
    for i, grp in enumerate(order):
        sub = melted[melted["ar_label"] == grp]
        if len(sub) < 4:
            continue
        # paired: each gene contributes both its Het and its Hom value
        _, pval = wilcoxon(sub["|logFC| Het"], sub["|logFC| Hom"],
                           alternative="two-sided")
        pvals[grp] = pval
        bar_top = max(het_bars[i].get_height() if i < len(het_bars) else 0,
                      hom_bars[i].get_height() if i < len(hom_bars) else 0)
        # clear the error bars too, not just the bars
        for ln in ax.lines:
            xs, ys = np.asarray(ln.get_xdata()), np.asarray(ln.get_ydata())
            if len(xs) and np.nanmax(np.abs(xs - i)) < 0.5:   # NaN = segment breaks
                bar_top = max(bar_top, np.nanmax(ys))
        y_offset = (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.03
        ax.text(i, bar_top + y_offset, f"p={pval:.2g}",
                ha="center", va="bottom", fontsize=8)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.22)
    ax.set_xlabel("MYT1L Function at Peak")
    # error bars: seaborn >= 0.12 default ("ci", 95), bootstrapped; stated in the legend
    ax.set_ylabel("Mean |logFC|")
    ax.legend(title="Genotype", fontsize=8, title_fontsize=8, loc="upper left")
    return pvals


# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=HERE)
    ap.add_argument("--name", default=None,
                    help="output basename; default fig_panels_F_L_<layout>")
    ap.add_argument("--first-letter", default="F")
    ap.add_argument("--layout", choices=["v1", "v2"], default="v2",
                    help="see the module docstring")
    args = ap.parse_args()
    name = args.name or f"fig_panels_F_L_{args.layout}"

    print("building Mall data from", os.path.basename(MALL_SCRIPT))
    m = run_prep(MALL_SCRIPT, MALL_PREP)
    print("building E14 data from", os.path.basename(RNA_SCRIPT))
    e = run_prep(RNA_SCRIPT, RNA_PREP)

    # Each layout lists its rows; a row is [(panel key, relative width), ...]
    # and a key of None is an empty spacer.  Letters follow reading order.
    layouts = {
        "v1": dict(size=(18, 17), heights=[1, 1, 1.05], rows=[
            [("oe_sh_scatter", 1), ("oe_violin", 1), ("sh_violin", 1)],
            [("pct_bar", 1), ("box", 2.3)],
            [("hh_scatter", 1.15), ("hh_bar", 1)]]),
        "v2": dict(size=(24, 11.5), heights=[1, 1], rows=[
            [("oe_sh_scatter", 1), ("hh_scatter", 1),
             ("oe_violin", 1), ("sh_violin", 1)],
            [("pct_bar", 1), ("box", 2.4), ("hh_bar", 1)]]),
    }
    lay = layouts[args.layout]
    fig = plt.figure(figsize=lay["size"])
    outer = fig.add_gridspec(len(lay["rows"]), 1, height_ratios=lay["heights"],
                             hspace=0.42)
    axes, order = {}, []
    for r, row in enumerate(lay["rows"]):
        sub = outer[r].subgridspec(1, len(row), width_ratios=[w for _, w in row],
                                   wspace=0.3)
        for c, (key, _) in enumerate(row):
            if key is not None:
                axes[key] = fig.add_subplot(sub[0, c])
                order.append(key)

    res = {
        "oe_sh_scatter": panel_E(axes["oe_sh_scatter"], m),
        "oe_violin":     panel_violin(axes["oe_violin"], m, "OE_log2FC", "OE"),
        "sh_violin":     panel_violin(axes["sh_violin"], m, "shRNA_log2FC", "shRNA"),
        "pct_bar":       panel_H(axes["pct_bar"], m),
        "box":           panel_I(axes["box"], m),
        "hh_scatter":    panel_J(axes["hh_scatter"], e),
        "hh_bar":        panel_K(axes["hh_bar"], e),
    }

    # square data area for the two diagonal scatters
    axes["oe_sh_scatter"].set_box_aspect(1)
    axes["hh_scatter"].set_box_aspect(1)

    # Panel letters a fixed 0.7 in left of each axes, so wide and narrow
    # panels line up the same way.
    fig.canvas.draw()
    fig_w = fig.get_size_inches()[0]
    start = ord(args.first_letter.upper())
    letters = {}
    for k, key in enumerate(order):
        letters[key] = chr(start + k)
        pos = axes[key].get_position()
        fig.text(pos.x0 - 0.7 / fig_w, pos.y1 + 0.012, letters[key],
                 fontsize=16, fontweight="bold", va="bottom", ha="left")

    os.makedirs(args.out, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.out, f"{name}.{ext}"),
                    dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(f"\nwrote {name}.png/.pdf -> {args.out}  (layout {args.layout})")
    r, p = res["oe_sh_scatter"]
    print(f"  {letters['oe_sh_scatter']}  OE vs shRNA      r = {r:.3f}, p = {p:.2e}  "
          f"(n = {len(m['plot_df'])})")
    r, p = res["hh_scatter"]
    print(f"  {letters['hh_scatter']}  Het vs Hom       r = {r:.3f}, p = {p:.2e}  "
          f"(n = {len(e['plot_df'])})")
    b, p = res["oe_violin"]
    print(f"  {letters['oe_violin']}  OE OLS beta      {b:.3f}, p = {p:.3g}")
    b, p = res["sh_violin"]
    print(f"  {letters['sh_violin']}  shRNA OLS beta   {b:.3f}, p = {p:.3g}")
    print(f"  {letters['pct_bar']}  % act / rep      {m['perc_act']} / {m['perc_rep']}")
    print(f"  {letters['hh_bar']}  Wilcoxon paired  " + ", ".join(
        f"{k} p = {v:.2g}" for k, v in res["hh_bar"].items()))


if __name__ == "__main__":
    main()
