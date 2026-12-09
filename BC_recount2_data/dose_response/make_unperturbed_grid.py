"""unperturbed_grid at print size, in the shared manuscript style (../fig_style.py).

Recount2 version (BC_recount2_data/dose_response), copied 2026-12-09 from
all_posthoc_and_plotting/dose_response/make_unperturbed_grid.py, which read the
older newBC / plusLib1cal tables.  Only the input paths changed.

Redraws dose_response_FAST_new_shorter.py's plot_unperturbed_shared_grid figure
(the native / unperturbed elements fitted in both WT and G527R; 11 in the
recount2 data, laid out 4 x 3) without
refitting: the fits come from dose_response_results_noRFP/ (as in
make_hill_figures.py) and the per-bin points from the same noRFP expression
tables, with MYT1L concentration RFP-background-subtracted as in the script.

Layout: 4 columns; each block is the curve with its parameter table
(EC50, Hill n, amplitude, R^2 per genotype, and G527R - WT) underneath, so the
grid fits 6.5 x 8 in.  Genotype colours: fs.WT / fs.G527R (as in the Hill
summary figure).  The script's own large-canvas version is kept in
_prestyle/unperturbed_grid.{png,pdf}.

Run with the TDM env:
    python make_unperturbed_grid.py [--out DIR]
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                             # BC_recount2_data
NAMING = os.path.join(os.path.dirname(ROOT), "update_naming")   # all_posthoc_and_plotting/update_naming
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import fig_style as fs                                   # noqa: E402
sys.path.insert(0, NAMING)
from gene_labels import gene_label                       # noqa: E402
from make_hill_figures import load_namespace             # noqa: E402

# Recount2 inputs -- the same files dose_response_FAST_new_shorter.py main() fitted
# to produce dose_response_results_noRFP/ (all in this folder).
FLUOR = os.path.join(HERE, "protein_concentrations_for_dose_response_raw_allGenotypes.csv")
EXPR = {g: os.path.join(HERE, f"{g}_Lib2_v9_responsiveFamilies_p0.1_noRFP.csv")
        for g in ("WT", "G527R")}
# full (unfiltered) Library 2 table: defines the native / unperturbed elements
# (same file as the script's NATIVE_REFERENCE_CSV)
NATIVE_REF = os.path.join(HERE, "WT_Lib2_recount2.csv")

XLABEL = "[MYT1L] (MYT1L/β-actin, RFP-subtracted; log scale)"
YLABEL = "Expression (log$_2$(RNA/DNA))"


def _restyle_curve(ax):
    """Print-size marks: thin error bars, small open markers, 1 pt fits."""
    for cont in ax.containers:                       # errorbar containers
        data_line, caps, bars = cont.lines
        data_line.set_markersize(2.6)
        data_line.set_markeredgewidth(0.6)
        for c in caps:
            c.set_markersize(1.6)
            c.set_markeredgewidth(0.6)
        for b in bars:
            b.set_linewidth(0.6)
    for ln in ax.get_lines():
        if ln.get_linestyle() == "-" and ln.get_marker() in ("None", None, ""):
            ln.set_linewidth(1.0)                    # fitted curves
        elif ln.get_linestyle() == "--":
            ln.set_linewidth(0.6)                    # EC50 lines
    ax.grid(False)


def _metrics_table(ax, p_wt, p_mut):
    """The script's parameter table (_render_metrics_panel: EC50, Hill n, signed
    amplitude E_max - E_basal, R^2; G527R - WT delta), with the row labels as an
    ordinary first column so the widths fit a 1.4 in block.  The table runs a
    little left of the axis, under the curve's y tick labels."""
    ax.axis("off")
    rows = [("EC50", p_wt.ec50, p_mut.ec50, True),
            ("Hill n", p_wt.hill_coef, p_mut.hill_coef, True),
            ("Amplitude", p_wt.e_max - p_wt.e_basal, p_mut.e_max - p_mut.e_basal, True),
            ("R²", p_wt.r_squared, p_mut.r_squared, False)]
    text = [[lab, f"{w:.2f}", f"{m:.2f}", f"{m - w:+.2f}" if d else ""]
            for lab, w, m, d in rows]
    tbl = ax.table(cellText=text, colLabels=["", "WT", "G527R", "Δ"],
                   colWidths=[1.25, 0.95, 1.05, 1.05], cellLoc="right",
                   bbox=[-0.2, 0.0, 1.22, 1.0])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(fs.ANNOT)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("0.82")
        cell.set_linewidth(0.4)
        cell.PAD = 0.05
        t = cell.get_text()
        if r == 0:
            cell.set_facecolor("0.94")
            t.set_fontweight("bold")
            t.set_color({1: fs.WT, 2: fs.G527R}.get(c, "black"))
        elif c == 0:
            cell.set_facecolor("0.98")
            t.set_ha("left")
            cell._loc = "left"
        elif c == 3:
            t.set_color("0.25")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=HERE)
    args = ap.parse_args()

    ns = load_namespace()
    ns["NATIVE_REFERENCE_CSV"] = NATIVE_REF
    ns["_DELTA"] = "Δ"                 # module constant the table header uses
    fitted = ns["load_fitted_params_from_export"](
        os.path.join(HERE, "dose_response_results_noRFP"))

    analyzer = ns["DoseResponseAnalyzer"](
        fluorescence_data_path=FLUOR, expression_data_paths=EXPR,
        min_replicates=2, fit_method="hill",
        use_robust_fitting=ns.get("USE_ROBUST_DEFAULT", True),
        concentration_source="myt1l_raw", fit_in_log=True)
    ns["_patch_analyzer"](analyzer)
    ns["normalize_concentrations_to_rfp"](analyzer)
    ns["analyzer"] = analyzer          # the plot functions read the module global

    ids = ns["unperturbed_shared_elements"]("WT", "G527R", fitted)
    # titles: gene name (update_naming/gene_labels.py, strict so an unmapped
    # locus fails loudly) + motif positions; panels in gene-name order
    genes = {e: gene_label(e, strict=True) for e in ids}
    ids = sorted(ids, key=lambda e: genes[e].lower())
    n_col = 4
    n_row = -(-len(ids) // n_col)

    with fs.style():
        fig = plt.figure(figsize=(fs.MAX_W, fs.MAX_H - 0.15))
        outer = fig.add_gridspec(n_row, n_col, left=0.085, right=0.988,
                                 top=0.925, bottom=0.055, wspace=0.38, hspace=0.36)
        curve_axes = []
        for i, eid in enumerate(ids):
            r, c = divmod(i, n_col)
            inner = outer[r, c].subgridspec(2, 1, height_ratios=[1.75, 1], hspace=0.42)
            ax = fig.add_subplot(inner[0])
            ax_tbl = fig.add_subplot(inner[1])
            motifs = eid.partition(";")[2]
            ns["plot_hill_errorbar_comparison"](
                eid, genotype_wt="WT", genotype_mut="G527R", params_by_geno=fitted,
                error="sem", ax=ax, metrics_ax=None, annotate_params=False,
                color_wt=fs.WT, color_mut=fs.G527R,
                title=f"{genes[eid]} {motifs.replace('_', ', ')}", legend=False, log_x=True)
            _restyle_curve(ax)
            ax.set_xlabel("")
            ax.set_ylabel("")

            _metrics_table(ax_tbl, fitted["WT"][eid], fitted["G527R"][eid])
            curve_axes.append(ax)

        # one shared x / y label for the whole grid
        fig.supxlabel(XLABEL, y=0.025, fontsize=fs.LABEL)
        fig.supylabel(YLABEL, x=0.008, fontsize=fs.LABEL)

        handles = [
            Line2D([], [], color=fs.WT, marker="o", mfc="white", ms=2.6, mew=0.6,
                   lw=1.0, label="WT"),
            Line2D([], [], color=fs.G527R, marker="o", mfc="white", ms=2.6, mew=0.6,
                   lw=1.0, label="G527R"),
            Line2D([], [], color="0.4", ls="--", lw=0.6, label="EC$_{50}$"),
        ]
        fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
                   bbox_to_anchor=(0.5, 1.0),
                   title="points: per-bin replicate mean ± SEM;  lines: fitted dose-response")
        fs.normalize_fonts(fig)
        fs.save(fig, args.out, "unperturbed_grid")
        plt.close(fig)


if __name__ == "__main__":
    main()
