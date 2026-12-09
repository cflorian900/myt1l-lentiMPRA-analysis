"""Figure 1 as a single vector figure at print size (<= 6.5 x 8 in), panels A-L.

The panels are drawn directly by the two row scripts' own panel functions:

    A-E  make_combined_row.py  (halfsite_analysis, results_600bp, 601 bp window)
    F-L  make_panels_F_L.py

Layout (print size, shared style from ../../fig_style.py):
    row 1   A enrichment   B P(bound)   C log-odds
    row 2   D peak-score histogram   E ECDF   F OE vs shRNA   G Het vs Hom
    row 3   H OE violins   I shRNA violins   J % activated / repressed
    row 4   K |logFC| by motif bin (wide)   L mean |logFC| Het vs Hom

make_plots.py (imported by make_combined_row) sets global rcParams on import;
those are discarded and every panel is drawn with the shared style instead.
Fonts are then reset by role (fig_style.normalize_fonts).

Run with the TDM env (PYTHONIOENCODING=utf-8 avoids a crash on a print in
the RNA-seq script):
    python make_figure1.py [--out DIR] [--name figure1]
"""
import argparse
import os
import sys

import matplotlib as mpl
import matplotlib
mpl.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))          # all_posthoc_and_plotting
HALFSITE = os.path.join(ROOT, "CUTNRUN", "halfsite_analysis")
sys.path[:0] = [HERE, HALFSITE, ROOT]

with mpl.rc_context():                     # discard make_plots' import-time rcParams
    import make_combined_row as AE
import make_panels_F_L as FL
import fig_style as fs

WINDOW = 601
FIG_H = 7.75


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=HERE)
    ap.add_argument("--name", default="figure1")
    args = ap.parse_args()

    print("building Mall data");  m = FL.run_prep(FL.MALL_SCRIPT, FL.MALL_PREP)
    print("building E14 data");   e = FL.run_prep(FL.RNA_SCRIPT, FL.RNA_PREP)
    mpl.use("Agg")

    with fs.style():
        fig = plt.figure(figsize=(fs.MAX_W, FIG_H))
        outer = fig.add_gridspec(4, 1, height_ratios=[1, 1, 1, 1.05], hspace=0.62,
                                 left=0.075, right=0.995, bottom=0.055, top=0.975)
        r1 = outer[0].subgridspec(1, 3, wspace=0.45)
        r2 = outer[1].subgridspec(1, 4, wspace=0.55)
        r3 = outer[2].subgridspec(1, 3, wspace=0.45)
        r4 = outer[3].subgridspec(1, 2, width_ratios=[2.1, 1], wspace=0.3)
        ax = {}
        for k, s in zip("ABC", (r1[0, 0], r1[0, 1], r1[0, 2])):
            ax[k] = fig.add_subplot(s)
        for k, s in zip("DEFG", (r2[0, 0], r2[0, 1], r2[0, 2], r2[0, 3])):
            ax[k] = fig.add_subplot(s)
        for k, s in zip("HIJ", (r3[0, 0], r3[0, 1], r3[0, 2])):
            ax[k] = fig.add_subplot(s)
        ax["K"] = fig.add_subplot(r4[0, 0])
        ax["L"] = fig.add_subplot(r4[0, 1])

        res = os.path.join(HALFSITE, "results_600bp")
        # A-E: motif present / absent is not a direction, so it gets its own colour
        # pair (fs.MOTIF / fs.NO_MOTIF) instead of make_plots' blue / red
        AE.C_POS, AE.C_HL = fs.MOTIF, fs.NO_MOTIF
        AE.panel_enrichment(ax["A"], res, WINDOW)
        AE.panels_occupancy(ax["B"], ax["C"], res, WINDOW)
        AE.panels_score_by_motif(ax["D"], ax["E"], res)
        FL.panel_E(ax["F"], m)
        FL.panel_J(ax["G"], e)
        FL.panel_violin(ax["H"], m, "OE_log2FC", "OE")
        FL.panel_violin(ax["I"], m, "shRNA_log2FC", "shRNA")
        FL.panel_H(ax["J"], m)
        FL.panel_I(ax["K"], m)
        FL.panel_K(ax["L"], e)
        for p in ax["A"].patches:                        # enrichment of motif-site counts
            p.set_facecolor(fs.MOTIF)
        for k in "BC":                                   # model fit: black dashed line
            for ln in ax[k].lines:
                if ln.get_marker() in ("None", None, "") and ln.get_color() == fs.NO_MOTIF:
                    ln.set_color("black"); ln.set_linestyle("--"); ln.set_linewidth(1.0)
        ax["F"].set_box_aspect(1)
        ax["G"].set_box_aspect(1)

        # print-size fixes: wrap long labels, shrink marks drawn for a 24 in canvas
        for k in "ABC":
            ax[k].set_xlabel(f"canonical AAGTT sites\nper {WINDOW} bp window")
        ax["C"].set_ylabel("empirical log-odds\nof binding")
        ax["A"].set_ylabel("enrichment\n(bound / background)")
        ax["J"].set_ylabel("% activated or repressed")
        for k in "FG":
            for coll in ax[k].collections:
                coll.set_sizes([4])
        for k in "HI":
            for ln in ax[k].lines:
                if ln.get_marker() == "o":
                    ln.set_markersize(2.5); ln.set_linewidth(1.0)
                elif ln.get_linestyle() == "--":
                    ln.set_linewidth(0.8)

        # A: bound/background counts vertical above the bars
        for t in ax["A"].texts:
            t.set_rotation(90); t.set_va("bottom")
        lo, hi = ax["A"].get_ylim(); ax["A"].set_ylim(lo, hi * 1.3)
        # B: n= labels vertical above the points (headroom above P = 1)
        for t in ax["B"].texts:
            t.set_rotation(90); t.set_va("bottom"); t.xyann = (0, 7)
        ax["B"].set_ylim(0, 1.32)
        ax["B"].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax["B"].spines["left"].set_bounds(0, 1.0)
        # D / E: the test result moves from a blank legend entry to a text line,
        # so the legends stay narrow
        for k, loc in (("D", "upper right"), ("E", "lower right")):
            h, lab = ax[k].get_legend_handles_labels()
            stat = [l for l in lab if l.startswith(("Mann", "KS"))][0]
            keep = [i for i, l in enumerate(lab) if l != stat]
            lab = [lab[i].replace(" (n=", "\n(n=") for i in keep]
            ax[k].legend([h[i] for i in keep], lab, loc=loc, handlelength=1.0)
            stat = stat.replace("Mann-Whitney ", "Mann-Whitney\n")
            if k == "D":
                ax[k].text(0.98, 0.5, stat, transform=ax[k].transAxes, ha="right", va="top")
            else:                                   # right of the curves, above the legend
                ax[k].text(0.98, 0.45, stat.replace("KS ", ""), transform=ax[k].transAxes,
                           ha="right", va="center")
        lo, hi = ax["D"].get_ylim(); ax["D"].set_ylim(lo, hi * 1.1)
        # F / G: short legend labels, in the corner the points leave empty
        for k, loc in (("F", "lower left"), ("G", "lower right")):
            leg = ax[k].get_legend()
            h = leg.legend_handles
            lab = [t.get_text().split(" (")[0] for t in leg.get_texts()]
            ax[k].legend(h, lab, loc=loc, handlelength=1.0, frameon=True,
                         framealpha=0.85, edgecolor="none")
        # H / I: violins in the motif colour (x = motif count); OLS key by the y axis
        from matplotlib.collections import PolyCollection
        for k in "HI":
            for c in ax[k].collections:
                if isinstance(c, PolyCollection):
                    c.set_facecolor((*matplotlib.colors.to_rgb(fs.MOTIF), 0.35))
                    c.set_edgecolor(fs.MOTIF)
            for ln in list(ax[k].lines):                  # median-logFC line: OLS fit only
                if ln.get_label() == "Median logFC":
                    ln.remove()
            h, lab = ax[k].get_legend_handles_labels()
            lab = [l.replace(", p=", ",\np=", 1) for l in lab]   # two short lines
            # y range unchanged; the one-line key goes in the corner the tall tails leave
            # free (H: right, the 0-1 motif tails are tallest; I: left, the 3-motif tail is)
            ax[k].legend(h, lab, loc="upper right" if k == "H" else "upper left",
                         borderaxespad=0.1, handlelength=1.4)
        # K: ANOVA box moved left, clear of the last whisker; boxes in the exact
        # activated / repressed colours (seaborn desaturates box faces by default)
        for t in ax["K"].texts:
            if t.get_text().startswith("One-way ANOVA"):
                t.set_position((0.83, 0.98))
        import colorsys
        _hue = lambda c: colorsys.rgb_to_hls(*matplotlib.colors.to_rgb(c))[0]
        legK = ax["K"].get_legend()
        for p in list(ax["K"].patches) + (list(legK.get_patches()) if legK else []):
            fc = p.get_facecolor()
            if fs._is_direction(fc, tol=0.05):
                d = lambda a, b: min(abs(a - b), 1 - abs(a - b))   # circular hue distance
                tgt = fs.ACT if d(_hue(fc), _hue(fs.ACT)) < d(_hue(fc), _hue(fs.REP)) else fs.REP
                p.set_facecolor(tgt)
        # L: Het / Hom bars in the direction colours; Het (one Myt1l copy lost) shaded,
        # Hom full, as WT / G527R elsewhere
        from matplotlib.legend_handler import HandlerTuple
        from matplotlib.patches import Patch
        bars = sorted([p for p in ax["L"].patches if p.get_height() > 1e-6],
                      key=lambda p: p.get_x())
        mid = {}
        for p in bars:
            xc = p.get_x() + p.get_width() / 2
            col = fs.ACT if xc < 0.5 else fs.REP
            first = round(xc) not in mid
            mid.setdefault(round(xc), p)
            p.set_facecolor((*matplotlib.colors.to_rgb(col), fs.G527R_ALPHA if first else 1.0))
            p.set_edgecolor(col)
        het = (Patch(fc=(*matplotlib.colors.to_rgb(fs.ACT), fs.G527R_ALPHA), ec=fs.ACT),
               Patch(fc=(*matplotlib.colors.to_rgb(fs.REP), fs.G527R_ALPHA), ec=fs.REP))
        hom = (Patch(fc=fs.ACT, ec=fs.ACT), Patch(fc=fs.REP, ec=fs.REP))
        ax["L"].legend([het, hom], ["Het", "Hom"], handler_map={tuple: HandlerTuple(ndivide=None)},
                       title="Genotype", loc="upper left", handlelength=2.2)
        # J: legend above the bars
        h, lab = ax["J"].get_legend_handles_labels()
        ax["J"].legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
                       handlelength=1.0)

        fs.normalize_fonts(fig)
        fs.panel_letters(fig, [ax[k] for k in "ABCDEFGHIJKL"])
        fs.save(fig, args.out, args.name)
        plt.close(fig)


if __name__ == "__main__":
    main()
