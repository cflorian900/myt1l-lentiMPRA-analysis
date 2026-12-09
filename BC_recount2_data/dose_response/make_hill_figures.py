"""Hill-fitting summary figures without refitting.

dose_response_FAST_new_shorter.py is a cell script: run top to bottom it refits
every element.  This driver runs only its imports, constants and function /
class definitions (no fitting, no plotting cells), reloads the exported fits
from dose_response_results_noRFP/, and draws the two summary figures with the
script's own plot_hill_summary_figure / plot_hill_summary_figure_wide:

    hill_fitting_summary_figure.{png,pdf}      print size (<= 6.5 x 8 in), ../fig_style.py

--legacy redraws the original large-canvas versions instead (plus the 16-panel
hill_fitting_summary_figure_wide), with the script's own styling.

Run with the TDM env:
    python make_hill_figures.py [--out DIR] [--legacy]
"""
import argparse
import ast
import os

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtrans
from matplotlib.patches import Patch
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "dose_response_FAST_new_shorter.py")
ROOT = os.path.dirname(HERE)                             # all_posthoc_and_plotting
NAMING = os.path.join(ROOT) #, "update_naming")
sys.path.insert(0, ROOT)
import fig_style as fs                                  # noqa: E402

# top-level statement types that only define things
_DEFS = (ast.FunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)
# module constants the definitions use (RESPONSIVE_CSVS is a default argument)
_CONSTS = {"RESPONSIVE_CSVS", "NATIVE_REFERENCE_CSV", "_NATIVE_CACHE", "_PARAM_META",
           "_COLLAPSED_META", "_GENO_COLORS", "_VIOLIN_KW", "_PADJUST",
           "_PADJUST_LABEL", "_DIR_COLORS", "_DIR_LABEL"}


def _keep(node):
    if isinstance(node, _DEFS):
        return True
    if node.lineno < 170:                       # imports, chdir, tier selection
        return True
    if isinstance(node, ast.Assign):
        names = {t.id for t in node.targets if isinstance(t, ast.Name)}
        return bool(names) and names <= _CONSTS
    return False


def load_namespace():
    with open(SCRIPT, encoding="utf-8") as fh:
        src = fh.read()
    tree = ast.parse(src)
    body = [n for n in tree.body if _keep(n)]
    ns = {"__name__": "hill", "__file__": SCRIPT}
    cwd = os.getcwd()
    try:
        exec(compile(ast.Module(body=body, type_ignores=[]), SCRIPT, "exec"), ns)
    finally:
        os.chdir(cwd)
    matplotlib.use("Agg")
    return ns


def _label_class_boxes(axes):
    """G-I: name each box under the axis (class, genotype, n) instead of a
    four-entry legend that has no free corner at print size."""
    import matplotlib.transforms as mtrans
    for ax in axes:
        leg = ax.get_legend()
        names = [t.get_text() for t in leg.get_texts()] if leg else []
        nums = sorted([t for t in ax.texts if t.get_text().strip().isdigit()],
                      key=lambda t: t.get_position()[0])
        if leg is None:
            # legend is drawn on one panel only; reuse the first panel's order
            names = _label_class_boxes.names
        else:
            _label_class_boxes.names = names
            leg.remove()
        tr = mtrans.blended_transform_factory(ax.transData, ax.transAxes)
        for t, nm in zip(nums, names):
            cls, geno = [s.strip() for s in nm.split(",")]
            cls = {"Activator": "Act.", "Repressor": "Rep."}.get(cls, cls)
            ax.text(t.get_position()[0], -0.03, f"{cls}\n{geno}\nn={t.get_text()}",
                    transform=tr, ha="center", va="top", color=t.get_color(),
                    linespacing=1.0)
            t.remove()
        ax.set_xticks([])
        ax.set_xlabel("")


_label_class_boxes.names = ["Activator, WT", "Activator, G527R",
                            "Repressor, WT", "Repressor, G527R"]


def _compact_motif_panels(axes):
    """J-M: the stats box moves into a left title; the up / down legend is
    dropped (activator / repressor colours are keyed under G-I).

    Box contents (from plotUpVsDownParams_multi): the OLS motif-count trend per
    direction, and -- on the panels drawn with bin_tests (WT, as in the wide
    figure) -- the two-way ANOVA (parameter ~ direction x motif bin): direction
    main effect and direction x motif interaction."""
    import re
    for ax in axes:
        geno = ax.get_title().split("\n")[-1].split()[0]
        box = [t for t in ax.texts if "Linear trend" in t.get_text()]
        txt = box[0].get_text() if box else ""
        ps = re.findall(r"p\s*=\s*([0-9.eE+-]+|nan)", txt)
        for t in box:
            t.remove()
        ax.set_title("")
        lines = [geno]
        if len(ps) >= 2:
            lines.append(f"OLS trend p: activator {float(ps[0]):.2g}, "
                         f"repressor {float(ps[1]):.2g}")
        if "2-way" in txt and len(ps) >= 4:
            lines.append(f"2-way ANOVA p: direction {float(ps[2]):.2g}, "
                         f"direction × motif {float(ps[3]):.2g}")
        ax.set_title("\n".join(lines), loc="left")
        # per-bin bracket labels: '<stars>\np=..' -> one line 'p=.. <stars>', 'n/a'
        for t in ax.texts:
            s = t.get_text()
            if s.startswith("n/a"):
                t.set_text("n/a")
            elif "\np=" in s:
                stars, p = s.split("\n", 1)
                t.set_text(f"{p} {stars}")
        lo, hi = ax.get_ylim()           # same headroom on every panel (shared y)
        ax.set_ylim(lo, hi + 0.1 * (hi - lo))
        for t in ax.texts:           # n= labels: seaborn-relative 'x-small' -> shared size
            if t.get_text().startswith("n="):
                t.set_fontsize(fs.ANNOT)
        if ax.get_legend():
            ax.get_legend().remove()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=HERE)
    ap.add_argument("--legacy", action="store_true",
                    help="the original 20 x 32 / 36 x 21 in figures, script styling")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    ns = load_namespace()
    fitted = ns["load_fitted_params_from_export"](
        os.path.join(HERE, "dose_response_results_noRFP"))
    # same exclusion list as the script (open chromatin + MYT1L-bound, no motif)
    excl = []
    for f in ("openChrom_v3.txt", "unperturbed_noMotif.txt"):
        excl += [x[1:] for x in pd.read_csv(os.path.join(NAMING, f), header=None)[0]]
    pud = {g: ns["_build_paramsUpDown"](fitted[g], r_squared_threshold=0.3,
                                        excluded_prefixes=excl)
           for g in ("WT", "G527R")}

    if args.legacy:
        for fn, name in (("plot_hill_summary_figure", "hill_fitting_summary_figure"),
                         ("plot_hill_summary_figure_wide", "hill_fitting_summary_figure_wide")):
            fig, _ = ns[fn](fitted, pud, genotype_wt="WT", genotype_mut="G527R",
                            r_squared_threshold=0.3,
                            save_path=os.path.join(args.out, f"{name}.png"))
            fig.savefig(os.path.join(args.out, f"{name}.pdf"), bbox_inches="tight")
            plt.close(fig)
            print("wrote", name)
        return

    # ---- print size, shared style ----------------------------------------
    # the plot functions call sns.set_theme(style='whitegrid'), which would
    # replace the shared rcParams; and their swarm markers are sized for a
    # 20 in canvas
    ns["sns"].set_theme = lambda *a, **k: None
    _swarm = ns["_swarm_size"]
    ns["_swarm_size"] = lambda *a, **k: max(0.8, 0.4 * _swarm(*a, **k))
    # J-M as in the wide figure: per-bin activator vs repressor brackets
    # (Mann-Whitney, BH across bins) and the two-way ANOVA on the WT panels
    _updown = ns["plotUpVsDownParams_multi"]
    ns["plotUpVsDownParams_multi"] = lambda *a, **k: _updown(*a, **{**k, "bin_tests": ["WT"]})
    with fs.style():
        fig, _ = ns["plot_hill_summary_figure"](
            fitted, pud, genotype_wt="WT", genotype_mut="G527R",
            r_squared_threshold=0.3, figsize=(fs.MAX_W, fs.MAX_H - 0.1),
            save_path=None)
        fig.get_layout_engine().set(w_pad=0.04, h_pad=0.06, hspace=0.05, wspace=0.05)
        axes = [a for a in fig.get_axes() if a.get_label() != "<colorbar>"]
        for ax in axes:          # the script's own letters (annotations) -> shared helper
            for t in list(ax.texts):
                if len(t.get_text()) == 1 and t.get_text().isupper() \
                        and t.get_fontweight() == "bold":
                    t.remove()
        from matplotlib.collections import PolyCollection
        for ax in axes[:1] + axes[3:6]:      # A, D-F: the same light genotype fills,
            polys = [c for c in ax.collections if isinstance(c, PolyCollection)]
            for c, col in zip(polys, (fs.WT_LIGHT, fs.G527R_LIGHT)):  # opaque, so the
                c.set_alpha(None)                                      # points stay visible
                c.set_facecolor(col)
        fs.thin_marks(fig)
        for t in axes[0].texts:      # A: threshold label to the right edge, above the line
            if t.get_text().strip().startswith("filter"):
                t.set_transform(mtrans.blended_transform_factory(axes[0].transAxes,
                                                                 axes[0].transData))
                t.set_position((1.0, t.get_position()[1]))
                t.set_ha("right"); t.set_va("bottom")
        _label_class_boxes(axes[6:9])
        _compact_motif_panels(axes[9:13])
        # G527R is shaded only where it shares a panel with WT: G-I draw it at
        # alpha 0.40 (= fs.G527R_ALPHA); K / M show G527R alone, so full colour
        fs.normalize_fonts(fig)
        fig.canvas.draw()
        fig.set_layout_engine("none")       # freeze the layout before adding letters
        fs.panel_letters(fig, axes)
        fs.save(fig, args.out, "hill_fitting_summary_figure")
        plt.close(fig)

        # ---- E_delta by motif count (A WT, B G527R), as summary J-M -------------
        # Same elements as the summary figure (R2 >= 0.3, controls excluded).
        # plotUpVsDownParams_multi() drops E_delta < 0.25 when param == 'e_delta';
        # the copy under another column name keeps every element, as in summary F / I.
        pud_ed = {g: d.assign(e_delta_all=d["e_delta"]) for g, d in pud.items()}
        fig2, ax2 = plt.subplots(1, 2, figsize=(fs.MAX_W, 2.9), sharey=True,
                                 gridspec_kw=dict(wspace=0.12, left=0.09, right=0.99,
                                                  top=0.74, bottom=0.17))
        ns["plotUpVsDownParams_multi"]("e_delta_all", pud_ed, kind="box", axes=list(ax2))
        fs.thin_marks(fig2)
        _compact_motif_panels(list(ax2))
        for a in ax2:
            a.set_ylabel(r"Response magnitude (E$_\Delta$)")
            a.set_xlabel("Number of intact motifs")
        ax2[1].set_ylabel("")
        fig2.legend(handles=[Patch(color=fs.ACT), Patch(color=fs.REP)],
                    labels=["Activator", "Repressor"], loc="upper right", ncol=2,
                    frameon=False, bbox_to_anchor=(0.99, 1.0))
        fs.normalize_fonts(fig2)
        fs.panel_letters(fig2, [ax2[0]], letters="A")
        fs.panel_letters(fig2, [ax2[1]], letters="B", dx=0.2)   # B: no y labels
        fs.save(fig2, args.out, "hill_edelta_by_motif_count")
        plt.close(fig2)


if __name__ == "__main__":
    main()
