"""Two-panel figure: myt1l_expression_by_type_per_condition for WT (A, top) and G527R (B,
bottom), each the 2 x 4 grid of sorted conditions drawn by its own
WT/ or G527R/rfp_bin_step_analysis.py make_condition_panels() (same formatting, own data).

Each script's figure call is redirected into one subfigure of a shared figure, so the
panels, statistics and styling are exactly those of the stand-alone plots.

Writes myt1l_expression_by_type_per_condition_WT_G527R.{pdf,png} in this folder.

Run with the TDM env:
    python make_combined_WT_G527R.py
"""
import importlib.util
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = "myt1l_expression_by_type_per_condition_WT_G527R"


class _FigProxy:
    """Stands in for the stand-alone figure: layout and saving are no-ops."""
    def tight_layout(self, *a, **k): pass
    def savefig(self, *a, **k): pass


def _load(genotype):
    path = os.path.join(HERE, genotype, "rfp_bin_step_analysis.py")
    spec = importlib.util.spec_from_file_location(f"rfp_bin_step_{genotype}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    fig = plt.figure(figsize=(25.0, 31.0))
    subs = fig.subfigures(2, 1, hspace=0.03)
    for sub, g, letter in zip(subs, ("WT", "G527R"), "AB"):
        m = _load(g)
        groups = m.load()
        real_subplots = m.plt.subplots
        # make_condition_panels() calls plt.subplots(2, 4, ...): hand it this subfigure
        m.plt.subplots = lambda *a, _s=sub, **k: (
            _FigProxy(), _s.subplots(*a, **{kk: v for kk, v in k.items() if kk != "figsize"}))
        real_close = m.plt.close
        m.plt.close = lambda *a, **k: None
        try:
            m.make_condition_panels(groups, fname="unused.pdf")
        finally:
            m.plt.subplots, m.plt.close = real_subplots, real_close
        sub.subplots_adjust(left=0.06, right=0.99, top=0.93, bottom=0.1, wspace=0.12,
                            hspace=0.35)
        sub.text(0.005, 0.985, letter, fontsize=26, fontweight="bold", va="top", ha="left")
        sub.text(0.03, 0.985, g, fontsize=22, fontweight="bold", va="top", ha="left")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"{NAME}.{ext}"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", NAME)


if __name__ == "__main__":
    main()
