"""Q3 at MYT1L bin 5: the 4-panel Q3 v3 figure for the change No MYT1L -> MYT1L bin 5
(data from ../q3_bin5_per_element_test.py; drawn with make_q3_panels_v3's panel functions,
so the layout matches Q3_direction_per_element_v3_4panel exactly).  Q3 figures and
scripts are unchanged.

  A / C   mean change (MYT1L bin 5 - no MYT1L) of the elements called repressed / activated
          (WT / G527R), family-bootstrap 95% CI; brackets RIS vs RLS among repressed calls
  B / D   share of elements called repressed / not significant / activated;
          brackets RIS vs RLS share called repressed

Writes nonresponsive_step/figures/Q3_direction_per_element_bin5_4panel.{pdf,png}.

Run with the TDM env:
    python make_q3_panels_bin5.py
"""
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
sys.path[:0] = [STEP_DIR, ROOT, HERE]
import fig_style as fs                                   # noqa: E402
import q3_bin5_per_element_test as b5                    # noqa: E402
import make_q3_panels_v3 as p3                           # noqa: E402

NAME = "Q3_direction_per_element_bin5_4panel"


def main():
    m = load_module(tempfile.mkdtemp(prefix="q3bin5_fig_"))
    P = m.prepare()
    t, rows, tests, _ = b5.run(m, P)
    rng = np.random.default_rng(b5.SEED + 1)
    with fs.style():
        fig = plt.figure(figsize=(fs.MAX_W, 6.3))
        gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], hspace=0.42, wspace=0.12,
                              left=0.3, right=0.89, top=0.92, bottom=0.08)
        axes = np.array([[fig.add_subplot(gs[r, c]) for c in range(2)] for r in range(2)])
        for r, g in enumerate(m.GENOTYPES):
            rg = rows[(rows.genotype == g) & rows.group.isin(m.RESP)].reset_index(drop=True)
            p3.draw_effect(axes[r, 0], m, t[t.genotype == g], rg, rng)
            p3.draw(axes[r, 1], m, rg, tests[tests.genotype == g], show_labels=False)
            axes[r, 0].set_title(g, loc="left")
            axes[r, 0].set_xlabel("Change (log$_2$)\nMYT1L bin 5 − no MYT1L")
        fig.legend(handles=[Patch(color=c) for c in p3.COLS.values()],
                   labels=["Repressed (q < 0.05)", "Not significant", "Activated (q < 0.05)"],
                   loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.6, 1.0))
        fs.thin_marks(fig)
        fs.normalize_fonts(fig)
        fs.panel_letters(fig, list(axes.flat), letters="ABCD")
        fs.save(fig, os.path.join(STEP_DIR, "nonresponsive_step", "figures"), NAME)
        plt.close(fig)


if __name__ == "__main__":
    main()
