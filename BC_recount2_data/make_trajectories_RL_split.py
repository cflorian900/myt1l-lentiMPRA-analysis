"""Figure 5a B / H variant (not in the main figure): condition trajectories with the
Responsive late (RLS) group split by reproducible step direction.

    RIS              all Responsive immediate elements (as in Figure 5a B / H)
    RLS repressed    RLS elements called Repressed by the replicate-half agreement rule
    RLS activated    RLS elements called Activated (same RLS colour, shaded)
    Shuffled        shuffled controls
RLS elements whose replicate halves disagree (Ambiguous) are left out and counted in the
panel title.  Direction calls are those of Figure 5a C / I (agreement() in
../rfp_step_responsive_vs_nonresponsive.py); means and 95% family-bootstrap bands use the
same cluster_boot_mean() as panel B.  Note the split is made on the step itself, so the
RLS activated / repressed separation at MYT1L bin 1 is by construction; the later bins
are the informative part.

Writes fig_step_trajectories_RLS_split.{png,pdf} next to this script (<= 6.5 x 8 in,
shared style of ../../fig_style.py).

Run with the TDM env:
    python make_trajectories_RLS_split.py [--out DIR]
"""
import argparse
import os
import sys
import tempfile

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from make_step_panels import HERE, load_module

ROOT = os.path.dirname(os.path.dirname(HERE))           # all_posthoc_and_plotting
sys.path.insert(0, ROOT)
import fig_style as fs                                   # noqa: E402


def build(out, name):
    m = load_module(tempfile.mkdtemp(prefix="traj_split_"))
    P = m.prepare()
    tabs, shufs = P["tabs"], P["shufs"]
    x = np.arange(len(m.CONDS))
    styles = [("RIS", fs.RIS, 1.0, "-"), ("RLS repressed", fs.RLS, 1.0, "-"),
              ("RLS activated", fs.RLS, fs.G527R_ALPHA, "-"), ("Shuffled", fs.SHUF, 1.0, "--")]
    names = {"RIS": "Responsive immediate (RIS)", "RLS repressed": "RLS, repressed",
             "RLS activated": "RLS, activated", "Shuffled": "Shuffled controls"}

    with fs.style():
        fig, axes = plt.subplots(1, 2, figsize=(fs.MAX_W, 3.1),
                                 gridspec_kw=dict(wspace=0.3, left=0.1, right=0.99,
                                                  top=0.74, bottom=0.2))
        for ax, g in zip(axes, m.GENOTYPES):
            d = m._q1_frame(tabs, shufs, g)
            rl = m.agreement(d[d.q1_group == "RLS"])
            subs = {"RIS": d[d.q1_group == "RIS"],
                    "RLS repressed": rl[rl.agree == "Repressed"],
                    "RLS activated": rl[rl.agree == "Activated"],
                    "Shuffled": d[d.q1_group == "Shuffled"]}
            for lab, col, a, ls in styles:
                sub = subs[lab]
                mm = np.array([m.cluster_boot_mean(sub, f"cm_{k}") for k in m.CONDS])
                ax.plot(x, mm[:, 0], marker="o", ms=2.5, lw=1.2, ls=ls,
                        color=(*mcolors.to_rgb(col), a))
                ax.fill_between(x, mm[:, 1], mm[:, 2], color=col, alpha=0.12 * a, lw=0)
            ax.axvspan(-0.2, 1.2, color="#000", alpha=0.04)
            ax.text(0.5, 0.98, "step", transform=ax.get_xaxis_transform(), ha="center",
                    va="top", color="#555")
            ax.set_xticks(x)
            ax.set_xticklabels([m.condition_label(k) for k in m.CONDS], rotation=30, ha="right")
            ax.set_ylabel("log$_2$(RNA/DNA)")
            n = {k: len(v) for k, v in subs.items()}
            ax.set_title(f"{g}\nn: RIS {n['RIS']}, RLS rep. {n['RLS repressed']}, "
                         f"RLS act. {n['RLS activated']}, shuffled {n['Shuffled']}\n"
                         f"({int((rl.agree == 'Ambiguous').sum())} RLS ambiguous not shown)",
                         loc="left")
        handles = [Line2D([], [], color=(*mcolors.to_rgb(c), a), ls=ls, lw=1.2, marker="o",
                          ms=2.5, label=names[lab]) for lab, c, a, ls in styles]
        fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False,
                   bbox_to_anchor=(0.5, 1.0), handlelength=1.8, columnspacing=1.2)
        fs.normalize_fonts(fig)
        fs.panel_letters(fig, list(axes), letters="AB")
        fs.save(fig, out, name)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=HERE)
    ap.add_argument("--name", default="fig_step_trajectories_RLS_split")
    args = ap.parse_args()
    build(args.out, args.name)


if __name__ == "__main__":
    main()
