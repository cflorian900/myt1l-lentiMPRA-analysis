"""Combined RFP -> MYT1L bin 1 step figure: WT panels A-G, G527R panels H-N.

  per genotype (WT = A-G, G527R = H-N, same order)
    A / H   Q1A   step: Responsive Immediate (RI) vs Responsive Late (RL) vs shuffled controls (NR not shown)
    B / I   Q1    condition trajectories of the same three groups
    C / J   Q1C   direction of the step (repressed / activated)
    D / K   Q1C   direction split by step dominance
    E / L   Q1B   (unperturbed + perturbed) step vs basal (No MYT1L) expression (panel 4)
    F / M   Q1B   (unperturbed + perturbed) step vs expression in bins 2-6   (panel 3)
    G / N   Q2    step by element type, RI vs RL

How the panels are made
-----------------------
The panels are drawn by the ORIGINAL figure functions of
../rfp_step_responsive_vs_nonresponsive.py, imported as a module and handed the
axes of this figure instead of creating their own.  Nothing is re-implemented,
so every number, colour and mark is the script's own.

Exact reproduction needs care: the permutation p-values, bootstrap CIs and the
point jitter all draw from ONE seeded module-level RNG, so this replays main()'s
call sequence (statistics, direction summaries, Q3 tables, then the figures in
order, including the Q1B "unperturbed only" figure and the Q1B columns 1-2,
which are drawn to a throwaway canvas only to keep the RNG in step).

Nothing in ../ is written: the module's RES / FIG output directories are
redirected to a temporary folder, its figure saving / closing is a no-op, and
main() itself (which writes the results tables) is never called.

Titles: none on any panel (the RI vs RL tests printed in the Q1C titles are in
../nonresponsive_step/results/summary.txt); genotype headers and panel letters
are kept.

Run with the TDM env:
    python make_step_panels.py [--out DIR] [--name NAME]
"""
import argparse
import importlib.util
import os
import sys
import tempfile
import types

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
# SRC = os.path.join(os.path.dirname(HERE), "rfp_step_responsive_vs_nonresponsive.py")
SRC = os.path.join(HERE, "rfp_step_responsive_vs_nonresponsive.py")

# ---------------------------------------------------------------------------- module plumbing
class _FigProxy:
    """Stands in for the Figure the original functions create: layout calls,
    titles and saving become no-ops; the real drawing goes to the axes."""
    def suptitle(self, *a, **k): pass
    def subplots_adjust(self, *a, **k): pass
    def tight_layout(self, *a, **k): pass
    def savefig(self, *a, **k): pass


class _PltProxy(types.SimpleNamespace):
    """Module-level `plt` replacement: subplots() hands out queued axes."""
    def __init__(self):
        super().__init__()
        self.queue = []

    def subplots(self, *a, **k):
        if not self.queue:
            raise RuntimeError("original script asked for more figures than expected")
        return _FigProxy(), self.queue.pop(0)

    def close(self, *a, **k):
        pass

    def __getattr__(self, name):               # plt.cm, plt.Line2D, ...
        return getattr(plt, name)


def load_module(scratch):
    spec = importlib.util.spec_from_file_location("rfp_step_src", SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)               # defines functions; main() is not run
    mod.RES = scratch                          # Q1A / Q3 tables would be written here
    mod.FIG = scratch
    mod.plt = _PltProxy()
    return mod


# ---------------------------------------------------------------------------- figure
def build(out, name):
    scratch = tempfile.mkdtemp(prefix="step_panels_")
    m = load_module(scratch)
    G = m.GENOTYPES                                         # ['WT', 'G527R']

    fig = plt.figure(figsize=(27, 25))
    outer = fig.add_gridspec(2, 1, hspace=0.2, left=0.045, right=0.99, top=0.96, bottom=0.04)
    blocks = {}
    for b, g in enumerate(G):
        blk = outer[b].subgridspec(2, 1, hspace=0.62, height_ratios=[1, 1.05])
        # row 1: A, B, C, D  (C and D keep the script's legend to their right)
        r1 = blk[0].subgridspec(1, 6, width_ratios=[1.15, 1.25, 0.95, 0.5, 0.95, 0.5],
                                wspace=0.32)
        # row 2: E, F, G
        r2 = blk[1].subgridspec(1, 3, width_ratios=[1, 1.15, 2.5], wspace=0.28)
        blocks[g] = dict(
            A=fig.add_subplot(r1[0, 0]), B=fig.add_subplot(r1[0, 1]),
            C=fig.add_subplot(r1[0, 2]), D=fig.add_subplot(r1[0, 4]),
            E=fig.add_subplot(r2[0, 0]), F=fig.add_subplot(r2[0, 1]),
            G=fig.add_subplot(r2[0, 2]))

    junk = plt.figure()                                     # RNG-only drawing, discarded
    jax = lambda: junk.add_subplot(111)

    # ---- replay main() up to the figures, in the same order (same RNG draws) ----
    P = m.prepare()                                         # same call main() makes first
    tabs, shufs, stat_rows, q1c_labels = P["tabs"], P["shufs"], P["stat_rows"], P["q1c_labels"]

    W, R = blocks["WT"], blocks["G527R"]
    q = m.plt.queue
    q.append(np.array([W["A"], R["A"]]))                                        # Q1A
    q.append(np.array([[jax() for _ in range(4)] for _ in G]))                  # Q1B unpert. only
    q.append(np.array([[jax(), jax(), W["F"], W["E"]], [jax(), jax(), R["F"], R["E"]]]))      # Q1B all motif
    q.append(np.array([[W["C"], W["D"]], [R["C"], R["D"]]]))                    # Q1C
    q.append(np.array([W["B"], R["B"]]))                                        # trajectories
    q.append(np.array([W["G"], R["G"]]))                                        # Q2
    m.fig_q1a(tabs, shufs, stat_rows)
    m.fig_q1b(tabs, "Unperturbed elements only", ["Unperturbed"], "x.png")
    m.fig_q1b(tabs, "Unperturbed + perturbed elements (all motif families)", m.MOTIF_TYPES, "x.png")
    m.fig_q1c(tabs, shufs, q1c_labels)
    m.fig_profiles(tabs, shufs)
    m.fig_types(tabs, shufs, stat_rows)
    plt.close(junk)

    # ---- no panel titles (genotype headers and panel letters only) ----
    for g in G:
        for ax in blocks[g].values():
            for loc in ("left", "center", "right"):
                ax.set_title("", loc=loc)
    # group names on the narrow Q1A / Q1C panels: one word per line so they don't collide
    for g in G:
        for k in ("A", "C", "D"):
            ax = blocks[g][k]
            ax.set_xticklabels([t.get_text().replace(" ", "\n", 1) for t in ax.get_xticklabels()],
                               fontsize=9)
    # the script puts the Q2 pass/fail legend on the WT panel only; repeat it for G527R
    h, lab = W["G"].get_legend_handles_labels()
    if not h and W["G"].get_legend() is not None:
        leg = W["G"].get_legend()
        h, lab = leg.legend_handles, [t.get_text() for t in leg.get_texts()]
    R["G"].legend(h, lab, fontsize=9, frameon=False, loc="lower right")

    # ---- genotype headers + panel letters ----
    fig.canvas.draw()
    fw, fh = fig.get_size_inches()
    for b, g in enumerate(G):
        top = max(blocks[g][k].get_position().y1 for k in "ABCD")
        fig.text(0.005, top + 0.045, g, fontsize=20, fontweight="bold", ha="left", va="bottom")
    letter = ord("A")
    for g in G:
        for k in "ABCDEFG":
            pos = blocks[g][k].get_position()
            fig.text(pos.x0 - 0.75 / fw, pos.y1 + 0.25 / fh, chr(letter),
                     fontsize=18, fontweight="bold", ha="left", va="bottom")
            letter += 1

    os.makedirs(out, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"),
                    dpi=250 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    leftovers = sorted(os.listdir(scratch))
    print(f"wrote {name}.png/.pdf -> {out}")
    print(f"  redirected script outputs (discarded): {leftovers}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=HERE)
    ap.add_argument("--name", default="fig_step_panels_A_N")
    args = ap.parse_args()
    build(args.out, args.name)


if __name__ == "__main__":
    main()
