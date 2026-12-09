"""RFP -> MYT1L bin 1 step figure, version 3: v2's panels split into two print-size
figures (each <= 6.5 x 8 in, shared style from ../../fig_style.py).

  fig_step_panels_A_L   WT (A-F) and G527R (G-L), same order in each block
    A / G   Q1A   step: RIS vs RLS vs shuffled controls
    B / H   Q1    condition trajectories of the same three groups
    C / I   Q1C   direction of the step (repressed / activated)
    D / J   step vs later change (MYT1L bin 1 - mean of bins 4-6)
    E / K   Q1B   (unperturbed + perturbed) step vs expression in bins 1-6
    F / L   Q2    step by element type, RIS vs RLS
  fig_step_panels_M_T   WT / G527R comparisons, lettered A-H in this figure
    A-D     Q4    WT vs G527R step, one panel per class pair
    E       Q4    step by element type, WT vs G527R within RIS and within RLS
    F       Q4    paired genotype difference
    G       Q4    fraction repressed by genotype
    H       Q4    direction concordance

The panels are drawn by the original figure functions of
../rfp_step_responsive_vs_nonresponsive.py exactly as in make_step_panels_v2.py:
main()'s call sequence is replayed so the seeded RNG (permutation p-values,
bootstrap CIs, jitter) advances identically, so every number matches v2.

Run with the TDM env:
    python make_step_panels_v3.py [--out DIR]
"""
import argparse
import os
import re
import sys
import tempfile

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from make_step_panels import HERE, load_module

ROOT = os.path.dirname(os.path.dirname(HERE))           # all_posthoc_and_plotting
sys.path[:0] = [os.path.dirname(HERE), ROOT]
import rfp_step_vs_change as vchange                     # noqa: E402
import fig_style as fs                                   # noqa: E402


def _wrap_ticks(ax, rotation=0):
    """Group names one word per line on the narrow categorical panels."""
    ax.set_xticklabels([t.get_text().replace(" ", "\n", 1) for t in ax.get_xticklabels()],
                       rotation=rotation)


STEP_YLAB = "Step (log$_2$)\nno MYT1L − MYT1L bin 1"
SHORT = {"immediate": "RIS", "late": "RLS", "Shuffled": "Shuffled"}


def _short_groups(ax):
    """'Responsive immediate (RIS)' -> 'RIS' etc. (spelled out in the figure key)."""
    labs = []
    for t in ax.get_xticklabels():
        s = t.get_text().replace("\n", " ")
        labs.append(next((v for k, v in SHORT.items() if k in s), s))
    ax.set_xticklabels(labs, rotation=0)
    ax.tick_params(axis="x", pad=9)


def _restack_brackets(ax):
    """Q1A: put every bracket on its own level so the labels never share a row."""
    lines = [ln for ln in ax.lines if len(ln.get_xdata()) == 4]
    texts = [t for t in ax.texts if ", p" in t.get_text()]
    if len(lines) < 2:
        return
    tops = sorted({float(np.max(ln.get_ydata())) for ln in lines})
    lo, hi = ax.get_ylim()
    dy = max((tops[-1] - tops[0]) if len(tops) > 1 else 0.0, 0.16 * (hi - lo))
    order = sorted(lines, key=lambda ln: (np.ptp(ln.get_xdata()), np.mean(ln.get_xdata())))
    for lev, ln in enumerate(order):
        xm = float(np.mean(ln.get_xdata()))
        shift = tops[0] + lev * dy - float(np.max(ln.get_ydata()))
        ln.set_ydata(np.asarray(ln.get_ydata()) + shift)
        for t in texts:
            if abs(t.get_position()[0] - xm) < 1e-6:
                x, y = t.get_position()
                t.set_position((x, y + shift))
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, max(hi, tops[0] + (len(order) - 1) * dy + 0.9 * dy))


def _slopes_as_text(ax, loc):
    """D/E: '<class> (n=..), slope ..' legend -> two coloured lines in a corner."""
    leg = ax.get_legend()
    if leg is None:
        return
    rows = []
    for h, t in zip(leg.legend_handles, leg.get_texts()):
        s = t.get_text()
        cls = next((v for k, v in SHORT.items() if k in s), s.split(" (")[0])
        slope = s.split("slope")[-1].strip()
        rows.append((cls, slope, h.get_color()))
    leg.remove()
    rows.sort(key=lambda r: r[0])                          # RIS above RLS
    x, ha = (0.02, "left") if loc == "left" else (0.98, "right")
    minus = "−"
    for i, (cls, slope, col) in enumerate(rows):
        ax.text(x, 0.98 - 0.11 * i, "%s slope %s" % (cls, slope.replace("-", minus)),
                transform=ax.transAxes, ha=ha, va="top", color=col)


def _fade_points_dark_lines(ax, point_alpha=0.2, darken=0.35, lw=1.5):
    """D/E: scatter points faded, RIS / RLS fit lines (and slope labels) in a darker,
    opaque shade of the class colour so the fits stand out from the cloud."""
    import matplotlib.colors as mcolors
    cls = {mcolors.to_hex(fs.RIS).upper(), mcolors.to_hex(fs.RLS).upper()}

    def dark(c):
        r, g, b = mcolors.to_rgb(c)
        return (r * (1 - darken), g * (1 - darken), b * (1 - darken))

    for coll in ax.collections:
        if hasattr(coll, "get_sizes") and coll.get_sizes().size:
            coll.set_alpha(point_alpha)
    for ln in ax.lines:
        if mcolors.to_hex(ln.get_color(), keep_alpha=False).upper() in cls:
            ln.set_color(dark(ln.get_color())); ln.set_alpha(1.0)
            ln.set_linewidth(lw); ln.set_zorder(6)
    for t in ax.texts:
        if mcolors.to_hex(t.get_color(), keep_alpha=False).upper() in cls:
            t.set_color(dark(t.get_color()))


def build(out):
    scratch = tempfile.mkdtemp(prefix="step_panels_v3_")
    m = load_module(scratch)
    G = m.GENOTYPES                                         # ['WT', 'G527R']

    with fs.style():
        # ---------------- figure 1: A-L --------------------------------------
        f1 = plt.figure(figsize=(fs.MAX_W, 7.6))
        outer = f1.add_gridspec(2, 1, hspace=0.3, left=0.085, right=0.99,
                                top=0.93, bottom=0.06)
        blocks = {}
        for b, g in enumerate(G):
            blk = outer[b].subgridspec(2, 1, hspace=0.75, height_ratios=[1, 1.1])
            r1 = blk[0].subgridspec(1, 4, width_ratios=[0.9, 1.25, 0.7, 0.5], wspace=0.5)
            r2 = blk[1].subgridspec(1, 3, width_ratios=[1, 1, 1.5], wspace=0.45)
            blocks[g] = dict(A=f1.add_subplot(r1[0, 0]), B=f1.add_subplot(r1[0, 1]),
                             C=f1.add_subplot(r1[0, 2]),
                             D=f1.add_subplot(r2[0, 0]), E=f1.add_subplot(r2[0, 1]),
                             F=f1.add_subplot(r2[0, 2]))

        # ---------------- figure 2: M-T --------------------------------------
        f2 = plt.figure(figsize=(fs.MAX_W, 7.0))
        o2 = f2.add_gridspec(3, 1, hspace=0.62, height_ratios=[1, 1.15, 1],
                             left=0.1, right=0.99, top=0.97, bottom=0.07)
        r1 = o2[0].subgridspec(1, 4, wspace=0.55)
        r2 = o2[1].subgridspec(1, 2, width_ratios=[1.25, 1], wspace=0.95)
        r3 = o2[2].subgridspec(1, 3, width_ratios=[0.32, 1.3, 1], wspace=0.6)  # [0]: G labels
        cmp_axes = dict(zip("MNOP", [f2.add_subplot(r1[0, k]) for k in range(4)]))
        cmp_axes.update(Q=f2.add_subplot(r2[0, 0]), R=f2.add_subplot(r2[0, 1]),
                        S=f2.add_subplot(r3[0, 1]), T=f2.add_subplot(r3[0, 2]))

        junk = plt.figure()                                 # RNG-only drawing, discarded
        jax = lambda: junk.add_subplot(111)

        # ---- replay main() up to the figures, in the same order (same RNG draws) ----
        P = m.prepare()
        tabs, shufs, stat_rows, q1c_labels = P["tabs"], P["shufs"], P["stat_rows"], P["q1c_labels"]
        W, R = blocks["WT"], blocks["G527R"]
        q = m.plt.queue
        q.append(np.array([W["A"], R["A"]]))                                       # Q1A
        q.append(np.array([[jax() for _ in range(4)] for _ in G]))                 # Q1B unpert. only
        q.append(np.array([[jax(), jax(), W["E"], jax()], [jax(), jax(), R["E"], jax()]]))
        q.append(np.array([[W["C"], jax()], [R["C"], jax()]]))                     # Q1C
        q.append(np.array([W["B"], R["B"]]))                                       # trajectories
        q.append(np.array([W["F"], R["F"]]))                                       # Q2
        m.fig_q1a(tabs, shufs, stat_rows)
        m.fig_q1b(tabs, "Unperturbed elements only", ["Unperturbed"], "x.png")
        m.fig_q1b(tabs, "Unperturbed + perturbed elements (all motif families)", m.MOTIF_TYPES,
                  "x.png")
        m.fig_q1c(tabs, shufs, q1c_labels)
        m.fig_profiles(tabs, shufs)
        m.fig_types(tabs, shufs, stat_rows)
        m.fig_genotype(tabs, P["j"], P["g4"], P["own"], P["q3rows"], P["ct"], axes=cmp_axes)
        for g in G:                                         # D / J: step vs later change
            vchange.draw_panel_fig5(blocks[g]["D"], vchange.load_change_data(g), "late")
        plt.close(junk)

        # ---------------- finishing, figure 1 --------------------------------
        for ax in [a for g in G for a in blocks[g].values()]:
            for loc in ("left", "center", "right"):
                ax.set_title("", loc=loc)
        # one RIS / RLS / shuffled key for the whole figure (from B's legend)
        leg = W["B"].get_legend()
        key_h = list(leg.legend_handles)
        key_l = [re.sub(r"\s*\(n=.*\)$", "", t.get_text()) for t in leg.get_texts()]
        keep = []
        for g in G:
            b = blocks[g]
            for k in ("A", "C"):
                for t in b[k].texts:                        # n labels: "n=<elements>" only
                    if t.get_text().startswith("n="):
                        t.set_text(re.match(r"n=\d+", t.get_text()).group(0))
                _short_groups(b[k])
            _restack_brackets(b["A"])
            if b["B"].get_legend():
                b["B"].get_legend().remove()
            if b["F"].get_legend():
                b["F"].get_legend().remove()
            _slopes_as_text(b["D"], "left")
            _slopes_as_text(b["E"], "right")
            for k in "ADEF":
                b[k].set_ylabel(STEP_YLAB)
            b["B"].set_ylabel("log$_2$(RNA/DNA)")
            b["C"].set_ylabel("Elements with reproducible\ndirection (%)")
            b["D"].set_xlabel("Later change (log$_2$)\nbin 1 − mean(bins 4–6)")
            for t in b["F"].texts:                          # dense n labels: number only
                if t.get_text().startswith("n="):
                    t.set_text(t.get_text()[2:])
                    t.set_fontsize(fs.MIN_SIZE)
                    keep.append(t)
            if b["C"].get_legend():                         # direction key beside C
                lg = b["C"].get_legend()
                hh, ll = lg.legend_handles, [t.get_text() for t in lg.get_texts()]
                lg.remove()
                b["C"].legend(hh, ll, loc="upper left", bbox_to_anchor=(1.02, 1.0),
                              frameon=False, handlelength=1.0)
        for ax in [a for g in G for a in blocks[g].values()]:
            for coll in ax.collections:                     # scatter / jitter points
                if hasattr(coll, "get_sizes") and coll.get_sizes().size and coll.get_sizes().max() > 6:
                    coll.set_sizes(np.minimum(coll.get_sizes(), 4))
        fs.thin_marks(f1)
        for g in G:
            for k in "DE":
                _fade_points_dark_lines(blocks[g][k])
        fs.normalize_fonts(f1, keep=keep)
        fs.panel_letters(f1, [blocks[g][k] for g in G for k in "ABCDEF"],
                         letters="ABCDEFGHIJKL")
        f1.canvas.draw()
        inv = f1.transFigure.inverted()
        for g in G:                                         # genotype headers, centred
            top = max(blocks[g][k].get_tightbbox().y1 for k in "ABC")
            y = inv.transform((0, top))[1]
            t = fs.header(f1, 0.5, y + 0.006, g)
            t.set_ha("center")
        f1.legend(key_h, key_l, loc="upper center", ncol=3, frameon=False,
                  bbox_to_anchor=(0.5, 1.0),
                  handlelength=1.4, columnspacing=1.0)
        fs.normalize_fonts(f1, keep=keep)
        fs.save(f1, out, "fig_step_panels_A_L")
        plt.close(f1)

        # ---------------- finishing, figure 2 --------------------------------
        for k in "QRS":
            for loc in ("left", "center", "right"):
                cmp_axes[k].set_title("", loc=loc)
        for ax in cmp_axes.values():
            for coll in ax.collections:
                if hasattr(coll, "get_sizes") and coll.get_sizes().size and coll.get_sizes().max() > 6:
                    coll.set_sizes(np.minimum(coll.get_sizes(), 4))
        M, Q, Rr, T = cmp_axes["M"], cmp_axes["Q"], cmp_axes["R"], cmp_axes["T"]
        # A-D: the scatter key leaves panel A for a figure-level row under A-D
        lg = M.get_legend()
        sc_h, sc_l = list(lg.legend_handles), [t.get_text() for t in lg.get_texts()]
        lg.remove()
        # E: shared step label; adjacent p-values -> stars (exact p in the legend / tables)
        Q.set_ylabel(STEP_YLAB)
        for t in Q.texts:
            s = t.get_text()
            mm = re.match(r"^p\s*([<=])\s*([0-9.]+)$", s)
            if mm:
                p = float(mm.group(2)) - (1e-9 if mm.group(1) == "<" else 0)
                t.set_text("***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05
                           else "ns")
        # F: 'WT RIS / G527R RIS: Unperturbed, p<0.001' -> 'RIS / RIS: Unperturbed, p<0.001'
        Rr.set_yticks(Rr.get_yticks())
        Rr.set_yticklabels([t.get_text().replace("WT ", "").replace("G527R ", "")
                            .replace("Open Chromatin Control", "Open chromatin")
                            for t in Rr.get_yticklabels()])
        Rr.set_xlabel("WT − G527R step\n(paired elements)")
        # H: horizontal column labels
        T.set_xticklabels([t.get_text() for t in T.get_xticklabels()], rotation=0)
        T.set_title("")
        T.set_title("Direction concordance\n(reproducible in both)", loc="left")
        fs.thin_marks(f2)
        fs.normalize_fonts(f2)
        fs.panel_letters(f2, [cmp_axes[k] for k in "MNOPQRST"], letters="ABCDEFGH")
        f2.canvas.draw()
        inv2 = f2.transFigure.inverted()
        bottom = min(cmp_axes[k].get_tightbbox().y0 for k in "MNOP")
        f2.legend(sc_h, sc_l, loc="upper center", ncol=4, frameon=False,
                  bbox_to_anchor=(0.55, inv2.transform((0, bottom))[1] - 0.005),
                  handlelength=1.4, columnspacing=1.2)
        fs.normalize_fonts(f2)
        fs.save(f2, out, "fig_step_panels_M_T")
        plt.close(f2)
    print(f"  redirected script outputs (discarded): {sorted(os.listdir(scratch))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=HERE)
    args = ap.parse_args()
    build(args.out)


if __name__ == "__main__":
    main()
