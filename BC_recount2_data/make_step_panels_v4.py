"""RFP -> MYT1L bin 1 step figure, version 4 (v3 is kept unchanged).

Changes from v3:
  * the condition-trajectory panels (v3 5a B / H) are dropped;
  * the direction panels (v3 5a C / I) read "Proportion of elements" on the y axis, and
    their repressed / activated key joins the figure-level key;
  * the four class-pair WT-vs-G527R scatters (v3 5b A-D) are replaced by ONE scatter of
    all elements responsive in both genotypes, not coloured by response class (the global
    WT vs G527R effect); the original four are saved as their own figure.

Outputs (next to this script, each <= 6.5 x 8 in):
  fig_step_panels_v4_a           WT A-E, G527R F-J  (step, direction, later change,
                                 expression, element type)
  fig_step_panels_v4_b           A all-vs-all scatter, B type x genotype, C paired
                                 difference, D fraction repressed, E concordance
  fig_step_panels_v4_combined    the two above recombined on one page
  fig_step_classpair_scatters    the original v3 5b A-D on their own

The panels are drawn by the original figure functions of
../rfp_step_responsive_vs_nonresponsive.py; for every output main()'s call sequence is
replayed on a freshly loaded module, so the seeded RNG (permutation p-values, bootstrap
CIs, jitter) advances exactly as in v2 / v3 and every number matches them.

Run with the TDM env:
    python make_step_panels_v4.py [--out DIR] [--only a,b,combined,classpair]
                                  [--late-fit family|element] [--plateau-fit family|element]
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
from matplotlib.patches import Patch
from scipy import stats

from make_step_panels import HERE, load_module
import make_step_panels_v3 as v3

ROOT = os.path.dirname(os.path.dirname(HERE))           # all_posthoc_and_plotting
sys.path[:0] = [os.path.dirname(HERE), ROOT]
import rfp_step_vs_change as vchange                     # noqa: E402
import fig_style as fs                                   # noqa: E402

STEP_YLAB = "Step (log$_2$)"     # the step itself is defined in the text
BLOCK_KEYS = "ACDEF"          # v3 block panels kept (B = trajectories dropped)
LATE_FIT = "family"           # step vs later change line: "family" (family means, = the test) or "element"
PLATEAU_FIT = "family"        # step vs expression in bins 1-6 line (M/O): same choice
CMP_KEYS = "MNOPQRST"


# ============================================================================ drawing
def replay(blocks, cmp_axes):
    """Draw every requested panel by replaying main()'s figure sequence on a fresh module.
    blocks: {genotype: {key: Axes or None}}; cmp_axes: {M..T: Axes or None}.
    Panels given as None are drawn to a throwaway canvas (RNG use only).
    Returns (module, prepared data)."""
    m = load_module(tempfile.mkdtemp(prefix="step_panels_v4_"))
    G = m.GENOTYPES
    junk = plt.figure()
    jax = lambda: junk.add_subplot(111)
    b = {g: {k: (blocks.get(g, {}).get(k) or jax()) for k in BLOCK_KEYS} for g in G}
    c = {k: (cmp_axes.get(k) or jax()) for k in CMP_KEYS}

    P = m.prepare()
    tabs, shufs, stat_rows, q1c_labels = P["tabs"], P["shufs"], P["stat_rows"], P["q1c_labels"]
    W, R = b["WT"], b["G527R"]
    q = m.plt.queue
    q.append(np.array([W["A"], R["A"]]))                                        # Q1A
    q.append(np.array([[jax() for _ in range(4)] for _ in G]))                  # Q1B unpert. only
    q.append(np.array([[jax(), jax(), W["E"], jax()], [jax(), jax(), R["E"], jax()]]))
    q.append(np.array([[W["C"], jax()], [R["C"], jax()]]))                      # Q1C
    q.append(np.array([jax(), jax()]))                                          # trajectories (dropped)
    q.append(np.array([W["F"], R["F"]]))                                        # Q2
    m.fig_q1a(tabs, shufs, stat_rows)
    m.fig_q1b(tabs, "Unperturbed elements only", ["Unperturbed"], "x.png")
    m.fig_q1b(tabs, "Unperturbed + perturbed elements (all motif families)", m.MOTIF_TYPES, "x.png",
              plateau_fit=PLATEAU_FIT)
    m.fig_q1c(tabs, shufs, q1c_labels)
    m.fig_profiles(tabs, shufs)
    m.fig_types(tabs, shufs, stat_rows)
    m.fig_genotype(tabs, P["j"], P["g4"], P["own"], P["q3rows"], P["ct"], axes=c)
    for g in G:                                         # D: step vs later change (no RNG)
        if blocks.get(g, {}).get("D") is not None:
            vchange.draw_panel_fig5(b[g]["D"], vchange.load_change_data(g), "late", fit=LATE_FIT)
    plt.close(junk)
    return m, P


def draw_all_vs_all(ax, m, P):
    """WT step vs G527R step for every element responsive in both genotypes (all class
    pairs pooled, no colour coding by class): the global genotype effect."""
    jj = P["j"].dropna(subset=["step_WT", "step_G527R"])
    bg = jj[jj.category.isin(m.PAIR_CATS)]
    lim = np.nanpercentile(np.r_[bg.step_WT, bg.step_G527R], [0.5, 99.5])
    lim = (lim[0] - 0.05, lim[1] + 0.05)
    ax.scatter(bg.step_WT, bg.step_G527R, s=4, color=fs.DARK, alpha=0.3, lw=0, zorder=2)
    ax.plot(lim, lim, color="#777", lw=0.8, ls="--", zorder=3)
    ax.axhline(0, color="#bbb", lw=0.6, zorder=1)
    ax.axvline(0, color="#bbb", lw=0.6, zorder=1)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_box_aspect(1)
    rho = stats.spearmanr(bg.step_WT, bg.step_G527R).correlation
    above = float((bg.step_G527R > bg.step_WT).mean())
    ax.text(0.97, 0.03, f"n={len(bg)}\nrho={rho:.2f}\n{above:.0%} above\nequal step",
            transform=ax.transAxes, ha="right", va="bottom")   # empty lower-right
    ax.set_xlabel("WT step (log$_2$)")
    ax.set_ylabel("G527R step (log$_2$)")
    return dict(n=len(bg), rho=rho, frac_above=above)


# ============================================================================ finishing
def finish_blocks(blocks):
    """v3's print-size finishing for the per-genotype panels present in `blocks`."""
    keep = []
    for g, b in blocks.items():
        for ax in b.values():
            for loc in ("left", "center", "right"):
                ax.set_title("", loc=loc)
        for k in ("A", "C"):
            for t in b[k].texts:
                if t.get_text().startswith("n="):
                    t.set_text(re.match(r"n=\d+", t.get_text()).group(0))
            v3._short_groups(b[k])
        v3._restack_brackets(b["A"])
        for k in ("C", "F"):
            if b[k].get_legend():
                b[k].get_legend().remove()
        v3._slopes_as_text(b["D"], "left")
        v3._slopes_as_text(b["E"], "right")
        for k in "ADEF":
            b[k].set_ylabel(STEP_YLAB)
        b["C"].set_ylabel("Proportion of elements")
        b["D"].set_xlabel("Later change (log$_2$)")       # defined in the legend
        b["E"].set_xlabel("Mean expression (log$_2$)")
        _wrap_types(b["F"])
        b["F"].tick_params(axis="x", pad=7)       # type names just under the n= row
        for t in b["F"].texts:
            if t.get_text().startswith("n="):
                t.set_text(t.get_text()[2:]); t.set_fontsize(fs.MIN_SIZE); keep.append(t)
        for ax in b.values():
            for coll in ax.collections:
                if hasattr(coll, "get_sizes") and coll.get_sizes().size and coll.get_sizes().max() > 6:
                    coll.set_sizes(np.minimum(coll.get_sizes(), 4))
    return keep


def finish_cmp(c):
    """v3's finishing for the comparison panels Q-T (B-E of the new 5b)."""
    for k in "QRS":
        for loc in ("left", "center", "right"):
            c[k].set_title("", loc=loc)
    for ax in c.values():
        for coll in ax.collections:
            if hasattr(coll, "get_sizes") and coll.get_sizes().size and coll.get_sizes().max() > 6:
                coll.set_sizes(np.minimum(coll.get_sizes(), 4))
    Q, Rr, T = c["Q"], c["R"], c["T"]
    Q.set_ylabel(STEP_YLAB)
    _wrap_types(Q)
    lg = Q.get_legend()                   # class x genotype key on one row above the panel
    if lg is not None:
        hh, ll = lg.legend_handles, [t.get_text() for t in lg.get_texts()]
        lg.remove()
        Q.legend(hh, ll, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, frameon=False,
                 columnspacing=1.0, handletextpad=0.2, borderaxespad=0.1)
    for t in Q.texts:
        mm = re.match(r"^p\s*([<=])\s*([0-9.]+)$", t.get_text())
        if mm:
            p = float(mm.group(2)) - (1e-9 if mm.group(1) == "<" else 0)
            t.set_text("***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns")
    Rr.set_yticks(Rr.get_yticks())
    Rr.set_yticklabels([t.get_text().replace("WT ", "").replace("G527R ", "")
                        .replace("Open Chromatin Control", "Open chromatin")
                        for t in Rr.get_yticklabels()])
    Rr.set_xlabel("WT − G527R step (log$_2$)")
    T.set_xticklabels([t.get_text() for t in T.get_xticklabels()], rotation=0)
    T.set_title("")
    T.set_title("Direction\nconcordance", loc="left")


def _wrap_types(ax):
    """Long element-type names on two lines, so the angled labels stay shallow."""
    wrap = {"MYT1L-bound, no motif": "MYT1L-bound,\nno motif",
            "Partially Perturbed": "Partially\nPerturbed", "Fully Perturbed": "Fully\nPerturbed",
            "Open chromatin": "Open\nchromatin", "Shuffled (all)": "Shuffled\n(all)"}
    ax.set_xticks(ax.get_xticks())
    ax.set_xticklabels([wrap.get(t.get_text(), t.get_text()) for t in ax.get_xticklabels()],
                       rotation=30, ha="right", rotation_mode="anchor")


def _row_label(fig, axes, text):
    """Bold genotype label, rotated, in the left margin beside a row of panels."""
    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    y0 = min(inv.transform((0, a.get_window_extent().y0))[1] for a in axes)
    y1 = max(inv.transform((0, a.get_window_extent().y1))[1] for a in axes)
    x = inv.transform((axes[0].get_tightbbox().x0, 0))[0] - 0.006   # just left of the first panel
    t = fs.header(fig, x, (y0 + y1) / 2, text)
    t.set_rotation(90); t.set_va("center"); t.set_ha("right")


def _pack_right(fig, axes, gap=0.025):
    """Slide `axes` (left to right) rightwards so the space between neighbours'
    full extents (labels included) is `gap` (figure fraction); the last stays put."""
    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    ext = lambda a: inv.transform(a.get_tightbbox())[:, 0]          # (x0, x1) incl. labels
    for left, right in zip(axes[-2::-1], axes[:0:-1]):
        fig.canvas.draw()
        dx = ext(right)[0] - gap - ext(left)[1]
        p = left.get_position()
        left.set_position([p.x0 + dx, p.y0, p.width, p.height])


def class_key():
    """RIS / RLS / shuffled + repressed / activated: one key for the per-genotype panels."""
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ms=3, lw=1.2, color=fs.RIS),
         Line2D([], [], marker="o", ms=3, lw=1.2, color=fs.RLS),
         Line2D([], [], marker="o", ms=3, lw=1.2, color=fs.SHUF),
         Patch(color=fs.REP), Patch(color=fs.ACT)]
    lab = ["Responsive immediate (RIS)", "Responsive late (RLS)", "Shuffled controls",
           "Repressed", "Activated"]
    return h, lab


def _row_header(fig, axes, text, dy=0.006):
    fig.canvas.draw()
    top = max(a.get_tightbbox().y1 for a in axes)
    y = fig.transFigure.inverted().transform((0, top))[1]
    t = fs.header(fig, 0.5, y + dy, text)
    t.set_ha("center")


def _finalize(fig, ordered_axes, keep=(), letters=None):
    fs.thin_marks(fig)
    fs.normalize_fonts(fig, keep=keep)
    fs.panel_letters(fig, ordered_axes, letters=letters)


# ============================================================================ figures
def fig_a(out):
    f = plt.figure(figsize=(fs.MAX_W, 7.4))
    outer = f.add_gridspec(2, 1, hspace=0.32, left=0.085, right=0.99, top=0.93, bottom=0.07)
    blocks = {}
    for i, g in enumerate(("WT", "G527R")):
        blk = outer[i].subgridspec(2, 1, hspace=0.75, height_ratios=[1, 1.1])
        r1 = blk[0].subgridspec(1, 4, width_ratios=[1, 0.75, 1, 1], wspace=0.6)
        blocks[g] = dict(A=f.add_subplot(r1[0, 0]), C=f.add_subplot(r1[0, 1]),
                         D=f.add_subplot(r1[0, 2]), E=f.add_subplot(r1[0, 3]),
                         F=f.add_subplot(blk[1]))
    replay(blocks, {})
    keep = finish_blocks(blocks)
    for g in blocks:
        for k in "DE":
            pass
    _finalize(f, [blocks[g][k] for g in ("WT", "G527R") for k in BLOCK_KEYS], keep,
              letters="ABCDEFGHIJ")
    for g in blocks:
        v3._fade_points_dark_lines(blocks[g]["D"]); v3._fade_points_dark_lines(blocks[g]["E"])
        _row_header(f, [blocks[g][k] for k in "ACDE"], g)
    h, lab = class_key()
    f.legend(h, lab, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.0),
             handlelength=1.4, columnspacing=1.0)
    fs.normalize_fonts(f, keep=keep)
    fs.save(f, out, "fig_step_panels_v4_a")
    plt.close(f)


def fig_b(out):
    # row 1: all-vs-all scatter + concordance; row 2: type x genotype (full width);
    # row 3: paired difference + fraction repressed (both carry long row labels)
    f = plt.figure(figsize=(fs.MAX_W, 7.3))
    hr = [1.15, 0.45, 1.15, 0.7, 1.35]
    o = f.add_gridspec(len(hr), 1, hspace=0, height_ratios=hr, left=0.03, right=0.98,
                       top=0.97, bottom=0.07)
    r1 = o[0].subgridspec(1, 4, width_ratios=[0.2, 1, 0.45, 1.1], wspace=0.3)
    r2 = o[2].subgridspec(1, 2, width_ratios=[0.1, 1], wspace=0.05)
    r3 = o[4].subgridspec(1, 4, width_ratios=[0.9, 1.0, 0.8, 1.1], wspace=0.15)
    av = f.add_subplot(r1[0, 1])
    c = dict(T=f.add_subplot(r1[0, 3]), Q=f.add_subplot(r2[0, 1]),
             R=f.add_subplot(r3[0, 1]), S=f.add_subplot(r3[0, 3]))
    m, P = replay({}, c)
    st = draw_all_vs_all(av, m, P)
    finish_cmp(c)
    _finalize(f, [av, c["T"], c["Q"], c["R"], c["S"]], letters="ABCDE")
    fs.save(f, out, "fig_step_panels_v4_b")
    plt.close(f)
    return st


def fig_classpair(out):
    f = plt.figure(figsize=(fs.MAX_W, 2.3))
    gs = f.add_gridspec(1, 4, wspace=0.55, left=0.08, right=0.99, top=0.95, bottom=0.3)
    c = {k: f.add_subplot(gs[0, i]) for i, k in enumerate("MNOP")}
    replay({}, c)
    lg = c["M"].get_legend()
    h, lab = list(lg.legend_handles), [t.get_text() for t in lg.get_texts()]
    lg.remove()
    for ax in c.values():
        for coll in ax.collections:
            if coll.get_sizes().max() > 6:
                coll.set_sizes(np.minimum(coll.get_sizes(), 4))
    _finalize(f, [c[k] for k in "MNOP"], letters="ABCD")
    f.legend(h, lab, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.53, 0.0),
             handlelength=1.4, columnspacing=1.2)
    fs.normalize_fonts(f)
    fs.save(f, out, "fig_step_classpair_scatters")
    plt.close(f)


def fig_combined(out):
    f = plt.figure(figsize=(fs.MAX_W, fs.MAX_H - 0.1))
    # panel rows separated by explicit spacer rows sized to each row's x labels
    # rows: WT (A step, B direction, C element type); G527R (D, E, F, same order);
    # the four step scatters G-J (WT later change, WT expression, G527R x2); K-O as before
    # rows: WT A-C | G527R D-F | G-I (all-vs-all, concordance, type x genotype) |
    #       J-K (paired difference, fraction repressed) | L-O step scatters
    hr = [1.0, 0.78, 1.0, 0.85, 1.1, 0.72, 1.3, 0.72, 0.9]
    o = f.add_gridspec(len(hr), 1, hspace=0, height_ratios=hr,
                       left=0.03, right=0.975, top=0.935, bottom=0.055)
    blocks = {}
    for i, g in zip((0, 2), ("WT", "G527R")):
        r = o[i].subgridspec(1, 4, width_ratios=[0.06, 0.85, 0.72, 2.25], wspace=0.5)
        blocks[g] = dict(A=f.add_subplot(r[0, 1]), C=f.add_subplot(r[0, 2]),
                         F=f.add_subplot(r[0, 3]))
    r3 = o[8].subgridspec(1, 5, width_ratios=[0.08, 1, 1, 1, 1], wspace=0.62)
    blocks["WT"]["D"], blocks["WT"]["E"] = f.add_subplot(r3[0, 1]), f.add_subplot(r3[0, 2])
    blocks["G527R"]["D"], blocks["G527R"]["E"] = f.add_subplot(r3[0, 3]), f.add_subplot(r3[0, 4])
    # row 4: all-vs-all | concordance | type x genotype; row 5: paired diff | fraction rep.
    r4 = o[4].subgridspec(1, 6, width_ratios=[0.1, 0.62, 0.28, 0.6, 0.22, 1.8], wspace=0.3)
    av = f.add_subplot(r4[0, 1])
    r5 = o[6].subgridspec(1, 4, width_ratios=[1.05, 1.0, 0.85, 1.15], wspace=0.12)
    c = dict(T=f.add_subplot(r4[0, 3]), Q=f.add_subplot(r4[0, 5]),
             R=f.add_subplot(r5[0, 1]), S=f.add_subplot(r5[0, 3]))
    m, P = replay(blocks, c)
    draw_all_vs_all(av, m, P)
    keep = finish_blocks(blocks)
    finish_cmp(c)
    for g in ("WT", "G527R"):                     # scatter row: genotype as a left title
        for k in "DE":
            blocks[g][k].set_title(g, loc="left")
    W, R = blocks["WT"], blocks["G527R"]
    order = ([W["A"], W["C"], W["F"], R["A"], R["C"], R["F"],
              av, c["T"], c["Q"], c["R"], c["S"], W["D"], W["E"], R["D"], R["E"]])
    fs.thin_marks(f)
    fs.normalize_fonts(f, keep=keep)
    _pack_right(f, [av, c["T"], c["Q"]])          # K, L closer to M
    _pack_right(f, [c["R"], c["S"]])              # N closer to O
    fs.panel_letters(f, order, letters="ABCDEFGHIJKLMNO")
    for g in ("WT", "G527R"):
        v3._fade_points_dark_lines(blocks[g]["D"]); v3._fade_points_dark_lines(blocks[g]["E"])
        _row_label(f, [blocks[g][k] for k in "ACF"], g)
    h, lab = class_key()
    f.legend(h, lab, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.0),
             handlelength=1.4, columnspacing=1.0)
    fs.normalize_fonts(f, keep=keep)
    fs.save(f, out, "fig_step_panels_v4_combined")
    plt.close(f)


def main():
    global LATE_FIT, PLATEAU_FIT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=HERE)
    ap.add_argument("--only", default="a,b,combined,classpair")
    ap.add_argument("--late-fit", choices=["family", "element"], default=LATE_FIT,
                    help="line in the step vs later change panels: family means (the tested "
                         "slope) or all elements pooled")
    ap.add_argument("--plateau-fit", choices=["family", "element"], default=PLATEAU_FIT,
                    help="line in the step vs expression (bins 1-6) panels: family means (the "
                         "tested slope) or all elements pooled")
    args = ap.parse_args()
    LATE_FIT, PLATEAU_FIT = args.late_fit, args.plateau_fit
    todo = set(args.only.split(","))
    with fs.style():
        if "a" in todo:
            fig_a(args.out)
        if "b" in todo:
            st = fig_b(args.out)
            print(f"  all-vs-all: n={st['n']}, rho={st['rho']:.3f}, "
                  f"G527R step > WT step in {st['frac_above']:.1%}")
        if "classpair" in todo:
            fig_classpair(args.out)
        if "combined" in todo:
            fig_combined(args.out)


if __name__ == "__main__":
    main()
