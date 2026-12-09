"""One-row, five-panel figure combining fig4b, fig5 and fig8.

  A   fig4b_site_enrichment   per-count enrichment, bound / background
  B   fig5_occupancy (left)   P(bound | n sites) with the independent-site fit
  C   fig5_occupancy (right)  empirical log-odds vs site count
  D   fig8_score_by_motif (left)   peak-score histograms, with vs without AAGTT
  E   fig8_score_by_motif (right)  ECDF of the same

Nothing is recomputed from sequence: A-C read canonical_counts_<window>bp.tsv
(same table as make_plots.py figs 4-5) and D-E read peak_motif_status.tsv
(written by motif_position_and_subsets.py), so the panels match the stand-alone
figures.  The marks, colours and statistics follow those two scripts.

Usage:

    python make_combined_row.py [--results DIR] [--out DIR] [--window 601]
                                [--name fig_combined_4b_5_8]

Defaults draw the 600 bp version (results_600bp -> figures_600bp).
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as st

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
# make_plots sets the shared rcParams and colours on import
from make_plots import load_counts, count_bins, read_tsv, col, C_POS, C_HL


def fmt_p(p):
    """'p = 0.012', or mathtext scientific ('p = 9.4×10⁻²⁵³') below 0.001."""
    if p >= 0.001:
        return f"p = {p:.2g}"
    mant, exp = f"{p:.1e}".split("e")
    return rf"p = ${mant}\times10^{{{int(exp)}}}$"


def integer_log_ticks(ax):
    """Plain-integer labels on a log x-axis.  Copied from
    motif_position_and_subsets.py, which cannot be imported cheaply (it pulls
    in the genome-loading analysis module)."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    lo, hi = ax.get_xlim()
    ticks = [t for t in (1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 40, 60, 80, 100)
             if lo <= t <= hi]
    if len(ticks) > 9:
        ticks = [t for t in (1, 2, 3, 5, 10, 20, 30, 50, 100) if lo <= t <= hi]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(lo, hi)


# --------------------------------------------------------------------------- #
# panel A  (make_plots.fig_counts, second figure)
# --------------------------------------------------------------------------- #
def panel_enrichment(ax, res, win):
    p, n = load_counts(res, win)
    ks, pc, nc, labels = count_bins(p, n)
    pf, nf = pc / len(p), nc / len(n)
    enr = pf / np.maximum(nf, 1e-9)
    ax.bar(ks, enr, 0.62, color=C_HL)
    ax.axhline(1.0, color="k", lw=0.8, ls=":")
    for k, e, a, b in zip(ks, enr, pc, nc):
        ax.annotate(f"{a}/{b}", (k, e), textcoords="offset points",
                    xytext=(0, 3), ha="center", fontsize=6, color="#666")
    ax.set_xticks(ks)
    ax.set_xticklabels(labels)
    ax.set_xlabel(f"canonical AAGTT sites per {win} bp window")
    ax.set_ylabel("enrichment (bound / background)")
    ax.set_ylim(0, enr.max() * 1.08)


# --------------------------------------------------------------------------- #
# panels B, C  (make_plots.fig_occupancy)
# --------------------------------------------------------------------------- #
def panels_occupancy(ax_b, ax_c, res, win):
    p, n = load_counts(res, win)
    kmax = int(min(6, max(p.max(), n.max())))
    ks, obs, lo, hi, tot = [], [], [], [], []
    for k in range(kmax + 1):
        a = int((p == k).sum())
        b = int((n == k).sum())
        if a + b < 30:
            continue
        f = a / (a + b)
        se = np.sqrt(f * (1 - f) / (a + b))
        ks.append(k); obs.append(f); tot.append(a + b)
        lo.append(max(0, f - 1.96 * se)); hi.append(min(1, f + 1.96 * se))
    ks = np.array(ks, float); obs = np.array(obs)

    eps = 1e-3
    y = np.log(np.clip(obs, eps, 1 - eps) / (1 - np.clip(obs, eps, 1 - eps)))
    W = np.array(tot, float)
    A = np.vstack([np.ones_like(ks), ks]).T
    a0, b0 = np.linalg.lstsq(A * W[:, None] ** .5, y * W ** .5, rcond=None)[0]
    xs = np.linspace(0, ks.max(), 200)
    fit = 1 / (1 + np.exp(-(a0 + b0 * xs)))

    ax = ax_b
    ax.errorbar(ks, obs, yerr=[obs - np.array(lo), np.array(hi) - obs],
                fmt="o", color=C_POS, ms=5, capsize=3, lw=1.2)
    ax.plot(xs, fit, "-", color=C_HL, lw=1.6)
    ax.axhline(0.5, color="k", lw=0.7, ls=":")
    ax.set_xticks(range(int(ks.max()) + 1))
    ax.set_xlabel(f"canonical AAGTT sites in {win} bp window")
    ax.set_ylabel("P(bound)")
    ax.set_ylim(0, 1.04)
    for x, yv, t in zip(ks, obs, tot):
        ax.annotate(f"n={t}", (x, yv), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=6, color="#666")

    ax = ax_c
    ax.plot(ks, y, "o", color=C_POS, ms=5)
    ax.plot(xs, a0 + b0 * xs, "-", color=C_HL, lw=1.6)
    ax.axhline(0, color="k", lw=0.7, ls=":")
    ax.set_xticks(range(int(ks.max()) + 1))
    ax.set_xlabel(f"canonical AAGTT sites in {win} bp window")
    ax.set_ylabel("empirical log-odds of binding")
    r = np.corrcoef(ks, y)[0, 1]
    ax.text(0.04, 0.95, f"Pearson r = {r:.3f}", transform=ax.transAxes,
            ha="left", va="top", fontsize=7.5)
    return a0, b0, r


# --------------------------------------------------------------------------- #
# panels D, E  (motif_position_and_subsets.py, fig8 block)
# --------------------------------------------------------------------------- #
def panels_score_by_motif(ax_d, ax_e, res):
    head, rows = read_tsv(os.path.join(res, "peak_motif_status.tsv"))
    strength = col(head, rows, "peak_score", float)
    has = col(head, rows, "n_canonical", int) > 0
    a, b = strength[has], strength[~has]
    u, p = st.mannwhitneyu(a, b, alternative="two-sided")
    cles = u / (len(a) * len(b))
    ks = st.ks_2samp(a, b)

    lo, hi = np.percentile(strength, [0.2, 99.5])
    bins = np.logspace(np.log10(max(lo, 1e-3)), np.log10(hi), 60)
    ax = ax_d
    ax.hist(a, bins=bins, density=True, color=C_POS, alpha=0.6,
            label=f"with AAGTT (n={len(a)})")
    ax.hist(b, bins=bins, density=True, color=C_HL, alpha=0.55,
            label=f"without AAGTT (n={len(b)})")
    ax.set_xscale("log")
    integer_log_ticks(ax)
    ax.set_xlabel("peak score")
    ax.set_ylabel("density")
    ax.plot([], [], ls="none", label=f"Mann-Whitney {fmt_p(p)}")
    ax.legend(fontsize=7, loc="upper right")

    ax = ax_e
    for vals, colr, lab in ((a, C_POS, "with AAGTT"),
                            (b, C_HL, "without AAGTT")):
        x = np.sort(vals)
        ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=colr, lw=1.6,
                label=lab)
    ax.set_xscale("log")
    integer_log_ticks(ax)
    ax.set_xlabel("peak score")
    ax.set_ylabel("cumulative fraction")
    ax.plot([], [], ls="none", label=f"KS {fmt_p(ks.pvalue)}")
    ax.legend(fontsize=7, loc="lower right")
    return len(a), len(b), p, cles, ks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(HERE, "results_600bp"))
    ap.add_argument("--out", default=os.path.join(HERE, "figures_600bp"))
    ap.add_argument("--window", type=int, default=601)
    ap.add_argument("--name", default="fig_combined_4b_5_8")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    fig, axes = plt.subplots(1, 5, figsize=(19.0, 3.9),
                             gridspec_kw=dict(wspace=0.38))
    panel_enrichment(axes[0], args.results, args.window)
    a0, b0, r = panels_occupancy(axes[1], axes[2], args.results, args.window)
    n_with, n_wo, p, cles, ks = panels_score_by_motif(axes[3], axes[4], args.results)

    for k, ax in enumerate(axes):
        ax.text(-0.2, 1.04, "ABCDE"[k], transform=ax.transAxes,
                fontsize=13, fontweight="bold", va="bottom", ha="left")

    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.out, f"{args.name}.{ext}"),
                    dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {args.name} -> {args.out}")
    print(f"  occupancy fit logit = {a0:+.3f} {b0:+.3f}*n, Pearson r = {r:.4f}")
    print(f"  with {n_with} / without {n_wo}, Mann-Whitney p = {p:.3g}, "
          f"CLES = {cles:.3f}")
    print(f"  KS D = {ks.statistic:.3f}, p = {ks.pvalue:.3g}")


if __name__ == "__main__":
    main()
