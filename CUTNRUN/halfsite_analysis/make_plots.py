"""Figures for the MYT1L half-site analysis.

Reads the tidy tables written by halfsite_analysis.py and produces:

  fig1_kmer_auroc          all 512 5-mers ranked, AAGTT highlighted
  fig2_strength_decile     motif enrichment vs CUT&RUN peak strength
  fig3_window_sweep        canonical vs half-site AUROC by window size
  fig4a_site_counts        canonical site-count distribution, pos vs neg
  fig4b_site_enrichment    per-count enrichment, bound / background
  fig5_occupancy           P(bound | n sites) with an independent-site
                           (Shea-Ackers, non-cooperative) fit
  fig6_stratified          TSS class and CpG-island splits

Run halfsite_analysis.py first.  Usage:

    python make_plots.py [--results DIR] [--out DIR] [--window 401]
                         [--figs 1,2,3,4,5,6]

`--window` selects which canonical_counts_<window>bp.tsv figs 4-5 read; it
must match the --call-half used for halfsite_analysis.py (2*call_half + 1).
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 200, "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "legend.frameon": False,
})
C_POS, C_NEG, C_HL = "#1f6f8b", "#b0b7bd", "#d1495b"
C_ATAC, C_GEN = "#1f6f8b", "#e0a458"


def read_tsv(path):
    with open(path) as fh:
        head = fh.readline().rstrip("\n").split("\t")
        rows = [ln.rstrip("\n").split("\t") for ln in fh if ln.strip()]
    return head, rows


def col(head, rows, name, cast=str):
    i = head.index(name)
    return np.array([cast(r[i]) for r in rows])


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("  wrote", name)


# --------------------------------------------------------------------------- #
def fig_kmer(res, out):
    au = np.loadtxt(os.path.join(res, "kmer_auroc.tsv"), skiprows=1)
    names = [l.strip() for l in open(os.path.join(res, "kmer_names.txt"))]
    names = [n for n in names if n]
    canon = min("AAGTT", "AACTT")
    j = names.index(canon)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    for ax, k, tag, colr in ((axes[0], 0, "accessibility-matched (ATAC-unbound)",
                              C_ATAC),
                             (axes[1], 1, "genomic background", C_GEN)):
        v = au[:, k]
        order = np.argsort(-v)
        rank_of = int(np.where(order == j)[0][0]) + 1
        ax.plot(np.arange(1, len(v) + 1), v[order], lw=1.2, color=colr)
        ax.axhline(0.5, color="k", lw=0.7, ls=":")
        ax.scatter([rank_of], [v[j]], s=42, color=C_HL, zorder=5)
        # Anchor the label level with the point and to its right.  The ranked
        # curve is monotone decreasing, so everything right of the point sits
        # below this y -- no collision with the curve or with the title.
        ax.annotate(f"AAGTT\nrank {rank_of}/{len(v)}\nAUROC {v[j]:.3f}",
                    xy=(rank_of, v[j]),
                    xytext=(rank_of + len(v) * 0.22, v[j]),
                    color=C_HL, fontsize=8, va="center", ha="left",
                    arrowprops=dict(arrowstyle="-", color=C_HL, lw=0.8))
        ax.set_xlim(-15, len(v) * 1.05)
        ax.set_xlabel("5-mer rank")
        ax.set_ylabel("AUROC")
        ax.set_title(f"vs {tag}", fontsize=9)
    fig.suptitle("Every strand-collapsed 5-mer ranked by how well it separates "
                 "MYT1L CUT&RUN summits from background", fontsize=10, y=1.04)
    save(fig, out, "fig1_kmer_auroc")


def fig_decile(res, out):
    head, rows = read_tsv(os.path.join(res, "decile_enrichment.tsv"))
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for tag, colr, mk in (("ATAC-unbound", C_ATAC, "o"), ("genomic", C_GEN, "s")):
        m = col(head, rows, "negatives") == tag
        fe = col(head, rows, "median_fold_enrich", float)[m]
        r = col(head, rows, "AAGTT_ratio", float)[m]
        ax.plot(fe, r, mk + "-", color=colr, ms=5, lw=1.4,
                label=f"AAGTT vs {tag}")
        rh = col(head, rows, "AAG_ratio", float)[m]
        ax.plot(fe, rh, mk + "--", color=colr, ms=3.5, lw=1.0, alpha=0.6,
                label=f"half-site AAG vs {tag}")
    ax.axhline(1.0, color="k", lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xlabel("CUT&RUN peak strength (median fold enrichment, decile)")
    ax.set_ylabel("motif density ratio, bound / background")
    ax.set_title("Motif enrichment rises with binding strength", fontsize=9)
    ax.legend(fontsize=7.5, loc="upper left")
    save(fig, out, "fig2_strength_decile")


def fig_sweep(res, out):
    head, rows = read_tsv(os.path.join(res, "window_sweep.tsv"))
    series = [("canonical_count", "canonical AAGTT (count)", C_HL, "-", 2.0),
              ("has_canonical", "canonical AAGTT (presence)", C_HL, "--", 1.2),
              ("half_AAG", "half-site AAG", "#3d7068", "-", 1.2),
              ("half_GTT", "half-site GTT", "#7a9e7e", "-", 1.2),
              ("half_AGT", "half-site AGT", "#b8c4a9", "-", 1.2)]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    for ax, tag in zip(axes, ("ATAC-unbound", "genomic")):
        m = col(head, rows, "negatives") == tag
        w = col(head, rows, "window_bp", int)[m]
        o = np.argsort(w)
        for key, lab, colr, ls, lw in series:
            ax.plot(w[o], col(head, rows, key, float)[m][o], ls, color=colr,
                    lw=lw, marker="o", ms=3.5, label=lab)
        ax.axhline(0.5, color="k", lw=0.7, ls=":")
        ax.set_xlabel("window size (bp)")
        ax.set_title(f"vs {tag}", fontsize=9)
    axes[0].set_ylabel("AUROC")
    axes[0].legend(fontsize=7.5, loc="upper left")
    fig.suptitle("Canonical motif outperforms half-site density at every window "
                 "size\n(the inverse of the Gal4p result)", fontsize=10, y=1.06)
    save(fig, out, "fig3_window_sweep")


def load_counts(res, win):
    d = np.loadtxt(os.path.join(res, f"canonical_counts_{win}bp.tsv"),
                   skiprows=1, dtype=int)
    return d[:, 0], d[:, 1]


def count_bins(p, n, min_neg=30):
    """Site-count bins 0..kmax-1 plus a pooled 'kmax+' bin.

    kmax is the largest k with at least `min_neg` background windows carrying
    >= k sites, so the pooled top bin never divides by a handful of windows.
    """
    kmax = max(k for k in range(1, int(n.max()) + 2) if (n >= k).sum() >= min_neg)
    ks = np.arange(kmax + 1)
    pc = np.array([(p == k).sum() if k < kmax else (p >= kmax).sum() for k in ks])
    nc = np.array([(n == k).sum() if k < kmax else (n >= kmax).sum() for k in ks])
    labels = [str(k) for k in ks[:-1]] + [f"{kmax}+"]
    return ks, pc, nc, labels


def fig_counts(res, out, win):
    """fig4a: site-count distribution.  fig4b: per-count enrichment.

    Enrichment at k sites = (fraction of bound windows with k sites) /
    (fraction of matched background windows with k sites).  With a 1:1
    matched design the two sets are the same size, so this is also the plain
    count ratio pos_k / neg_k.
    """
    p, n = load_counts(res, win)
    ks, pc, nc, labels = count_bins(p, n)
    pf, nf = pc / len(p), nc / len(n)

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    w = 0.38
    ax.bar(ks - w / 2, 100 * pf, w, color=C_POS, label="CUT&RUN summits")
    ax.bar(ks + w / 2, 100 * nf, w, color=C_NEG, label="ATAC-unbound (matched)")
    ax.set_xticks(ks)
    ax.set_xticklabels(labels)
    ax.set_xlabel(f"canonical AAGTT sites per {win} bp window")
    ax.set_ylabel("% of windows")
    ax.legend(fontsize=8)
    ax.set_title(f"mean {p.mean():.2f} vs {n.mean():.2f} sites/window",
                 fontsize=9)
    save(fig, out, "fig4a_site_counts")

    enr = pf / np.maximum(nf, 1e-9)
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.bar(ks, enr, 0.62, color=C_HL)
    ax.axhline(1.0, color="k", lw=0.8, ls=":")
    for k, e, a, b in zip(ks, enr, pc, nc):
        ax.annotate(f"{a}/{b}", (k, e), textcoords="offset points",
                    xytext=(0, 3), ha="center", fontsize=6.5, color="#666")
    ax.set_xticks(ks)
    ax.set_xticklabels(labels)
    ax.set_xlabel(f"canonical AAGTT sites per {win} bp window")
    ax.set_ylabel("enrichment (bound / background)")
    save(fig, out, "fig4b_site_enrichment")
    return ks, pc, nc, enr, labels


def fig_occupancy(res, out, win):
    """P(bound | n sites) from the 1:1 matched design, with a Shea-Ackers
    independent-site fit.

    With one positive per negative the design prior is 0.5, so
        P(bound | n) = pos_n / (pos_n + neg_n)
    is a proper binding curve on this case-control sample.  Under independent,
    identical sites with no cooperativity the log-odds of binding are LINEAR in
    n (each site multiplies the association constant), so curvature is the
    signature of saturation or cooperativity.
    """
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
    n_dropped = int((p > kmax).sum() + (n > kmax).sum()) + \
        sum(int((p == k).sum() + (n == k).sum()) for k in range(kmax + 1)
            if k not in ks)

    # independent-site model: logit(P) = a + b*n, fit by weighted least squares
    # on the empirical logits (weights = bin size)
    eps = 1e-3
    y = np.log(np.clip(obs, eps, 1 - eps) / (1 - np.clip(obs, eps, 1 - eps)))
    W = np.array(tot, float)
    A = np.vstack([np.ones_like(ks), ks]).T
    coef = np.linalg.lstsq(A * W[:, None] ** .5, y * W ** .5, rcond=None)[0]
    a0, b0 = coef
    xs = np.linspace(0, ks.max(), 200)
    fit = 1 / (1 + np.exp(-(a0 + b0 * xs)))

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    ax = axes[0]
    ax.errorbar(ks, obs, yerr=[obs - np.array(lo), np.array(hi) - obs],
                fmt="o", color=C_POS, ms=6, capsize=3, lw=1.2,
                label="observed  P(bound | n)")
    ax.plot(xs, fit, "-", color=C_HL, lw=1.6,
            label=f"independent-site fit\nlogit = {a0:+.2f} {b0:+.2f}·n")
    ax.axhline(0.5, color="k", lw=0.7, ls=":")
    ax.set_xlabel(f"canonical AAGTT sites in {win} bp window")
    ax.set_ylabel("P(bound)")
    ax.set_ylim(0, 1)
    ax.set_title("Occupancy curve", fontsize=9)
    for x, yv, t in zip(ks, obs, tot):
        ax.annotate(f"n={t}", (x, yv), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=6.5, color="#666")

    # log-odds linearity check -- the diagnostic that separates independent
    # sites from cooperativity
    ax = axes[1]
    ax.errorbar(ks, y, fmt="o", color=C_POS, ms=6)
    ax.plot(xs, a0 + b0 * xs, "-", color=C_HL, lw=1.6,
            label=f"fit, per-site odds ratio = {np.exp(b0):.2f}×")
    ax.axhline(0, color="k", lw=0.7, ls=":")
    ax.set_xlabel(f"canonical AAGTT sites in {win} bp window")
    ax.set_ylabel("empirical log-odds of binding")
    # Pearson r between site count and the plotted (binned) empirical logits:
    # how straight the log-odds line is, not how well n predicts a window.
    r = np.corrcoef(ks, y)[0, 1]
    print(f"  Pearson r, n_sites vs empirical log-odds ({len(ks)} bins): {r:.4f}")
    ax.text(0.04, 0.95, f"Pearson r = {r:.3f}", transform=ax.transAxes,
            ha="left", va="top", fontsize=8)
    ax.set_title("Linear log-odds", fontsize=9)
    fig.suptitle("Binding scales with canonical site number", fontsize=10, y=1.04)
    save(fig, out, "fig5_occupancy")
    return a0, b0, ks, obs, tot, kmax, n_dropped


def fig_strat(res, out):
    head, rows = read_tsv(os.path.join(res, "stratified.tsv"))
    m = (col(head, rows, "negatives") == "ATAC-unbound")
    split = col(head, rows, "split")[m]
    cls = col(head, rows, "class")[m]
    auc = col(head, rows, "AUROC_canonical", float)[m]
    auh = col(head, rows, "AUROC_half_AAG", float)[m]
    nn = col(head, rows, "n", int)[m]

    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    x = np.arange(len(cls))
    w = 0.38
    ax.bar(x - w / 2, auc, w, color=C_HL, label="canonical AAGTT")
    ax.bar(x + w / 2, auh, w, color="#3d7068", label="half-site AAG")
    ax.axhline(0.5, color="k", lw=0.8, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\nn={v}" for c, v in zip(cls, nn)], fontsize=7.5)
    ax.set_ylabel("AUROC vs accessibility-matched background")
    ax.set_ylim(0.45, max(0.65, auc.max() + 0.03))
    ax.legend(fontsize=8)
    # The winner flips with window size (at 201 bp the half-site edges ahead at
    # promoters; at 601 bp it does not), so the title is read off the data.
    lose = [c for c, a, h in zip(cls, auc, auh) if a <= h]
    ax.set_title("Canonical beats the half-site in every class" if not lose
                 else "Canonical beats the half-site except in:\n"
                      + ", ".join(lose), fontsize=9)
    save(fig, out, "fig6_stratified")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(HERE, "results"))
    ap.add_argument("--out", default=os.path.join(HERE, "figures"))
    ap.add_argument("--window", type=int, default=401,
                    help="window (bp) of the canonical_counts table for figs 4-5")
    ap.add_argument("--figs", default="1,2,3,4,5,6",
                    help="comma-separated figure numbers to draw")
    args = ap.parse_args()
    figs = {int(x) for x in args.figs.split(",") if x.strip()}
    os.makedirs(args.out, exist_ok=True)
    print("figures ->", args.out)

    if 1 in figs:
        fig_kmer(args.results, args.out)
    if 2 in figs:
        fig_decile(args.results, args.out)
    if 3 in figs:
        fig_sweep(args.results, args.out)
    if 4 in figs:
        ks4, pc, nc, enr, labels = fig_counts(args.results, args.out, args.window)
        print(f"\nsite-count enrichment ({args.window} bp window):")
        for lab, a, b, e in zip(labels, pc, nc, enr):
            print(f"    {lab:>3s} sites  bound {a:5d}  background {b:5d}  "
                  f"enrichment {e:.3f}")
    if 5 in figs:
        a0, b0, ks, obs, tot, kmax, nd = fig_occupancy(args.results, args.out,
                                                      args.window)
        print("\noccupancy fit  logit P(bound) = %+.3f %+.3f * n_sites" % (a0, b0))
        print("  per-site odds ratio %.3f" % np.exp(b0))
        print("  observed P(bound|n):")
        for k, o, t in zip(ks, obs, tot):
            print(f"    n={int(k)}  P={o:.3f}  (n={t})")
        print(f"  windows outside the plotted bins (>{kmax} sites or bin < 30): {nd}")
    if 6 in figs:
        fig_strat(args.results, args.out)


if __name__ == "__main__":
    main()
