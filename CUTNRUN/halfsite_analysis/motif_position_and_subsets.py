"""Where do canonical AAGTT sites sit relative to the CUT&RUN summit, and what
do the motif-less bound peaks look like?

Produces
--------
  fig7_motif_position    positional profile of canonical sites around the
                         summit; distance to nearest site; centrality vs
                         peak strength
  fig8_score_by_motif    peak-score distributions for summits WITH and WITHOUT
                         a canonical core motif
  motifless_peaks.fa     bound peaks with NO canonical core motif in the
                         window -- the set to take into further analysis
  with_motif_peaks.fa    the complementary set, for symmetric comparison
  motif_offsets.tsv      every canonical site occurrence, offset from summit
  peak_motif_status.tsv  per-peak: coords, summit, score, n_motifs, class

Usage
-----
    python motif_position_and_subsets.py [--call-half 200] [--profile-half 500]

`--call-half` sets the half-window used to decide "has a motif" and to export
sequence (default 200, i.e. the 401 bp window the main analysis found optimal).
`--profile-half` sets how far out the positional profile is drawn.
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import halfsite_lib as H
import halfsite_analysis as HA

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 200, "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "legend.frameon": False,
})
C_POS, C_NEG, C_HL = "#1f6f8b", "#b0b7bd", "#d1495b"
CANON = HA.CANON


def integer_log_ticks(ax):
    """Label a log x-axis with plain integers (3, 5, 10, 20) instead of
    matplotlib's 3x10^0-style labels.  Call after the data are plotted."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    lo, hi = ax.get_xlim()
    ticks = [t for t in (1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 40, 60, 80, 100)
             if lo <= t <= hi]
    if len(ticks) > 9:                 # wide range: thin out to stay legible
        ticks = [t for t in (1, 2, 3, 5, 10, 20, 30, 50, 100) if lo <= t <= hi]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(lo, hi)


def find_offsets(seq, word, centre_idx):
    """Offsets of every occurrence of word (either strand) from centre_idx.

    The offset is taken at the MIDPOINT of the match, so a site is scored by
    where it sits, not by which strand happened to match first.
    """
    u = seq.upper()
    rcw = H.rc(word)
    half = len(word) / 2.0
    out = []
    for w in ({word, rcw}):
        start = 0
        while True:
            i = u.find(w, start)
            if i < 0:
                break
            out.append(i + half - centre_idx)
            start = i + 1
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--call-half", type=int, default=200)
    ap.add_argument("--profile-half", type=int, default=500)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--figdir", default=os.path.join(HERE, "figures"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.figdir, exist_ok=True)

    def log(m=""):
        print(m, flush=True)

    PH = args.profile_half
    CH = args.call_half

    log("[1] positives: Chen MYT1L CUT&RUN, WT replicates")
    pos, _repro = HA.build_positives(log)
    log("\n[2] accessibility control (positional reference)")
    atac_inter, _atac_union = HA.build_atac(log)
    cru = HA.cr_union(log)
    cru_pad = H.pad_index(cru, 1000)

    # ATAC-unbound centres, used only as a FLAT positional reference: their
    # window centres are arbitrary, so any central peak in the positives is
    # summit-driven rather than an artefact of how windows were cut.
    ref = []
    for c in sorted(atac_inter):
        if c not in H.MAIN:
            continue
        s, e = atac_inter[c]
        mid = ((s + e) // 2).astype(int)
        for p in mid[~H.contains_vec(cru_pad, c, mid)]:
            ref.append((c, int(p)))
    log(f"  ATAC-unbound reference windows: {len(ref)}")

    genome = H.Genome(HA.GENOME)
    reqs = ([(c, p, "P") for c, p, _s in pos] + [(c, p, "R") for c, p in ref])
    log("\nextracting sequence...")
    seqs = HA.extract(genome, reqs, PH)
    nP = len(pos)

    P = [(pos[i], s) for i, s in enumerate(seqs[:nP]) if s]
    R = [s for s in seqs[nP:] if s]
    log(f"  positives {len(P)}   reference {len(R)}")

    # ---- positional profile ---------------------------------------------- #
    off_pos, per_peak = [], []
    rows = []
    for (c, summit, strength), s in P:
        o = find_offsets(s, CANON, PH)
        off_pos.extend(o)
        near = min((abs(x) for x in o), default=np.nan)
        ncall = sum(1 for x in o if abs(x) <= CH)
        per_peak.append((c, summit, strength, ncall, near))
        for x in o:
            rows.append((c, str(summit), f"{strength:.4f}", f"{x:.1f}"))
    off_ref = []
    for s in R:
        off_ref.extend(find_offsets(s, CANON, PH))

    per_peak_arr = per_peak
    strength = np.array([p[2] for p in per_peak])
    ncall = np.array([p[3] for p in per_peak])
    nearest = np.array([p[4] for p in per_peak], float)
    log(f"\ncanonical occurrences: positives {len(off_pos)}  "
        f"reference {len(off_ref)}")

    with open(os.path.join(args.out, "motif_offsets.tsv"), "w") as fh:
        fh.write("chrom\tsummit\tpeak_score\toffset_from_summit\n")
        for r in rows:
            fh.write("\t".join(r) + "\n")

    # ---- fig7 -------------------------------------------------------------- #
    fig, axes = plt.subplots(2, 2, figsize=(9.8, 7.0))
    axes = axes.ravel()

    bins = np.arange(-PH, PH + 1, 20)
    hp, _ = np.histogram(off_pos, bins=bins)
    hr, _ = np.histogram(off_ref, bins=bins)
    ctr = 0.5 * (bins[1:] + bins[:-1])
    dp = hp / len(P)
    dr = hr / max(len(R), 1)

    ax = axes[0]
    ax.plot(ctr, dp, color=C_POS, lw=1.6, label="CUT&RUN summits")
    ax.plot(ctr, dr, color=C_NEG, lw=1.4, label="ATAC-unbound reference")
    ax.axvline(0, color=C_HL, lw=0.9, ls="--")
    ax.set_xlabel("offset of AAGTT site from summit (bp)")
    ax.set_ylabel("sites per peak per 20 bp")
    ax.set_title("Raw positional profile", fontsize=9)
    ax.legend(fontsize=7.5)

    # Both curves dip at the centre -- peak centres are GC-richer in general,
    # so the raw dip is NOT MYT1L-specific.  The ratio divides that out and is
    # the interpretable track.
    ax = axes[1]
    ratio = dp / np.maximum(dr, 1e-9)
    k = np.ones(3) / 3.0
    sm = np.convolve(ratio, k, mode="same")
    sm[0], sm[-1] = ratio[0], ratio[-1]
    ax.plot(ctr, sm, color=C_HL, lw=1.8)
    ax.axvline(0, color="k", lw=0.8, ls="--")
    ax.axhline(np.median(ratio), color="#666", lw=0.8, ls=":",
               label=f"window median {np.median(ratio):.2f}")
    ax.set_xlabel("offset of AAGTT site from summit (bp)")
    ax.set_ylabel("enrichment over reference")
    ax.set_title("Reference-normalised (the interpretable track)", fontsize=9)
    ax.legend(fontsize=7.5)

    ax = axes[2]
    v = nearest[np.isfinite(nearest)]
    refnear = []
    for s in R:
        o = find_offsets(s, CANON, PH)
        if o:
            refnear.append(min(abs(x) for x in o))
    ax.hist(v, bins=np.arange(0, PH + 1, 20), density=True, color=C_POS,
            alpha=0.75, label=f"CUT&RUN (n={len(v)})")
    ax.hist(refnear, bins=np.arange(0, PH + 1, 20), density=True,
            histtype="step", color="#444", lw=1.4,
            label=f"ATAC-unbound (n={len(refnear)})")
    ax.set_xlabel("distance from summit to nearest AAGTT (bp)")
    ax.set_ylabel("density")
    ax.set_title(f"Distance to nearest site: median {np.median(v):.0f} bp "
                 f"vs {np.median(refnear):.0f} bp", fontsize=9)
    ax.legend(fontsize=7.5)

    ax = axes[3]
    dec = np.searchsorted(np.quantile(strength, np.arange(0.1, 1.0, 0.1)),
                          strength)
    xs, frac, med = [], [], []
    for d in range(10):
        m = (dec == d) & np.isfinite(nearest)
        if m.sum() < 50:
            continue
        xs.append(np.median(strength[dec == d]))
        frac.append(np.mean(np.abs(nearest[m]) <= 50))
        med.append(np.median(nearest[m]))
    ax.plot(xs, frac, "o-", color=C_POS, lw=1.5, ms=5)
    ax.set_xscale("log")
    ax.set_xlabel("peak strength (median fold enrichment, decile)")
    ax.set_ylabel("fraction with nearest site within 50 bp", color=C_POS)
    ax.tick_params(axis="y", labelcolor=C_POS)
    ax2 = ax.twinx()
    ax2.plot(xs, med, "s--", color=C_HL, lw=1.2, ms=4)
    ax2.set_ylabel("median distance to nearest site (bp)", color=C_HL)
    ax2.tick_params(axis="y", labelcolor=C_HL)
    ax2.grid(False)
    ax.set_title("Stronger peaks are more centred", fontsize=9)

    fig.suptitle("Position of canonical AAGTT sites relative to the CUT&RUN "
                 "summit", fontsize=10, y=1.00)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.figdir, f"fig7_motif_position.{ext}"),
                    bbox_inches="tight")
    plt.close(fig)
    log("  wrote fig7_motif_position")

    # ---- with / without core motif ---------------------------------------- #
    has = ncall > 0
    log(f"\n[3] core-motif status in the +/-{CH} bp ({2*CH+1} bp) window")
    log(f"  WITH    canonical AAGTT: {int(has.sum()):6d} "
        f"({100*has.mean():.1f}%)")
    log(f"  WITHOUT canonical AAGTT: {int((~has).sum()):6d} "
        f"({100*(~has).mean():.1f}%)")

    from scipy import stats as st
    a, b = strength[has], strength[~has]
    u, p = st.mannwhitneyu(a, b, alternative="two-sided")
    cles = u / (len(a) * len(b))
    log(f"  peak score  with  median {np.median(a):.3f}  mean {a.mean():.3f}")
    log(f"  peak score  without median {np.median(b):.3f}  mean {b.mean():.3f}")
    log(f"  Mann-Whitney p = {p:.3g}   CLES = {cles:.3f}")

    # ---- fig8 -------------------------------------------------------------- #
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    lo, hi = np.percentile(strength, [0.2, 99.5])
    bins = np.logspace(np.log10(max(lo, 1e-3)), np.log10(hi), 60)
    ax = axes[0]
    ax.hist(a, bins=bins, density=True, color=C_POS, alpha=0.6,
            label=f"with AAGTT (n={len(a)})")
    ax.hist(b, bins=bins, density=True, color=C_HL, alpha=0.55,
            label=f"without AAGTT (n={len(b)})")
    ax.set_xscale("log")
    integer_log_ticks(ax)
    ax.set_xlabel("peak score")
    ax.set_ylabel("density")
    ax.legend(fontsize=7.5)
    ax.set_title(f"Mann-Whitney p = {p:.2g},  CLES = {cles:.3f}", fontsize=9)

    ax = axes[1]
    for vals, colr, lab in ((a, C_POS, "with AAGTT"),
                            (b, C_HL, "without AAGTT")):
        x = np.sort(vals)
        ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=colr, lw=1.6,
                label=lab)
    ax.set_xscale("log")
    integer_log_ticks(ax)
    ax.set_xlabel("peak score")
    ax.set_ylabel("cumulative fraction")
    ax.legend(fontsize=7.5)
    ax.set_title("ECDF", fontsize=9)
    fig.suptitle(f"CUT&RUN peak strength, summits with vs without a canonical "
                 f"core motif ({2*CH+1} bp window)", fontsize=10, y=1.04)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.figdir, f"fig8_score_by_motif.{ext}"),
                    bbox_inches="tight")
    plt.close(fig)
    log("  wrote fig8_score_by_motif")

    # ---- exports ----------------------------------------------------------- #
    o = PH - CH                       # trim the profile window to the call window
    n_wo = n_wi = 0
    # Belt-and-braces: build_positives already collapses duplicate summits, but
    # MEME hard-errors on repeated identifiers, so guarantee uniqueness here too.
    seen_id, n_skipped = set(), 0
    fw = open(os.path.join(args.out, "motifless_peaks.fa"), "w")
    fi = open(os.path.join(args.out, "with_motif_peaks.fa"), "w")
    with open(os.path.join(args.out, "peak_motif_status.tsv"), "w") as ft:
        ft.write("chrom\tstart\tend\tsummit\tpeak_score\tn_canonical\t"
                 "nearest_site_bp\tclass\n")
        for k, ((c, summit, sg), s) in enumerate(P):
            sub = s[o:len(s) - o]
            st_, en = summit - CH, summit + CH + 1
            key = f"{c}:{st_}-{en}"
            if key in seen_id:
                n_skipped += 1
                continue
            seen_id.add(key)
            cls = "with_motif" if has[k] else "no_motif"
            near = "" if not np.isfinite(nearest[k]) else f"{nearest[k]:.0f}"
            ft.write(f"{c}\t{st_}\t{en}\t{summit}\t{sg:.4f}\t{ncall[k]}\t"
                     f"{near}\t{cls}\n")
            hdr = (f">{c}:{st_}-{en} summit={summit} score={sg:.4f} "
                   f"n_canonical={ncall[k]}")
            if has[k]:
                fi.write(hdr + "\n" + sub + "\n")
                n_wi += 1
            else:
                fw.write(hdr + "\n" + sub + "\n")
                n_wo += 1
    fw.close()
    fi.close()
    log(f"\nwrote {n_wo} records -> results/motifless_peaks.fa")
    log(f"wrote {n_wi} records -> results/with_motif_peaks.fa")
    log(f"duplicate identifiers skipped at export: {n_skipped}")
    log("wrote results/peak_motif_status.tsv, results/motif_offsets.tsv")


if __name__ == "__main__":
    main()
