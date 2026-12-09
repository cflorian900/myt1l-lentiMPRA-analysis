"""Is MYT1L CUT&RUN binding driven by the canonical AAGTT motif, by half-site
density, or by neither?

Translation of Recio et al. 2023 (NAR 51:5006) -- where Gal4p occupancy was
predicted better by CGG half-site density (AUROC 0.96) than by the canonical
PWM (0.86) -- to MYT1L, whose canonical site is AAAGTTT / core AAGTT
(established empirically from the Lib2 parent vs ';0' perturbation diffs:
AAG -> GTA, i.e. AAAGTTT -> AGTATTT).

Design
------
positives     Chen lab MYT1L CUT&RUN, 3-way intersect of the WT replicates,
              summit-centred, stratified by MACS fold-enrichment decile.
negative "A"  ACCESSIBILITY-MATCHED: age/tissue-matched Adult PFC ATAC WT
              3-way intersect, restricted to regions with NO overlap to any
              CUT&RUN peak.  This is the control the Gal4 paper lacked.
negative "B"  GENOMIC: random mm10 windows outside all CUT&RUN and ATAC peaks.
Both negative sets are additionally matched to the positives on GC content and
on RepeatMasker (soft-mask) fraction, which is what stops microsatellites and
poly-A tracts from dominating the k-mer ranking.

The two negative sets answer different questions, and the contrast between them
is the point: if AAGTT beats the genomic background but not the
accessibility-matched background, the apparent motif signal is an accessibility
signal.

Usage
-----
    python halfsite_analysis.py [--max-pos N] [--genomic-pool N] [--out DIR]

Provenance warnings baked in from the audit (2026-09-02):
  * all_wt_intersected_chr.narrowPeak in the parent directory is the ATAC WT
    intersect, NOT CUT&RUN, despite its location.  It is not used here.
  * all_peaks.narrowPeak has unresolved provenance (matches neither assay
    cleanly).  It is not used here.
  * merged_wt.bed is 26.5 GB of raw read alignments, not peaks.  Never load it.
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import halfsite_lib as H

HERE = os.path.dirname(os.path.abspath(__file__))
# Input data (Chen_CR_peaks/, ATAC_peak_calling_macs3/, genomes/) live in the
# parent directory by default; set MYT1L_CUTNRUN to read them from elsewhere
# (e.g. when the scripts run from a synced copy that lacks the large inputs).
CUTNRUN = os.environ.get("MYT1L_CUTNRUN", os.path.dirname(HERE))
GENOME = os.path.join(CUTNRUN, "genomes", "mm10.fa")

HALF_MAX = 300           # extract +/- this; sub-windows analysed within it
KMER_HALF = 100          # +/- for the k-mer ranking (201 bp, as in the paper)
K = 5
SWEEP = [50, 100, 200, 300]
TSS_BED = "gencode.vM25.basic.annotation.bed12"

CANON = "AAGTT"          # MYT1L core (full site AAAGTTT)
HALFSITES = ["AAG", "GTT", "AGT"]


# --------------------------------------------------------------------------- #
def build_positives(log):
    """Chen CUT&RUN WT reproducible summits with a strength estimate."""
    files = sorted(glob.glob(os.path.join(CUTNRUN, "Chen_CR_peaks",
                                          "*_peaks.narrowPeak")))
    if not files:
        raise SystemExit("no Chen_CR_peaks/*_peaks.narrowPeak found")
    reps = []
    for f in files:
        pk = H.load_narrowpeak(f, want_summit=True)
        reps.append(pk)
        log(f"  {os.path.basename(f):32s} {sum(len(v) for v in pk.values()):7d} peaks")
    idxs = [H.to_index(p) for p in reps]
    repro = H.intersect_all(idxs)
    log(f"  3-way intersect: {H.n_intervals(repro)} intervals, "
        f"{H.total_bp(repro)/1e6:.1f} Mb")

    # per-replicate sorted arrays for summit/signal lookup (MACS peaks in one
    # replicate do not overlap, so a single containing peak exists per interval)
    arr = []
    for pk in reps:
        a = {}
        for c, v in pk.items():
            a[c] = (np.array([x[0] for x in v]), np.array([x[1] for x in v]),
                    np.array([x[2] for x in v]), np.array([x[3] for x in v]))
        arr.append(a)

    out = []                                   # (chrom, summit, strength)
    for c in sorted(repro):
        if c not in H.MAIN:
            continue
        s, e = repro[c]
        for a, b in zip(s, e):
            sigs, summits = [], []
            for rep in arr:
                if c not in rep:
                    continue
                rs, re_, rsig, rsum = rep[c]
                i = np.searchsorted(rs, a, "right") - 1
                if i >= 0 and re_[i] >= b:
                    sigs.append(rsig[i])
                    summits.append(rsum[i])
            if not sigs:
                continue
            best = int(np.argmax(sigs))
            out.append((c, int(summits[best]), float(np.mean(sigs))))

    # A single replicate peak can span SEVERAL 3-way-intersect intervals, which
    # emits the same summit once per interval (observed up to 6x).  Left in,
    # those windows are byte-identical duplicates: they double-weight ~6% of the
    # set in every downstream statistic and MEME rejects the exported FASTA for
    # repeated identifiers.  Collapse to unique (chrom, summit), keeping the
    # highest strength estimate.
    best_by = {}
    for c, s, sg in out:
        k = (c, s)
        if k not in best_by or sg > best_by[k]:
            best_by[k] = sg
    dedup = sorted((c, s, sg) for (c, s), sg in best_by.items())
    log(f"  reproducible summits with signal: {len(out)}"
        f"  ->  {len(dedup)} unique (chrom, summit)"
        f"  [dropped {len(out) - len(dedup)} duplicates]")
    return dedup, H.to_index({c: [(x, y, 0, 0) for x, y in zip(*repro[c])]
                              for c in repro})


def build_atac(log):
    files = sorted(glob.glob(os.path.join(CUTNRUN, "ATAC_peak_calling_macs3",
                                          "*_WT_*_peaks.narrowPeak")))
    if not files:
        raise SystemExit("no ATAC WT narrowPeak files found")
    reps = []
    for f in files:
        pk = H.load_narrowpeak(f, want_summit=True)
        reps.append(pk)
        log(f"  {os.path.basename(f):44s} {sum(len(v) for v in pk.values()):7d} peaks")
    inter = H.intersect_all([H.to_index(p) for p in reps])
    log(f"  ATAC WT 3-way intersect: {H.n_intervals(inter)} intervals, "
        f"{H.total_bp(inter)/1e6:.1f} Mb")
    # union of all ATAC peaks, for the genomic-background exclusion
    allp = {}
    for pk in reps:
        for c, v in pk.items():
            allp.setdefault(c, []).extend(v)
    return inter, H.to_index(allp)


def cr_union(log):
    files = sorted(glob.glob(os.path.join(CUTNRUN, "Chen_CR_peaks",
                                          "*_peaks.narrowPeak")))
    allp = {}
    for f in files:
        for c, v in H.load_narrowpeak(f).items():
            allp.setdefault(c, []).extend(v)
    u = H.to_index(allp)
    log(f"  CUT&RUN union (all WT reps): {H.n_intervals(u)} intervals, "
        f"{H.total_bp(u)/1e6:.1f} Mb")
    return u


# --------------------------------------------------------------------------- #
def extract(genome, requests, half):
    """requests: list of (chrom, centre, tag). Returns {tag_index: seq}."""
    by_chrom = {}
    for i, (c, p, _t) in enumerate(requests):
        by_chrom.setdefault(c, []).append((i, p))
    seqs = [None] * len(requests)
    for c in sorted(by_chrom):
        if c not in genome.idx:
            continue
        s = genome.chrom(c)
        L = len(s)
        for i, p in by_chrom[c]:
            a, b = p - half, p + half + 1
            if a < 0 or b > L:
                continue
            w = s[a:b]
            if w.upper().count("N") > 0.05 * len(w):
                continue
            seqs[i] = w
    return seqs


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-pos", type=int, default=25000)
    ap.add_argument("--genomic-pool", type=int, default=200000)
    ap.add_argument("--atac-pool", type=int, default=80000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--call-half", type=int, default=None,
                    help="half-window for the site-count table and the "
                         "stratified split (default: 200 for counts, "
                         f"{KMER_HALF} for the split; max {HALF_MAX})")
    args = ap.parse_args()
    if args.call_half is not None and not 0 < args.call_half <= HALF_MAX:
        raise SystemExit(f"--call-half must be in 1..{HALF_MAX}")
    COUNT_HALF = args.call_half if args.call_half is not None else 200
    SPLIT_HALF = args.call_half if args.call_half is not None else KMER_HALF
    os.makedirs(args.out, exist_ok=True)

    rep_lines = []

    def log(msg=""):
        print(msg, flush=True)
        rep_lines.append(msg)

    rng = np.random.default_rng(args.seed)
    import random as _random
    pyrng = _random.Random(args.seed)

    decile_rows, sweep_rows, split_rows = [], [], []

    log("=" * 78)
    log("MYT1L canonical motif vs half-site density in CUT&RUN binding")
    log("=" * 78)

    log("\n[1] positives: Chen MYT1L CUT&RUN, WT replicates")
    pos, repro_idx = build_positives(log)

    log("\n[2] accessibility control: Adult PFC ATAC WT")
    atac_inter, atac_union = build_atac(log)

    log("\n[3] CUT&RUN union (for exclusion)")
    cru = cr_union(log)
    cru_pad = H.pad_index(cru, 1000)
    atac_pad = H.pad_index(atac_union, 1000)

    # --- sample positives -------------------------------------------------- #
    if len(pos) > args.max_pos:
        sel = rng.choice(len(pos), args.max_pos, replace=False)
        pos = [pos[i] for i in sorted(sel)]
    strength = np.array([p[2] for p in pos])
    log(f"\npositives used: {len(pos)}  "
        f"(fold-enrichment median {np.median(strength):.2f})")

    # --- ATAC-unbound candidate centres ------------------------------------ #
    atac_cand = []
    for c in sorted(atac_inter):
        if c not in H.MAIN:
            continue
        s, e = atac_inter[c]
        mid = ((s + e) // 2).astype(int)
        keep = ~H.contains_vec(cru_pad, c, mid)
        for p in mid[keep]:
            atac_cand.append((c, int(p)))
    pyrng.shuffle(atac_cand)
    atac_cand = atac_cand[:args.atac_pool]
    log(f"ATAC-unbound candidate windows: {len(atac_cand)}")

    # --- genomic candidate centres ----------------------------------------- #
    genome = H.Genome(GENOME)
    lens = np.array([genome.length(c) for c in H.MAIN], float)
    pchr = lens / lens.sum()
    per = (pchr * args.genomic_pool * 1.6).astype(int) + 10
    gen_cand = []
    for c, n in zip(H.MAIN, per):
        L = genome.length(c)
        p = rng.integers(HALF_MAX + 1, L - HALF_MAX - 1, size=n)
        ok = ~H.contains_vec(cru_pad, c, p) & ~H.contains_vec(atac_pad, c, p)
        for x in p[ok]:
            gen_cand.append((c, int(x)))
    pyrng.shuffle(gen_cand)
    gen_cand = gen_cand[:args.genomic_pool]
    log(f"genomic candidate windows: {len(gen_cand)}")

    # --- extract sequence -------------------------------------------------- #
    log("\nextracting sequence from mm10 (one chromosome at a time)...")
    reqs = ([(c, p, "P") for c, p, _s in pos]
            + [(c, p, "A") for c, p in atac_cand]
            + [(c, p, "G") for c, p in gen_cand])
    seqs = extract(genome, reqs, HALF_MAX)
    nP, nA = len(pos), len(atac_cand)
    P_seq = [(s, i) for i, s in enumerate(seqs[:nP]) if s]
    A_seq = [s for s in seqs[nP:nP + nA] if s]
    G_seq = [s for s in seqs[nP + nA:] if s]
    P_idx = np.array([i for _s, i in P_seq])
    P_seq = [s for s, _i in P_seq]
    strength = strength[P_idx]
    log(f"  positives {len(P_seq)}   ATAC-unbound {len(A_seq)}   "
        f"genomic {len(G_seq)}")

    # --- TSS classification ------------------------------------------------ #
    # Promoter/distal is a real confounder: promoter sequence differs
    # systematically from distal sequence, so negatives are matched WITHIN
    # TSS class as well as on composition.
    tss_path = os.path.join(CUTNRUN, "genomes", TSS_BED)
    P_cls = A_cls = G_cls = None
    P_dist = None
    if os.path.exists(tss_path):
        tss = H.load_tss_bed12(tss_path)
        log(f"\nTSS annotation: {TSS_BED}  "
            f"{sum(len(v) for v in tss.values())} unique TSSs on "
            f"{len(tss)} sequences")

        def classify(centres):
            d = np.empty(len(centres))
            for i, (c, p) in enumerate(centres):
                d[i] = H.dist_to_tss(tss, c, [p])[0]
            return d, [H.tss_class(x) for x in d]

        P_dist, P_cls = classify([(c, p) for c, p, _s in pos])
        P_dist, P_cls = P_dist[P_idx], [P_cls[i] for i in P_idx]
        _, A_cls = classify(atac_cand)
        A_cls = [A_cls[i] for i, s in enumerate(seqs[nP:nP + nA]) if s]
        _, G_cls = classify(gen_cand)
        G_cls = [G_cls[i] for i, s in enumerate(seqs[nP + nA:]) if s]
        from collections import Counter
        log("  CUT&RUN summits by TSS class: " +
            "  ".join(f"{k} {v} ({100*v/len(P_cls):.1f}%)"
                      for k, v in sorted(Counter(P_cls).items())))
        log("  ATAC-unbound pool:            " +
            "  ".join(f"{k} {v}" for k, v in sorted(Counter(A_cls).items())))
        log("  genomic pool:                 " +
            "  ".join(f"{k} {v}" for k, v in sorted(Counter(G_cls).items())))
    else:
        log(f"\n*** {TSS_BED} not found -- falling back to the annotation-free "
            f"CpG-island proxy for the promoter/distal split.")

    # --- composition matching ---------------------------------------------- #
    Pf = [H.comp(s) for s in P_seq]
    Af = [H.comp(s) for s in A_seq]
    Gf = [H.comp(s) for s in G_seq]

    A_m, A_src, A_miss = H.match_on_composition(
        Pf, Af, A_seq, pyrng, pos_strata=P_cls, pool_strata=A_cls)
    G_m, G_src, G_miss = H.match_on_composition(
        Pf, Gf, G_seq, pyrng, pos_strata=P_cls, pool_strata=G_cls)
    log(f"\nmatched ATAC-unbound negatives: {len(A_m)} (unmatched {A_miss})")
    log(f"matched genomic negatives:      {len(G_m)} (unmatched {G_miss})")

    def summ(name, feats):
        f = np.array(feats)
        return (f"  {name:22s} GC {f[:,0].mean():.4f}   "
                f"repeat {f[:,1].mean():.4f}   CpG o/e {f[:,2].mean():.4f}")
    log("\ncomposition check (601 bp windows):")
    log(summ("positives (CUT&RUN)", Pf))
    A_f = [H.comp(s) for s in A_m]
    G_f = [H.comp(s) for s in G_m]
    log(summ("neg A: ATAC-unbound", A_f))
    log(summ("neg B: genomic", G_f))

    # Matching silently degrades when the candidate pool is smaller than the
    # positive set: the sampler falls back to ever-wider GC bins and the
    # negatives drift GC-rich, which inflates every AT-rich word (AAGTT
    # included).  Fail loudly rather than reporting a biased comparison.
    pgc = np.array(Pf)[:, 0].mean()
    for nm, feats, miss in (("ATAC-unbound", A_f, A_miss),
                            ("genomic", G_f, G_miss)):
        d = abs(np.array(feats)[:, 0].mean() - pgc)
        if d > 0.01 or miss > 0.02 * len(Pf):
            log(f"  *** WARNING: {nm} matching is degraded "
                f"(|dGC| = {d:.4f}, {miss} positives unmatched). "
                f"Rerun with --max-pos <= {int(0.6*len(feats))} so the pool "
                f"can absorb the positives; AT-rich enrichments against this "
                f"set are inflated and must not be quoted.")

    # --- k-mer AUROC ------------------------------------------------------- #
    def centre(seqs_, half):
        o = HALF_MAX - half
        return [s[o:len(s) - o] for s in seqs_]

    remap, names = H.kmer_tables(K)
    Pk = H.kmer_matrix(centre(P_seq, KMER_HALF), K, remap, len(names))
    results = {}
    for tag, negs, src in (("ATAC-unbound", A_m, A_src), ("genomic", G_m, G_src)):
        Nk = H.kmer_matrix(centre(negs, KMER_HALF), K, remap, len(names))
        au = H.auroc_columns(Pk[src], Nk)
        results[tag] = au
        order = np.argsort(-au)
        log(f"\n=== top 15 {K}-mers, CUT&RUN summits vs {tag} "
            f"(matched, {2*KMER_HALF+1} bp) ===")
        for j in order[:15]:
            log(f"  {names[j]}/{H.rc(names[j])}  AUROC {au[j]:.4f}   "
                f"pos {Pk[src][:,j].mean():.3f}  neg {Nk[:,j].mean():.3f}")
        log(f"  [AUROC min {au.min():.4f}  median {np.median(au):.4f}  "
            f"max {au.max():.4f}]")
        log(f"--- MYT1L words vs {tag} ---")
        rank = {names[j]: p + 1 for p, j in enumerate(order)}
        for w in [CANON, "AAAGT", "AGTTT", "AACTT"]:
            cw = min(w, H.rc(w))
            j = names.index(cw)
            log(f"  {w:6s} (canon {cw})  AUROC {au[j]:.4f}  "
                f"rank {rank[cw]}/{len(names)}  "
                f"pos {Pk[src][:,j].mean():.3f}  neg {Nk[:,j].mean():.3f}")

    # --- enrichment by strength decile ------------------------------------- #
    dec = np.searchsorted(np.quantile(strength, np.arange(0.1, 1.0, 0.1)),
                          strength)
    for tag, negs, src in (("ATAC-unbound", A_m, A_src), ("genomic", G_m, G_src)):
        log(f"\n=== {CANON} / half-site enrichment by CUT&RUN strength decile "
            f"vs {tag} ===")
        log(" dec      n   medFE    AAGTT_pos  AAGTT_neg   ratio    "
            "AAG_ratio  GTT_ratio")
        for d in range(10):
            pi = np.where(dec == d)[0]
            ni = [k for k, s in enumerate(src) if dec[s] == d]
            if len(pi) < 50 or len(ni) < 50:
                continue
            ps = centre([P_seq[i] for i in pi], KMER_HALF)
            ns = centre([negs[k] for k in ni], KMER_HALF)
            a, b = H.density(ps, CANON), H.density(ns, CANON)
            g1, g2 = H.density(ps, "AAG"), H.density(ns, "AAG")
            t1, t2 = H.density(ps, "GTT"), H.density(ns, "GTT")
            log(f"  {d}  {len(pi):6d}  {np.median(strength[pi]):6.2f}   "
                f"{a:8.3f}  {b:9.3f}  {a/max(b,1e-9):6.3f}    "
                f"{g1/max(g2,1e-9):6.3f}     {t1/max(t2,1e-9):6.3f}")
            decile_rows.append((tag, d, len(pi), float(np.median(strength[pi])),
                                a, b, a / max(b, 1e-9),
                                g1 / max(g2, 1e-9), t1 / max(t2, 1e-9)))

    # --- canonical vs half-site head-to-head (the paper's comparison) ------- #
    # Two scoring functions are reported for the canonical motif:
    #   canonical(AAGTT) -- the COUNT of sites in the window (0,1,2,3,...)
    #   hasAAGTT         -- the BINARY indicator, count > 0
    # The gap between them is exactly the predictive information carried by
    # having more than one site, i.e. the motif-dosage effect.
    log(f"\n=== canonical site-count distribution ({2*COUNT_HALF+1} bp window) ===")
    cw = centre(P_seq, COUNT_HALF)
    cn = centre(A_m, COUNT_HALF)
    pcount = np.array([H.count_word(s, CANON) for s in cw])[A_src]
    ncount = np.array([H.count_word(s, CANON) for s in cn])
    log("  n_sites   CUT&RUN summits      ATAC-unbound (matched)")
    for k in range(0, 6):
        pk_ = (pcount == k) if k < 5 else (pcount >= 5)
        nk_ = (ncount == k) if k < 5 else (ncount >= 5)
        lbl = f"{k}" if k < 5 else "5+"
        log(f"    {lbl:4s}    {pk_.sum():6d} ({100*pk_.mean():5.1f}%)"
            f"        {nk_.sum():6d} ({100*nk_.mean():5.1f}%)")
    log(f"  mean sites/window: positives {pcount.mean():.3f}  "
        f"negatives {ncount.mean():.3f}")
    log(f"  among windows with >=1 site, mean count: "
        f"positives {pcount[pcount>0].mean():.3f}  "
        f"negatives {ncount[ncount>0].mean():.3f}")
    np.savetxt(os.path.join(args.out, f"canonical_counts_{2*COUNT_HALF+1}bp.tsv"),
               np.column_stack([pcount, ncount]), fmt="%d", delimiter="\t",
               header="positive_AAGTT_count\tATACunbound_AAGTT_count",
               comments="")

    log("\n=== canonical vs half-site density: AUROC by window size ===")
    log("    canonical(AAGTT) = AUROC of the site COUNT;  "
        "hasAAGTT = AUROC of presence/absence")
    log(" window   negatives        canonical(AAGTT)  hasAAGTT   "
        + "  ".join(f"half:{h}" for h in HALFSITES))
    for half in SWEEP:
        pw = centre(P_seq, half)
        for tag, negs, src in (("ATAC-unbound", A_m, A_src),
                               ("genomic", G_m, G_src)):
            nw = centre(negs, half)
            pc = np.array([H.count_word(s, CANON) for s in pw])[src]
            nc = np.array([H.count_word(s, CANON) for s in nw])
            row = [H.auroc(pc, nc), H.auroc((pc > 0).astype(float),
                                            (nc > 0).astype(float))]
            for hs in HALFSITES:
                ph = np.array([H.count_word(s, hs) for s in pw])[src]
                nh = np.array([H.count_word(s, hs) for s in nw])
                row.append(H.auroc(ph, nh))
            log(f"  {2*half+1:5d}   {tag:15s}  " +
                "  ".join(f"{v:.4f}" for v in row))
            sweep_rows.append((2 * half + 1, tag) + tuple(row))

    # --- stratified split -------------------------------------------------- #
    def report_split(title, labels, masks, note=None):
        log(f"\n=== {title} ===")
        if note:
            log(note)
        for lab, mask in zip(labels, masks):
            if mask.sum() < 100:
                log(f"  {lab:16s} n={int(mask.sum())} -- too few, skipped")
                continue
            for tag, negs, src in (("ATAC-unbound", A_m, A_src),
                                   ("genomic", G_m, G_src)):
                pi = np.where(mask)[0]
                ni = [k for k, s in enumerate(src) if mask[s]]
                if len(ni) < 100:
                    continue
                ps = centre([P_seq[i] for i in pi], SPLIT_HALF)
                ns = centre([negs[k] for k in ni], SPLIT_HALF)
                a, b = H.density(ps, CANON), H.density(ns, CANON)
                pc = np.array([H.count_word(s, CANON) for s in ps])
                nc = np.array([H.count_word(s, CANON) for s in ns])
                ph = np.array([H.count_word(s, "AAG") for s in ps])
                nh = np.array([H.count_word(s, "AAG") for s in ns])
                log(f"  {lab:16s} vs {tag:14s} n={len(pi):6d}  "
                    f"AAGTT/kb {a:6.3f} vs {b:6.3f} ratio {a/max(b,1e-9):5.3f}"
                    f"   AUROC canon {H.auroc(pc, nc):.4f}"
                    f"  half(AAG) {H.auroc(ph, nh):.4f}")
                split_rows.append((title.split(" split")[0], lab, tag, len(pi),
                                   a, b, a / max(b, 1e-9),
                                   H.auroc(pc, nc), H.auroc(ph, nh)))

    if P_cls is not None:
        cls = np.array(P_cls)
        report_split(
            f"TSS-class split of CUT&RUN summits ({TSS_BED})",
            ["promoter", "proximal", "distal"],
            [cls == "promoter", cls == "proximal", cls == "distal"],
            "    promoter <=1kb, proximal 1-10kb, distal >10kb from any GENCODE "
            "TSS;\n    negatives are matched WITHIN class as well as on GC/repeat")
        log("\n  median distance to nearest TSS: "
            f"summits {np.median(P_dist):.0f} bp")

    isl = np.array([H.is_cpg_island_like(f[0], f[2]) for f in Pf])
    report_split(
        "CpG-island vs non-island split (annotation-free cross-check)",
        ["CpG-island-like", "non-island"], [isl, ~isl],
        f"    Gardiner-Garden on the {2*HALF_MAX+1} bp window; "
        f"{int(isl.sum())}/{len(isl)} ({100*isl.mean():.1f}%) island-like")

    # --- write outputs ----------------------------------------------------- #
    def dump(name, header, rows):
        with open(os.path.join(args.out, name), "w") as fh:
            fh.write(header + "\n")
            for r in rows:
                fh.write("\t".join(str(x) for x in r) + "\n")

    dump("decile_enrichment.tsv",
         "negatives\tdecile\tn\tmedian_fold_enrich\tAAGTT_per_kb_pos\t"
         "AAGTT_per_kb_neg\tAAGTT_ratio\tAAG_ratio\tGTT_ratio", decile_rows)
    dump("window_sweep.tsv",
         "window_bp\tnegatives\tcanonical_count\thas_canonical\t"
         + "\t".join(f"half_{h}" for h in HALFSITES), sweep_rows)
    dump("stratified.tsv",
         "split\tclass\tnegatives\tn\tAAGTT_per_kb_pos\tAAGTT_per_kb_neg\t"
         "AAGTT_ratio\tAUROC_canonical\tAUROC_half_AAG", split_rows)

    with open(os.path.join(args.out, "summary.txt"), "w") as fh:
        fh.write("\n".join(rep_lines) + "\n")
    np.savetxt(os.path.join(args.out, "kmer_auroc.tsv"),
               np.column_stack([results["ATAC-unbound"], results["genomic"]]),
               delimiter="\t", header="kmer_auroc_vs_ATACunbound\tkmer_auroc_vs_genomic",
               comments="")
    with open(os.path.join(args.out, "kmer_names.txt"), "w") as fh:
        fh.write("\n".join(names) + "\n")
    print(f"\nwrote {args.out}/summary.txt, kmer_auroc.tsv, kmer_names.txt")


if __name__ == "__main__":
    main()
