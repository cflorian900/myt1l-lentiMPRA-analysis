"""Shared helpers for the MYT1L half-site analysis.

Interval handling, mm10 sequence access, k-mer matrices and matched sampling.
Nothing here is specific to a particular peak file -- see halfsite_analysis.py
for the analysis itself.
"""
import collections
import numpy as np

# --------------------------------------------------------------------------- #
# Intervals
# --------------------------------------------------------------------------- #
MAIN = [f"chr{i}" for i in range(1, 20)] + ["chrX"]


def _norm_chrom(c):
    return c if c.startswith("chr") else "chr" + c


def load_narrowpeak(path, want_summit=False):
    """narrowPeak -> {chrom: list of (start, end, signalValue, summit_abs)}.

    MACS narrowPeak columns: chrom start end name score strand
    signalValue pValue qValue summitOffset
    """
    d = collections.defaultdict(list)
    with open(path) as fh:
        for ln in fh:
            f = ln.split()
            if len(f) < 3 or not f[1].isdigit():
                continue
            c = _norm_chrom(f[0])
            s, e = int(f[1]), int(f[2])
            sig = float(f[6]) if len(f) > 6 else 0.0
            summit = s + int(f[9]) if (want_summit and len(f) > 9) else (s + e) // 2
            d[c].append((s, e, sig, summit))
    for c in d:
        d[c].sort()
    return dict(d)


def to_index(peaks):
    """{chrom: [(s,e,...)]} -> {chrom: (starts, ends)} with intervals merged."""
    out = {}
    for c, v in peaks.items():
        iv = sorted((x[0], x[1]) for x in v)
        m = []
        for a, b in iv:
            if m and a <= m[-1][1]:
                m[-1][1] = max(m[-1][1], b)
            else:
                m.append([a, b])
        out[c] = (np.array([a for a, b in m]), np.array([b for a, b in m]))
    return out


def pad_index(idx, pad):
    return {c: (np.maximum(s - pad, 0), e + pad) for c, (s, e) in idx.items()}


def n_intervals(idx):
    return sum(len(v[0]) for v in idx.values())


def total_bp(idx):
    return sum(int((v[1] - v[0]).sum()) for v in idx.values())


def contains(idx, chrom, pos):
    """Is a single point inside any interval?  idx must be merged+sorted."""
    if chrom not in idx:
        return False
    s, e = idx[chrom]
    i = np.searchsorted(s, pos, "right") - 1
    return i >= 0 and pos < e[i]


def contains_vec(idx, chrom, pos):
    """Vectorised point-in-interval test."""
    out = np.zeros(len(pos), bool)
    if chrom not in idx:
        return out
    s, e = idx[chrom]
    i = np.searchsorted(s, pos, "right") - 1
    ok = i >= 0
    out[ok] = pos[ok] < e[i[ok]]
    return out


def intersect_all(idx_list):
    """Intervals present in EVERY index (the bedops -i equivalent)."""
    chroms = set(idx_list[0])
    for i in idx_list[1:]:
        chroms &= set(i)
    out = {}
    for c in sorted(chroms):
        cur = list(zip(*idx_list[0][c]))
        for nxt in idx_list[1:]:
            s, e = nxt[c]
            new = []
            for a, b in cur:
                lo = np.searchsorted(e, a, "right")
                hi = np.searchsorted(s, b, "left")
                for k in range(lo, hi):
                    x, y = max(a, s[k]), min(b, e[k])
                    if y > x:
                        new.append((x, y))
            cur = new
            if not cur:
                break
        if cur:
            out[c] = (np.array([a for a, b in cur]),
                      np.array([b for a, b in cur]))
    return out


# --------------------------------------------------------------------------- #
# mm10 access (faidx, one chromosome at a time -- far faster than many seeks)
# --------------------------------------------------------------------------- #
class Genome:
    def __init__(self, fa):
        self.fa = fa
        self.idx = {}
        for ln in open(fa + ".fai"):
            c, L, off, ll, lb = ln.split()[:5]
            self.idx[c] = (int(L), int(off), int(ll), int(lb))
        self._cur = (None, None)

    def length(self, c):
        return self.idx[c][0]

    def chrom(self, c):
        """Whole chromosome as a str, cached one at a time."""
        if self._cur[0] == c:
            return self._cur[1]
        L, off, ll, lb = self.idx[c]
        nbytes = (L // ll) * lb + (L % ll) + 8
        with open(self.fa, "rb") as fh:
            fh.seek(off)
            seq = fh.read(nbytes).decode().replace("\n", "")[:L]
        self._cur = (c, seq)
        return seq


# --------------------------------------------------------------------------- #
# Sequence composition
# --------------------------------------------------------------------------- #
def comp(seq):
    """(GC fraction, RepeatMasker-lowercase fraction, CpG obs/exp)."""
    n = len(seq)
    u = seq.upper()
    g, c = u.count("G"), u.count("C")
    cpg = u.count("CG")
    oe = (cpg * n / (g * c)) if g and c else 0.0
    rep = sum(1 for ch in seq if ch.islower()) / n
    return (g + c) / n, rep, oe


def is_cpg_island_like(gc, oe):
    """Gardiner-Garden / Frommer criteria, applied to a short window."""
    return gc > 0.50 and oe > 0.60


# --------------------------------------------------------------------------- #
# TSS annotation (GENCODE BED12)
# --------------------------------------------------------------------------- #
def load_tss_bed12(path):
    """BED12 -> {chrom: sorted array of TSS positions}.

    TSS is the 5' end: chromStart for '+', chromEnd for '-'.  All transcripts
    are used (GENCODE 'basic' already drops fragmentary models), so a gene with
    several TSSs contributes each of them.
    """
    d = collections.defaultdict(list)
    with open(path) as fh:
        for ln in fh:
            f = ln.split()
            if len(f) < 6 or not f[1].isdigit():
                continue
            d[f[0]].append(int(f[1]) if f[5] == "+" else int(f[2]))
    return {c: np.unique(np.array(v)) for c, v in d.items()}


def dist_to_tss(tss, chrom, pos):
    """Distance from each pos to the nearest TSS on that chromosome."""
    pos = np.asarray(pos)
    if chrom not in tss or len(tss[chrom]) == 0:
        return np.full(len(pos), np.inf)
    t = tss[chrom]
    i = np.searchsorted(t, pos)
    lo = np.abs(pos - t[np.clip(i - 1, 0, len(t) - 1)])
    hi = np.abs(t[np.clip(i, 0, len(t) - 1)] - pos)
    return np.minimum(lo, hi).astype(float)


def tss_class(d, promoter=1000, proximal=10000):
    """'promoter' | 'proximal' | 'distal' from a distance-to-TSS."""
    if d <= promoter:
        return "promoter"
    if d <= proximal:
        return "proximal"
    return "distal"


# --------------------------------------------------------------------------- #
# k-mers
# --------------------------------------------------------------------------- #
_MAP = np.full(256, -1, np.int64)
for _i, _ch in enumerate("ACGT"):
    _MAP[ord(_ch)] = _i
    _MAP[ord(_ch.lower())] = _i


def _rc_code(code, k):
    r = 0
    for _ in range(k):
        r = r * 4 + (3 - (code & 3))
        code >>= 2
    return r


def kmer_tables(k):
    canon = np.array([min(i, _rc_code(i, k)) for i in range(4 ** k)])
    uniq = np.unique(canon)
    cidx = {u: i for i, u in enumerate(uniq)}
    remap = np.array([cidx[canon[i]] for i in range(4 ** k)])
    names = ["".join("ACGT"[(u >> (2 * (k - 1 - j))) & 3] for j in range(k))
             for u in uniq]
    return remap, names


def kmer_matrix(seqs, k, remap, n_out):
    M = np.zeros((len(seqs), n_out), np.int16)
    for i, s in enumerate(seqs):
        a = _MAP[np.frombuffer(s.encode(), np.uint8)]
        ok = a >= 0
        if not ok.all():
            a = np.where(ok, a, 0)
        n = len(a) - k + 1
        if n <= 0:
            continue
        code = np.zeros(n, np.int64)
        for j in range(k):
            code = code * 4 + a[j:j + n]
        if not ok.all():
            bad = ~np.lib.stride_tricks.sliding_window_view(ok, k).all(1)
            code = code[~bad]
        if code.size:
            np.add.at(M[i], remap[code], 1)
    return M


def rc(w):
    return w.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def count_word(seq, w):
    """Occurrences of w on either strand, overlapping allowed."""
    u = seq.upper()
    r = rc(w)
    n = 0
    start = 0
    while True:
        i = u.find(w, start)
        if i < 0:
            break
        n += 1
        start = i + 1
    if r != w:
        start = 0
        while True:
            i = u.find(r, start)
            if i < 0:
                break
            n += 1
            start = i + 1
    return n


def density(seqs, w):
    """Occurrences per kb across a list of sequences."""
    n = sum(count_word(s, w) for s in seqs)
    tot = sum(len(s) for s in seqs)
    return 1000.0 * n / max(tot, 1)


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def auroc(pos_vals, neg_vals):
    """Rank-based AUROC, ties handled by midranks."""
    from scipy import stats as _st
    n1, n2 = len(pos_vals), len(neg_vals)
    if n1 == 0 or n2 == 0:
        return np.nan
    r = _st.rankdata(np.concatenate([pos_vals, neg_vals]))
    return (r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n2)


def auroc_columns(P, N):
    from scipy import stats as _st
    n1, n2 = P.shape[0], N.shape[0]
    X = np.vstack([P, N]).astype(np.float64)
    out = np.empty(X.shape[1])
    for j in range(X.shape[1]):
        r = _st.rankdata(X[:, j])
        out[j] = (r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n2)
    return out


def match_on_composition(pos_feats, pool_feats, pool_items, rng,
                         gc_bins=25, rep_bins=5,
                         pos_strata=None, pool_strata=None):
    """Draw one background item per positive, matched on (GC, repeat) bin.

    If `pos_strata` / `pool_strata` are given, matching is additionally EXACT on
    the stratum (e.g. TSS class): a promoter positive can only draw a promoter
    negative.  Widening on GC/repeat never crosses a stratum boundary, so a
    stratum whose pool is exhausted reports unmatched rather than silently
    borrowing from another.

    Returns (items, index_of_positive_matched, n_unmatched).
    """
    def cell(f, st):
        return (st,
                min(int(f[0] * gc_bins), gc_bins - 1),
                min(int(f[1] * rep_bins), rep_bins - 1))

    if pos_strata is None:
        pos_strata = [""] * len(pos_feats)
    if pool_strata is None:
        pool_strata = [""] * len(pool_items)

    buckets = collections.defaultdict(list)
    for it, f, st in zip(pool_items, pool_feats, pool_strata):
        buckets[cell(f, st)].append(it)
    for v in buckets.values():
        rng.shuffle(v)

    out, src, miss = [], [], 0
    for i, (f, st) in enumerate(zip(pos_feats, pos_strata)):
        cl = cell(f, st)
        got = None
        if buckets[cl]:
            got = buckets[cl].pop()
        else:
            done = False
            for dg in range(1, gc_bins):
                for dr in (0, 1, -1, 2, -2):
                    for sgn in (1, -1):
                        c2 = (cl[0], cl[1] + sgn * dg, cl[2] + dr)
                        if buckets.get(c2):
                            got = buckets[c2].pop()
                            done = True
                            break
                    if done:
                        break
                if done:
                    break
        if got is None:
            miss += 1
            continue
        out.append(got)
        src.append(i)
    return out, np.array(src, int), miss
