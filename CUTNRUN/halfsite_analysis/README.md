# MYT1L half-site analysis

Does MYT1L CUT&RUN occupancy track the canonical `AAGTT` motif, half-site
density, or neither?

This is a translation of **Recio et al. 2023, *NAR* 51:5006**
([doi:10.1093/nar/gkad320](https://doi.org/10.1093/nar/gkad320)), where Gal4p
occupancy was predicted better by `CGG` half-site density (AUROC 0.96) than by
the canonical PWM (0.86). Gal4p's canonical site is `CGG-N11-CCG`, an inverted
pair of half-sites; MYT1L's is `AAAGTTT` (core `AAGTT`), with structural work
reporting a `GAAAGTT` core plus an auxiliary `GTT` 4 bp 5' — an analogous spaced
arrangement.

The canonical motif was **established empirically, not assumed**: diffing Lib2
parent sequences against their `;0` fully-perturbed children shows the library's
perturbation is `AAG`→`GTA`, i.e. `AAAGTTT` → `AGTATTT`. The same pair is used
in `library_design/7xMotif.txt`.

## Running

```bash
python halfsite_analysis.py
```

Options: `--max-pos` (default 25000), `--genomic-pool` (200000), `--atac-pool`
(80000), `--seed` (0), `--out` (`./results`). A fast smoke test:

```bash
python halfsite_analysis.py --max-pos 3000 --genomic-pool 20000 --atac-pool 12000 --out ./_smoketest
```

Requires `numpy` and `scipy` only. Run with the project's conda env
(`.../anaconda3/envs/TDM/python.exe`); the bare `python` on PATH is the broken
Windows Store stub.

## Files

| file | role |
|---|---|
| `halfsite_analysis.py` | the analysis |
| `halfsite_lib.py` | interval algebra, mm10 access, k-mer matrices, matched sampling |
| `make_plots.py` | figures, from the tidy tables below |
| `results/summary.txt` | full text report (everything printed to stdout) |
| `results/kmer_auroc.tsv` + `kmer_names.txt` | per-5-mer AUROC vs both negative sets |
| `results/canonical_counts_401bp.tsv` | per-window canonical site counts, matched pairs |
| `results/decile_enrichment.tsv` | motif enrichment by CUT&RUN strength decile |
| `results/window_sweep.tsv` | canonical vs half-site AUROC by window size |
| `results/stratified.tsv` | TSS-class and CpG-island splits |
| `figures/fig1..fig6` | PNG + PDF |

Plots (run after the analysis):

```bash
python make_plots.py
```

`fig1` ranked 5-mer AUROCs with `AAGTT` marked; `fig2` enrichment vs peak
strength; `fig3` the canonical-vs-half-site window sweep; `fig4a` site-count
distribution and `fig4b` per-count enrichment; `fig5` the occupancy curve;
`fig6` the stratified comparison.

### 600 bp (MPRA element-length) figures

`figures_600bp/` holds figs 4-9 redrawn with a 601 bp (+/-300 bp) window to
match the MPRA element length; tables go to `results_600bp/`, and
`figures_600bp/figure_notes_600bp.txt` explains the quantities plotted. The
large inputs are not in the Box copy, so point `MYT1L_CUTNRUN` at a directory
that has `Chen_CR_peaks/`, `ATAC_peak_calling_macs3/` and `genomes/`:

```powershell
$env:MYT1L_CUTNRUN = "C:\Users\jdlab\Desktop\myt1l\lentiMPRA\sortSeq_all\basic_repsonse_analysis\CUTNRUN"
python halfsite_analysis.py --max-pos 8000 --call-half 300 --out results_600bp
python motif_position_and_subsets.py --call-half 300 --profile-half 300 --out results_600bp --figdir figures_600bp
python motifless_control_and_ladder.py --call-half 300 --out results_600bp --figdir figures_600bp
python make_plots.py --results results_600bp --out figures_600bp --window 601 --figs 4,5,6
```

`--call-half` sets the window for the site-count table (figs 4-5) and the
stratified split (fig 6); without it the original 401 bp / 201 bp windows are
used. Figs 1-3 do not depend on it and are not redrawn.

### Motif position and the motif-less subset

```bash
python motif_position_and_subsets.py
```

Adds `fig7_motif_position` and `fig8_score_by_motif`, and exports
`motifless_peaks.fa` / `with_motif_peaks.fa` / `peak_motif_status.tsv` /
`motif_offsets.tsv`.

**Read fig7's normalised panel, not the raw one.** Both the summits and the
ATAC-unbound reference dip in `AAGTT` density at their window centre, because
peak centres are GC-richer in general — that dip is not MYT1L-specific. The
top-right panel divides the reference out and is the interpretable track. The
bimodal structure *survives* normalisation, so it is real: canonical sites are
~2.7x enriched in two lobes at +/-110-130 bp from the summit, with a local
minimum (1.64x, still above the 1.43x window median) exactly on the summit.

The lobe separation (~260 bp) is why the AUROC window sweep peaks at 401 bp —
that is the smallest window containing both lobes.

`motifless_peaks.fa` (8,504 summits with no canonical site in +/-200 bp) is the
CUT&RUN counterpart of the MPRA's "bound, no motif" class. The right way to
mine it is discriminative discovery **against `with_motif_peaks.fa`** (STREME,
or MEME `-objfun de`), which asks what distinguishes motif-less bound sites from
motif-containing bound sites — not what makes them distinctive in the abstract.
That framing is what the original single-set MEME run could not provide.

### The occupancy curve (fig5)

Because negatives are matched to positives **1:1**, the design prior is 0.5 and

    P(bound | n sites) = pos_n / (pos_n + neg_n)

is a genuine binding curve on this case-control sample. Under independent,
identical sites with no cooperativity each site multiplies the association
constant, so the **log-odds of binding are linear in n** — which is what the
right-hand panel tests. Curvature there would indicate saturation or
cooperativity; a straight line means the sites act independently.

Note this is occupancy *as a function of site number across loci*, not a
titration against protein concentration. It says nothing directly about
K_d — for that you need the MPRA dose-response.

## Design

**Positives** — Chen lab MYT1L CUT&RUN, 3-way intersect of the WT replicates
(`Chen_CR_peaks/*_wt.q.05_peaks.narrowPeak`), summit-centred. Each reproducible
interval takes its summit from the replicate with the highest signal and its
strength from the mean fold-enrichment across replicates. Stratified into
fold-enrichment deciles.

**Negative A — accessibility-matched.** Adult PFC ATAC WT 3-way intersect,
restricted to regions with no overlap to any CUT&RUN peak (±1 kb). Age- and
tissue-matched. *This is the control the Gal4 paper lacked*, and it is the one
that matters: AT-rich sequence is itself nucleosome-depleted, so without it you
cannot separate "MYT1L prefers this sequence" from "MYT1L is wherever chromatin
is open."

**Negative B — genomic.** Random mm10 windows outside all CUT&RUN and ATAC
peaks (±1 kb).

Both negative sets are then matched to the positives one-for-one on **GC content,
RepeatMasker (soft-mask) fraction, and TSS class** (exact). The repeat matching
is not optional — without it, CA microsatellites and poly-A tracts dominate every
k-mer ranking. The TSS-class matching is exact rather than approximate: a
promoter positive can only draw a promoter negative, and widening on GC/repeat
never crosses a class boundary, so an exhausted stratum reports unmatched
instead of silently borrowing from another class.

### Matching capacity — read this before changing `--max-pos`

Matching **silently degrades** when a candidate pool is smaller than the positive
set: the sampler widens GC bins, negatives drift GC-rich, and every AT-rich word
(`AAGTT` included) is inflated. This actually happened during development — at
`--max-pos 25000` the ATAC-unbound pool (19k) could not absorb the positives,
5,907 went unmatched, negatives came out at GC 0.4921 against positives at
0.4568, and the top-15 filled with `TAAAA`/`AAAAA`/`TTAAA`.

The script now emits `*** WARNING` when |ΔGC| > 0.01 or more than 2% of
positives are unmatched. **Do not quote numbers from a run that warns.**

The binding constraint is the *promoter* stratum: CUT&RUN covers most promoters,
so ATAC-unbound promoter windows are scarce, and random genomic windows land
near a TSS only ~3% of the time. Keep `--max-pos` at roughly 0.6x the smallest
per-stratum pool; 8000 works with the default pool sizes.

## Readouts

1. **k-mer AUROC** — all 512 strand-collapsed 5-mers ranked by AUROC for
   separating summits from each negative set, with the rank of `AAGTT` and its
   constituent words called out. This is the unbiased version of the question:
   it lets the data name the discriminative word rather than assuming it.
2. **Enrichment by strength decile** — `AAGTT`, `AAG`, `GTT` density ratios
   across CUT&RUN fold-enrichment deciles. A real motif enriches more in
   stronger peaks.
3. **Canonical vs half-site head-to-head** — the paper's central comparison,
   AUROC of canonical count / presence versus half-site counts, swept over
   window sizes 101–601 bp.
4. **Promoter-like vs distal split** — annotation-free CpG-island classification
   (Gardiner-Garden: GC > 0.50 and CpG o/e > 0.60) applied to each window, with
   the key statistics recomputed within each class.

## Caveats and provenance

Established by audit on 2026-09-02 — **check provenance before reusing any peak
file in the parent directory**:

- `all_wt_intersected_chr.narrowPeak` (and its `.fasta`) is the **ATAC WT 3-way
  intersect**, not CUT&RUN, despite living in a directory named `CUTNRUN`.
  Reciprocal overlap with the reconstructed ATAC intersect is 1.000/1.000.
  Not used here.
- `all_peaks.narrowPeak` has **unresolved provenance** — it matches neither
  assay cleanly (0.31–0.38 overlap with ATAC replicates, 0.14–0.20 with CUT&RUN
  replicates). Not used here.
- `merged_wt.bed` is **26.5 GB of raw read alignments** (BED6 with Illumina read
  IDs), not peaks. Never load it.
- `genomes/gencode.v50.chr_patch_hapl_scaff.basic.annotation.bed12` is **human
  GRCh38**, not mouse — the GTF header says so, transcript IDs are `ENST…`, and
  chr1 runs to 248.9 Mb. It cannot be used against mm10 data. The promoter/distal
  split therefore uses annotation-free CpG-island criteria. For a
  distance-to-TSS split, obtain **GENCODE vM25**, the last mouse release on
  mm10/GRCm38 (vM26+ moved to mm39).
- `Mall_CR_peak_calling/` (different study, unmatched) has very uneven depth —
  E18_2 (28,759) and P0_3 (26,389) are usable; the adult samples are effectively
  empty (12, 71, 72, 291 peaks). Not used here; available as a developmental
  replication at E18/P0 only.

The CpG-island split is a proxy for promoter/distal, not a substitute for one.
Accessibility matching uses peak *calls*, not quantitative ATAC signal, so it
controls for whether a region is open, not for how open it is.
