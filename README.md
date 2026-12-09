# MYT1L sort-seq lentiMPRA: analysis code

This repository holds the analysis and plotting code for the MYT1L sort-seq lentiMPRA manuscript. It covers everything from barcode count tables to the manuscript figures.

**Code only.** No sequencing data, count tables or intermediate results are included. The only data files are small reference files: element ID lists, element → gene-name labels (see `update_naming/`), three motif PWMs, and the designed element sequences used as the PacBio alignment reference (`pacbio/recount2/Lib2_refseqs.txt`).

Barcode counting is done by a separate counter, which has its own repository. The barcode → element reference it counts against is built by the PacBio pipeline in `pacbio/`; the analysis pipeline here starts from the counter's per-sample count files.

> **Status (initial commit).** The scripts are committed exactly as they were run to produce the manuscript figures. Several still contain absolute Windows paths to the original analysis machine, and must be edited before running elsewhere. See `TODO_cleanup.md` for the planned cleanup.

---

## Layout

```
myt1l-lentiMPRA-analysis/
├── library_design/              MPRA library design (element selection, motif ablations, oligos)
├── pacbio/                      PacBio barcode ↔ element pairing → counting reference
│   └── recount2/                barcode calling, sibling genotyping, final barcode map
├── cutnrun_for_manuscript/      Fig 1 F–L: published MYT1L binding vs expression, and the Fig 1 builder
│   ├── Mall/                    in vitro (Mall et al. 2017)
│   └── combined_panels/         make_figure1.py
├── CUTNRUN/halfsite_analysis/   Fig 1 A–E: MYT1L motif enrichment at in vivo CUT&RUN peaks
├── preprocessing_workflow/      counts → normalized element expression (all downstream inputs)
├── BC_recount2_data/            manuscript analyses and figures (recount2 barcode data)
│   ├── WT/, G527R/              per-genotype RFP → bin step modules
│   ├── dose_response/           Hill dose-response fitting and Hill figures
│   ├── volcano_panels/          per-condition volcano panels
│   └── *.py                     RFP-step / response-class analyses and their figures
├── jess_western/                Jess capillary western quantification (MYT1L protein level)
├── update_naming/               element-ID → gene-name labels and element ID lists
├── fig_style.py                 shared manuscript figure style
├── environment.yml
└── TODO_cleanup.md
```

`fig_style.py` and the ID lists appear in more than one folder, because each script reads the copy next to it. The copies are identical.

---

## Environment

```
conda env create -f environment.yml
conda activate myt1l-mpra
```

The analyses were run with Python 3.9 on Windows. The Hill fitting can use a compiled Cython extension (`dose_response_cy_v3.pyx`). Without it, the script falls back to slower code paths, which use **fewer bootstrap iterations**: 200 with Cython, 50 with Numba, 20 with neither. Build the extension to reproduce the published confidence intervals; see `TODO_cleanup.md`.

Several scripts print Unicode characters. Running them with output redirected on a Windows console needs `set PYTHONIOENCODING=utf-8`.

---

## Run order

Most scripts are organized as Spyder `#%%` cells. Each script's docstring describes its inputs and outputs.

### 0a. Library design: `library_design/myt1l_promoter_lib_design_rnd3.py`

Selects MYT1L-bound promoter elements from the published in vivo data (see *Published data* below), builds the motif-ablation variants and controls, and writes the oligo order. Its input tables and FASTA files (in the original `library_design` folder) are not included.

### 0b. Barcode ↔ element pairing: `pacbio/`

Steps 1–3 and 5 ran on a Linux cluster (SLURM; `findBC_streaming.py` needs the Linux-only `resource` module). Build the Cython helper first: `python setup_BCseq.py build_ext --inplace`.

| Step | Script | Output |
|---|---|---|
| 1 | `pacbio/align_v3.sh` | dorado alignment of the PacBio HiFi reads to `Lib2_refseqs.txt` (fasta), filtered BAM |
| 2 | `recount2/Pair_BC.sh` → `findBC_streaming.py` | per-barcode element calls (`summary_filtered_noLengthFilter*.txt`) |
| 3 | `recount2/Genotype_siblings.sh` → `genotype_siblings.py` | per-read check of the base substitutions that distinguish sibling elements (`sibgeno_*`) |
| 4 | `recount2/build_corrected_map.py` | corrected barcode map (`BC_ID_corrected.txt`) |
| 5 | `recount2/make_final_map.py` | final barcode map (`BC_ID_final.txt`) |
| 6 | `pacbio/analysis_modified_v3.py`, cells through the `Lib2_BC_refseqs_final.txt` write | **counting reference** for the MPRA sequencing (`Lib2_BC_refseqs_final.txt`) |
| 7 | `recount2/analysis_modified_newest.py` | barcodes per element heatmap (`BC_heatmap.pdf`) |

`Lib2_refseqs.txt` is the PacBio alignment reference (designed element sequences); `Lib2_BC_refseqs_final.txt` is the reference the MPRA reads are counted against.

### 0c. Figure 1: `CUTNRUN/halfsite_analysis/` and `cutnrun_for_manuscript/`

- **Panels A–E** (`CUTNRUN/halfsite_analysis/`): see its README. `halfsite_analysis.py` and `motif_position_and_subsets.py` write `results_600bp/`; `make_combined_row.py` draws the panels.
- **Panels F–L** (`cutnrun_for_manuscript/`):
  - in vitro: `Mall/mod_mall_data_w_shrna.py` → `Mall/MallData_analysis_fixed_v3_boxStats.py`;
  - in vivo: `mod_Jiayang_data_affinity_and_elf1_sp1_e14.py` / `_adult_pfc.py` → `myt1l_cr_rnaseq_posthoc_v3.py`. Their output `mod_bed_df_perc_logFC.csv` was renamed to `mod_bed_df_logFC_e14.csv` / `mod_bed_df_logFC_adult_pfc.csv`.
  - The promoter FASTA inputs (`mod_bed_shrna.fa`, `e14_mod_bed.fa`, `adult_pfc_bed_df.fa`) were extracted from mm10 outside these scripts (presumably `bedtools getfasta`); no script here writes them.
- **Assembly:** `cutnrun_for_manuscript/combined_panels/make_figure1.py`. It runs fixed line ranges of the two F–L analysis scripts (`MALL_PREP` / `RNA_PREP` in `make_panels_F_L.py`), so editing those scripts requires updating the ranges.

#### Published data

| Data | Source |
|---|---|
| In vivo MYT1L CUT&RUN and RNA-seq (mouse cortex) | Chen et al., *Neuron* 2021, doi:[10.1016/j.neuron.2021.09.009](https://doi.org/10.1016/j.neuron.2021.09.009) |
| In vitro MYT1L ChIP-seq, overexpression and shRNA RNA-seq | Mall et al., *Nature* 2017, doi:[10.1038/nature21722](https://doi.org/10.1038/nature21722) |

### 1. Preprocessing: `preprocessing_workflow/completeWorkflow_v9_noStrand.py`

Run the cells from the top through the block that writes the Hill-fitting inputs (about line 1034). Edit `COUNTS_DIR` and `SAMPLE_NAMES_FILE` at the top first.

What it does:

1. loads the counts;
2. applies the minimum-barcode and pDNA count filters;
3. computes CPM and per-barcode log2(RNA/DNA);
4. median-collapses barcodes to elements;
5. normalizes to the shuffled controls;
6. runs the basic Kruskal–Wallis response analysis (`basic_response_analysis.py`);
7. writes the per-genotype tables used everywhere downstream (`{G}_Lib2_recount2*.csv`, `*_minimalHill_data.csv`, `*_responsiveFamilies_p0.1.csv`).

G527R is processed with the same workflow; only the input paths and sample names change. The cells after about line 1034 (perturbation, LMM and TDM modeling) are not used in the manuscript, and they import modules that are not part of this repository.

### 2. Protein level: `jess_western/`

The MYT1L concentration used for the dose-response x-axis, `protein_concentrations_for_dose_response_raw_allGenotypes.csv`, is MYT1L ÷ β-actin peak area per sample, from the Jess single-run quantification (`Capillary_Peaks_Area_allGenotypes.csv`).

### 3. Manuscript analyses: `BC_recount2_data/`

| Script | Output |
|---|---|
| `rfp_step_responsive_vs_nonresponsive.py` | core RFP → bin1 step analysis (`nonresponsive_step/results/`); imported by the step figure scripts below |
| `make_step_panels_v4.py` | `fig_step_panels_v4_{a,b,combined}`, `fig_step_classpair_scatters` |
| `make_trajectories_RL_split.py` | `fig_step_trajectories_RLS_split` |
| `q3_v3_per_element_test.py`, `q3_bin5_per_element_test.py` | Q3 direction tests (`nonresponsive_step/results/`) |
| `make_q3_panels_v3.py`, `make_q3_panels_bin5.py` | `Q3_direction_per_element_{v3,bin5}_4panel` |
| `rfp_step_vs_change.py` → `make_figS_step_basal_range.py` | `nonresponsive_step/figures/FigS_step_vs_basal_and_range` (Fig S11) |
| `WT/`, `G527R/rfp_bin_step_analysis.py` → `make_combined_WT_G527R_print.py` | `myt1l_expression_by_type_per_condition_WT_G527R_print` |
| `volcano_panels/render_volcano_panels.py` | `WT_panel`, `G527R_panel` |
| `dose_response/dose_response_FAST_new_shorter.py` | Hill fits (`dose_response_results_noRFP/`), responsive-element Venn diagram |
| `dose_response/make_hill_figures.py` | `hill_fitting_summary_figure`, `hill_edelta_by_motif_count` (redrawn from the saved fits) |
| `dose_response/make_unperturbed_grid.py` | `unperturbed_grid` (redrawn from the saved fits) |

Run `rfp_step_responsive_vs_nonresponsive.py` before the other step and Q3 scripts.

**Data placement.** Each script expects its input tables in its own folder:

- `BC_recount2_data/WT/` and `G527R/`: the preprocessing outputs, including `{G}preNormExp_recount2.csv` (the element table before shuffled normalization) and `basic_response_results/`;
- `BC_recount2_data/dose_response/`: the `_noRFP` responsive-family tables and the protein concentrations.

---

## Element sets

The ID lists in `update_naming/` define the sequence classes used throughout:

- `unperturbed_with_motif.txt`: native MYT1L-bound elements with intact motifs;
- `unperturbed_noMotif.txt`: MYT1L-bound elements without a canonical motif;
- `openChrom_v3.txt`: open-chromatin control elements.

Shuffled controls are identified by the `_shuffled` suffix in element IDs.
