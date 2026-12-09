"""Build the plot-label tables used by gene_labels.py.

1) unperturbed_with_motif_gene_names.csv: one row per unperturbed_with_motif element
   with a manuscript-ready gene label.
   Gene names come from ID_GeneName.csv (library design object):
     - exact coordinate match, else
     - the CSV window that fully contains the 594 bp element (CSV lists 95 elements as
       +/-297-298 bp padded windows), else
     - the GENCODE vM25 gene whose TSS lies inside the element (1 element: Khdrbs3).
   Retired histone symbols are updated to their GENCODE vM25 / MGI names.
   Genes covering >1 element get a numeric suffix in `label`, ordered by genomic start.

2) openChrom_labels.csv: open-chromatin controls (openChrom_v3.txt = openChrom_v2.txt
   minus Nfe2l3; OPENCHROM_EXCLUDE is re-applied as a guard) labelled OC_01, OC_02, ...
   in genomic order.

3) boundNoMotif_labels.csv: MYT1L-bound, no-motif controls (unperturbed_noMotif.txt)
   labelled BNM_01, BNM_02, ... in genomic order.

Controls in (2) and (3) are NOT given gene labels: they sit at/near TSSs (GENCODE vM25)
although they were designed as non-promoter / no-motif controls, so a gene symbol would
read as a promoter element. The nearest TSS gene is kept for reference only, and the role
prefix keeps each control class distinct from the bound, with-motif elements.

Run with the TDM env:
  C:/Users/jdlab/AppData/Local/anaconda3/envs/TDM/python.exe build_gene_name_table.py
"""
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
GTF = Path(r"C:\Users\jdlab\Desktop\myt1l\lentiMPRA\sortSeq_all\basic_repsonse_analysis"
           r"\CUTNRUN\genomes\gencode.vM25.basic.annotation.gtf")
OUT = HERE / "unperturbed_with_motif_gene_names.csv"
OPENCHROM_SRC = HERE.parent / "openChrom_v3.txt"
OUT_OC = HERE / "openChrom_labels.csv"
BOUND_NO_MOTIF_SRC = HERE / "unperturbed_noMotif.txt"
OUT_BNM = HERE / "boundNoMotif_labels.csv"
# with_motif element listed in openChrom_v2 (Nfe2l3); it keeps its gene label
OPENCHROM_EXCLUDE = {">chr6:51431477-51432071"}

# anchored so '>chrN:s-e_shuffled' control rows are NOT treated as native elements
COORD = re.compile(r"^>?(chr[^:;\s]+):(\d+)-(\d+)(?:;.*)?$")
# retired histone symbols -> GENCODE vM25 / MGI current symbols
SYMBOL_UPDATES = {"Hist1h3e": "H3c6", "Hist1h4j": "H4c11", "Hist1h3d": "H3c4"}


def coord_key(i):
    """Normalise any element ID to '>chrN:start-end' (drops ';...' suffixes, adds '>')."""
    c, s, e = COORD.match(str(i).strip()).groups()
    return f">{c}:{s}-{e}"


def parse(i):
    c, s, e = COORD.match(str(i).strip()).groups()
    return c, int(s), int(e)


def chrom_order(c):
    x = c[3:]
    return (0, int(x), "") if x.isdigit() else (1, 0, x)


def unperturbed_ids(path):
    """Per locus, the refseq row ID of the unperturbed element: the bare-coordinate row if
    present, else the ';(pos_pos...)' row with the most intact motifs."""
    df = pd.read_csv(path, sep="\t", dtype=str, usecols=["ID"])
    df = df[df.ID.str.match(COORD)].copy()  # skip non-coordinate rows (controls etc.)
    df["key"] = df.ID.map(coord_key)
    out = {}
    for key, g in df.groupby("key"):
        bare = g.ID[~g.ID.str.contains(";")]
        par = g.ID[g.ID.str.contains(r";\(")]
        if len(bare):
            out[key] = bare.iloc[0]
        elif len(par):
            out[key] = max(par, key=lambda x: len(x.split(";", 1)[1].strip("()").split("_")))
    return out


def gencode_tss():
    """chrom -> [(TSS position, gene_name, gene_type)] over all transcripts."""
    tss = defaultdict(list)
    with open(GTF) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.split("\t", 8)
            if f[2] != "transcript":
                continue
            name = re.search(r'gene_name "([^"]+)"', f[8]).group(1)
            gtype = re.search(r'gene_type "([^"]+)"', f[8]).group(1)
            tss[f[0]].append((int(f[3]) if f[6] == "+" else int(f[4]), name, gtype))
    return tss


def tss_dist(p, s, e):
    return 0 if s <= p <= e else min(abs(p - s), abs(p - e))


def build_with_motif(csv, tss):
    raw = [l.strip() for l in open(HERE / "unperturbed_with_motif.txt") if l.strip()]
    exact = dict(zip(csv.key, csv.gene_name))
    windows = [(parse(k), k, g) for k, g in zip(csv.key, csv.gene_name)]
    lib1 = unperturbed_ids(HERE / "Lib1_refseqs.txt")
    lib2 = unperturbed_ids(HERE / "Lib2_refseqs.txt")

    rows = []
    for rid in raw:
        key = coord_key(rid)
        c, s, e = parse(key)
        if key in exact:
            g, src, csv_id = exact[key], "design_csv_exact", key
        else:
            cont = [(w, k, g) for w, k, g in windows if w[0] == c and w[1] <= s and w[2] >= e]
            if cont:
                cont.sort(key=lambda t: abs((t[0][1] + t[0][2]) - (s + e)))
                _, csv_id, g = cont[0]
                src = "design_csv_window"
            else:
                inside = sorted({n for p, n, _ in tss[c] if s <= p <= e})
                if len(inside) != 1:
                    raise ValueError(f"{key}: expected one GENCODE TSS gene, got {inside}")
                g, src, csv_id = inside[0], "gencode_vM25_TSS", ""
        new = SYMBOL_UPDATES.get(g, g)
        # every gene name must have a GENCODE vM25 TSS within 1 kb of its element
        d = min((tss_dist(p, s, e) for p, n, _ in tss[c] if n == new), default=None)
        if d is None or d > 1000:
            raise ValueError(f"{key}: {new} has no GENCODE vM25 TSS within 1 kb (d={d})")
        rows.append(dict(coord_key=key, chrom=c, start=s, end=e, ID_unperturbed_with_motif=rid,
                         ID_lib2_unperturbed=lib2.get(key, ""), ID_lib1_unperturbed=lib1.get(key, ""),
                         gene_name=new, gene_name_design=g if src != "gencode_vM25_TSS" else "",
                         symbol_updated=new != g, name_source=src, design_csv_ID=csv_id,
                         assigned_gene_TSS_dist_bp=d))

    t = pd.DataFrame(rows)
    # unique plot labels: genes covering several elements get _1, _2 ... by genomic start
    t["label"] = t.gene_name
    multi = t.gene_name.duplicated(keep=False)
    t.loc[multi, "label"] = (t[multi].sort_values(["chrom", "start"])
                             .groupby("gene_name").cumcount().add(1).astype(str)
                             .radd(t.loc[multi, "gene_name"] + "_"))
    cols = ["coord_key", "label", "gene_name", "gene_name_design", "symbol_updated", "name_source",
            "ID_unperturbed_with_motif", "ID_lib2_unperturbed", "ID_lib1_unperturbed",
            "design_csv_ID", "chrom", "start", "end", "assigned_gene_TSS_dist_bp"]
    t = t[cols]

    assert len(t) == len(raw) == t.coord_key.nunique(), "one row per element"
    assert t.label.is_unique, "labels must be unique"
    assert (t.ID_lib2_unperturbed != "").all(), "every element has a Lib2 unperturbed row"
    t.to_csv(OUT, index=False)
    print(f"wrote {OUT.name}: {len(t)} rows")
    print(t.name_source.value_counts().to_string())
    print("symbols updated:", t.loc[t.symbol_updated, ["coord_key", "gene_name_design", "gene_name"]].to_string(index=False))
    print("disambiguated labels:", t.loc[multi, ["coord_key", "label"]].to_string(index=False))
    return t


def build_controls(src, out_path, prefix, csv, tss, taken, exclude=frozenset()):
    """Role-labelled control table: PREFIX_01, PREFIX_02, ... in genomic order."""
    ids = [coord_key(l) for l in open(src) if l.strip()]
    dropped = sorted({i for i in ids if i in exclude})
    ids = [i for i in ids if i not in exclude]
    design = dict(zip(csv.key, csv.gene_name))
    rows = []
    for key in sorted(set(ids), key=lambda k: (chrom_order(parse(k)[0]), parse(k)[1])):
        c, s, e = parse(key)
        d, n, gt = min((tss_dist(p, s, e), n, gt) for p, n, gt in tss[c])
        rows.append(dict(coord_key=key, chrom=c, start=s, end=e,
                         gene_name_design=design.get(key, ""), nearest_TSS_gene=n,
                         nearest_TSS_type=gt, nearest_TSS_dist_bp=d))
    t = pd.DataFrame(rows)
    t.insert(1, "label", [f"{prefix}_{i:02d}" for i in range(1, len(t) + 1)])
    clash = set(t.coord_key) & taken
    assert not clash, f"{out_path.name}: elements already labelled elsewhere: {sorted(clash)}"
    t.to_csv(out_path, index=False)
    print(f"\nwrote {out_path.name}: {len(t)} rows from {Path(src).name}"
          + (f" (excluded: {dropped})" if dropped else ""))
    print("  TSS inside element:", int((t.nearest_TSS_dist_bp == 0).sum()),
          "| <=1 kb:", int(((t.nearest_TSS_dist_bp > 0) & (t.nearest_TSS_dist_bp <= 1000)).sum()),
          "| >1 kb:", int((t.nearest_TSS_dist_bp > 1000).sum()))
    return t


def main():
    csv = pd.read_csv(HERE / "ID_GeneName.csv", dtype=str)
    csv["key"] = csv.ID.map(coord_key)
    tss = gencode_tss()
    with_motif = build_with_motif(csv, tss)
    taken = set(with_motif.coord_key)
    oc = build_controls(OPENCHROM_SRC, OUT_OC, "OC", csv, tss, taken, OPENCHROM_EXCLUDE)
    taken |= set(oc.coord_key)
    build_controls(BOUND_NO_MOTIF_SRC, OUT_BNM, "BNM", csv, tss, taken)


if __name__ == "__main__":
    main()
