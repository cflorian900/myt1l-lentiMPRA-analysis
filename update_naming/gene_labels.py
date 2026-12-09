"""Manuscript labels for plotting: element IDs -> gene / OC labels, and sort conditions.

ELEMENTS
Accepts any ID form used in this project and resolves it by genomic coordinate:
  '>chr12:54696137-54696731'            (Lib2 / CSV style)
  '>chr12:54696137-54696731;(320_387)'  (unperturbed_with_motif / motif-combination rows)
  '>chr12:54696137-54696731;0'          (ablated / single-site rows)
  'chr12:54696137-54696731'             (no '>')
  '>chr12:54696137-54696731_shuffled'   (shuffled control -> 'Eapp_shuffled', never bare 'Eapp')
Controls get role labels, not gene names (they sit at/near TSSs, so a gene symbol would
read as a promoter element):
  open chromatin, unbound, no motif  -> 'OC_01', 'OC_02', ...
  MYT1L-bound, no motif              -> 'BNM_01', 'BNM_02', ...

CONDITIONS
  'RFP' -> 'No MYT1L';  'bin1-1'..'bin1-3', 'bin2-1'..'bin2-3' -> 'MYT1L bin 1'..'MYT1L bin 6'
  'bin1-1_rep3' / 'bin2-3_Rep4' -> 'MYT1L bin 1 rep 3' / 'MYT1L bin 6 rep 4'
  other suffixes are kept as-is ('bin1-1_sub1-2' -> 'MYT1L bin 1_sub1-2').
Only a condition token at the START of the string is replaced, so use it on condition
or column names, not on file/directory names.

Usage:
    import sys; sys.path.insert(0, r"...\\claude_code\\update_naming")
    from gene_labels import gene_label, relabel, condition_label, relabel_conditions, CONDITION_ORDER

    ax.set_xticklabels([gene_label(t.get_text()) for t in ax.get_xticklabels()])
    df["label"] = relabel(df["ID"])                       # pandas Series
    df["label"] = relabel(df["ID"], keep_suffix=True)     # 'Eapp;(320_387)'
    df = df.rename(columns=condition_label)               # RFP_rep1 -> No MYT1L rep 1
    long["condition"] = relabel_conditions(long["condition"])
    sns.boxplot(..., order=CONDITION_ORDER)

Element labels are read from unperturbed_with_motif_gene_names.csv and
openChrom_labels.csv (`label` column), so editing that column changes every plot.
IDs/conditions not covered are returned unchanged unless strict=True.
"""
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
TABLES = (HERE / "unperturbed_with_motif_gene_names.csv", HERE / "openChrom_labels.csv",
          HERE / "boundNoMotif_labels.csv")
_COORD = re.compile(r"^\s*>?(chr[^:;\s]+):(\d+)-(\d+)(_shuffled)?(;.*)?\s*$")


# ---------------------------------------------------------------- elements
def coord_key(element_id):
    """'>chrN:start-end' for any project ID form (incl. shuffled controls), else None."""
    m = _COORD.match(str(element_id))
    return f">{m.group(1)}:{m.group(2)}-{m.group(3)}" if m else None


@lru_cache(maxsize=None)
def label_map(column="label"):
    """dict coord_key -> `column` (e.g. 'label' or 'gene_name'), over all label tables
    that have that column."""
    out = {}
    for path in TABLES:
        if not path.exists():
            continue
        t = pd.read_csv(path, dtype=str)
        if column not in t:
            continue
        clash = set(out) & set(t.coord_key)
        if clash:
            raise ValueError(f"{path.name}: elements already labelled by another table: {sorted(clash)}")
        out.update(zip(t.coord_key, t[column]))
    return out


def gene_label(element_id, keep_suffix=False, strict=False, column="label"):
    m = _COORD.match(str(element_id))
    lab = label_map(column).get(coord_key(element_id)) if m else None
    if lab is None:
        if strict:
            raise KeyError(f"no gene label for {element_id!r}")
        return element_id
    if m.group(4):  # shuffled control: always marked, so it can't pass as the native element
        lab += "_shuffled"
    return lab + (m.group(5) or "").rstrip() if keep_suffix else lab


def relabel(ids, **kw):
    """Vectorised gene_label for a list / pandas Series / Index."""
    if isinstance(ids, (pd.Series, pd.Index)):
        return ids.map(lambda x: gene_label(x, **kw))
    return [gene_label(x, **kw) for x in ids]


# ---------------------------------------------------------------- conditions
CONDITION_LABELS = {"RFP": "No MYT1L",
                    **{f"bin{a}-{b}": f"MYT1L bin {(a - 1) * 3 + b}" for a in (1, 2) for b in (1, 2, 3)}}
CONDITION_ORDER = list(CONDITION_LABELS.values())
_COND = re.compile(r"^(RFP|bin[12]-[123])(?=$|[_\s.])(.*)$", re.S)
_REP = re.compile(r"^[_\s]*rep[_\s]*(\d+)$", re.I)


def condition_label(name, keep_suffix=True, strict=False):
    m = _COND.match(str(name).strip())
    if not m:
        if strict:
            raise KeyError(f"not a sort condition: {name!r}")
        return name
    lab, rest = CONDITION_LABELS[m.group(1)], m.group(2)
    if not keep_suffix or not rest:
        return lab
    r = _REP.match(rest)
    return f"{lab} rep {int(r.group(1))}" if r else lab + rest


def relabel_conditions(names, **kw):
    """Vectorised condition_label for a list / pandas Series / Index."""
    if isinstance(names, (pd.Series, pd.Index)):
        return names.map(lambda x: condition_label(x, **kw))
    return [condition_label(x, **kw) for x in names]
