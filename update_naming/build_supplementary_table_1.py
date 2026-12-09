"""Build Supplementary_Table_1.csv: every designed Lib2 element (Lib2_refseqs.txt).

Columns: element_ID (library name), genomic_coordinates, sequence_type, n_motifs, intact_motif_positions,
perturbed_motif_positions, sequence. Missing values are "NA".

Conventions
- Motif positions are 0-based offsets of the AAGTT/AACTT core within the 594 nt
  element, as encoded in the library IDs. Multiple positions are ";"-separated.
- n_motifs = number of intact canonical motifs in the element.
- A family's full site set is the union of intact positions over all its
  variants (plus the sites of a bare-named native element). Perturbed = full
  set minus intact.
- `locus;0` = fully perturbed; `locus;N` = single intact site N (POU1F1;0 is
  the single site at offset 0, confirmed from sequence).
- 8 native elements are in the library twice with identical sequence (bare
  name + positioned name); only the positioned-name row is kept.
- Bare-named elements are bound_no_motif (unperturbed_noMotif.txt) or
  open_chromatin (openChrom_v3.txt); the remaining bare names are native
  with-motif elements whose ID carries no positions (sites read from sequence).
- Controls on those lists that nonetheless carry an AAGTT/AACTT core are
  reported as unperturbed with their sequence-derived motif count.
- CFH / LRIG3 / POU1F1 / RARB are not mm10 loci, so coordinates are NA.
"""
import re
import pandas as pd

def read_list(path):
    return {l.strip().lstrip('>') for l in open(path) if l.strip()}

def scan_cores(seq):
    s = seq.upper()
    return sorted(m.start() for p in ('AAGTT', 'AACTT')
                  for m in re.finditer('(?=%s)' % p, s))

def intact_from_suffix(suffix, seq):
    # ';0' is fully perturbed, except POU1F1 whose first site sits at offset 0:
    # there ';0' is the single-site element (core still present at 0).
    if suffix == '0':
        return [0] if 0 in scan_cores(seq) else []
    return sorted(int(x) for x in suffix.strip('()').split('_') if x)

d = pd.read_csv('Lib2_refseqs.txt', sep='\t', dtype=str, keep_default_na=False)
d['ID'] = d['ID'].str.lstrip('>')
assert d['seq'].str.len().eq(594).all() and not d['ID'].duplicated().any()

bnm = read_list('unperturbed_noMotif.txt')
oc = read_list('openChrom_v3.txt')
assert not (bnm & oc)

d['shuffled'] = d['ID'].str.endswith('_shuffled')
d['base'] = d['ID'].str.replace('_shuffled', '', regex=False).str.split(';').str[0]
d['suffix'] = d['ID'].map(lambda i: i.split(';', 1)[1] if ';' in i else None)
d['bare'] = d['suffix'].isna() & ~d['shuffled']
d['control'] = d['bare'] & d['ID'].isin(bnm | oc)
d['native_bare'] = d['bare'] & ~d['control']

def intact(r):
    if r.suffix is not None:
        return intact_from_suffix(r.suffix, r.seq)
    if r.native_bare or r.control:
        return scan_cores(r.seq)
    return None
d['intact'] = d.apply(intact, axis=1)

fam = {}
for r in d[d['intact'].notna()].itertuples():
    fam.setdefault(r.base, set()).update(r.intact)

def classify(r):
    if r.shuffled:
        return 'shuffled'
    if r.control and not r.intact:
        return 'bound_no_motif' if r.ID in bnm else 'open_chromatin'
    if not r.intact:
        return 'fully_perturbed'
    return 'unperturbed' if set(r.intact) == fam[r.base] else 'partially_perturbed'
d['sequence_type'] = d.apply(classify, axis=1)

fmt = lambda xs: ';'.join(map(str, xs)) if xs else 'NA'
motif_el = d['sequence_type'].isin(['unperturbed', 'partially_perturbed', 'fully_perturbed'])
out = pd.DataFrame({
    'element_ID': d['ID'],
    'genomic_coordinates': d['base'].where(d['base'].str.startswith('chr'), 'NA'),
    'sequence_type': d['sequence_type'],
    'n_motifs': 'NA',
    'intact_motif_positions': 'NA',
    'perturbed_motif_positions': 'NA',
    'sequence': d['seq'].str.upper(),
})
out.loc[d['sequence_type'].isin(['bound_no_motif', 'open_chromatin']), 'n_motifs'] = '0'
out.loc[motif_el, 'n_motifs'] = d.loc[motif_el, 'intact'].map(len).astype(str)
out.loc[motif_el, 'intact_motif_positions'] = d.loc[motif_el, 'intact'].map(fmt)
out.loc[motif_el, 'perturbed_motif_positions'] = d[motif_el].apply(
    lambda r: fmt(sorted(fam[r.base] - set(r.intact))), axis=1)

# Sanity: every listed intact position carries an AAGTT/AACTT core.
for r in d[motif_el].itertuples():
    assert set(r.intact) <= set(scan_cores(r.seq)), r.ID

n0 = len(out)
# Keep the positioned name of each duplicated native (bare names sort last).
out = (out.assign(_bare=d['bare']).sort_values('_bare', kind='stable')
          .drop_duplicates(subset=out.columns.drop('element_ID'))
          .sort_index().drop(columns='_bare').reset_index(drop=True))
print(n0 - len(out), 'exact-duplicate rows dropped')
assert not out['sequence'].duplicated().any()
out.to_csv('Supplementary_Table_1.csv', index=False)
print(out['sequence_type'].value_counts().to_string())
print(len(out), 'rows')
