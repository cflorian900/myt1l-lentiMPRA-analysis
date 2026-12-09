"""
make_final_map.py

From BC_ID_corrected.txt (tier 1, >= 3 reads) and
BC_ID_identical_ref_pairs_annotated.tsv, write BC_ID_final.txt:

  1. drop barcodes whose genotype_siblings.py status was CROSS_FAMILY
  2. rename bare (unperturbed) IDs that have perturbed siblings to
     <ID>;(<intact motif positions>). The positions are the union of the
     motif positions named by the siblings; the bare sequence is verified to
     carry the intact site (the sibling's intact 5-mer) at every one of them.
     For the 8 identical-sequence pairs this is exactly the duplicate name.
  3. keep only UNRESOLVED rows of the identical-pair file (drops LOW_COUNT and
     CROSS_FAMILY), apply the same renaming, concatenate, de-duplicate on BC
  4. assert: no barcode with < 3 reads, none CROSS_FAMILY, one ID per BC
"""

import re
import sys
import pandas as pd

MOTIF_LEN = 5


def family_of(i):
	if i.endswith('_shuffled'):
		return i
	return re.split(r'[;_]', i, maxsplit=1)[0]


def positions_in_name(i):
	m = re.search(r';\((.*)\)$', i)
	if m:
		return {int(x) for x in m.group(1).split('_')}
	m = re.search(r';(\d+)$', i)          # ';N' = single site
	if m and m.group(1) != '0':
		return {int(m.group(1))}
	return set()


r = pd.read_csv('Lib2_refseqs.txt', sep='\t')
r.columns = [c.strip() for c in r.columns]
ref = {a.lstrip('>').strip(): s.strip().upper() for a, s in zip(r.ID, r.seq)}

fams = {}
for i in ref:
	fams.setdefault(family_of(i), []).append(i)

rename = {}
for i, s in ref.items():
	if ';' in i or i.endswith('_shuffled'):
		continue
	sibs = [j for j in fams[family_of(i)] if j != i]
	if not sibs:
		continue
	pos = set()
	for j in sibs:
		for p in positions_in_name(j):
			pos.add(p)
			# verify the bare element carries the intact site at p
			if ref[j][p:p + MOTIF_LEN] != s[p:p + MOTIF_LEN]:
				sys.exit('bare %s differs from %s at intact site %d' % (i, j, p))
	rename[i] = '%s;(%s)' % (i, '_'.join(str(p) for p in sorted(pos)))
print('renaming %d bare IDs:' % len(rename))
for k, v in sorted(rename.items()):
	print('  %-28s -> %s%s' % (k, v, '   [identical ref]' if v in ref else ''))

status = pd.read_csv('sibgeno_per_BC.tsv', sep='\t', usecols=['BC', 'status', 'n_reads'])
st = dict(zip(status.BC, status.status))
nr = dict(zip(status.BC, status.n_reads))

main = pd.read_csv('BC_ID_corrected.txt', sep='\t')
n0 = len(main)
main = main[main.BC.map(st) != 'CROSS_FAMILY'].copy()
print('\nBC_ID_corrected.txt: %d rows, %d CROSS_FAMILY dropped -> %d'
      % (n0, n0 - len(main), len(main)))
main['ID'] = main.ID.map(lambda x: rename.get(x, x))

pairs = pd.read_csv('BC_ID_identical_ref_pairs_annotated.tsv', sep='\t')
p0 = len(pairs)
pairs = pairs[~pairs.sibgeno_status.isin(['LOW_COUNT', 'CROSS_FAMILY'])]
print('identical-pair file: %d rows, kept %d (%s)'
      % (p0, len(pairs), pairs.sibgeno_status.value_counts().to_dict()))
pairs = pairs[['BC', 'ID']].assign(ID=lambda d: d.ID.map(lambda x: rename.get(x, x)))
already = pairs.BC.isin(set(main.BC)).sum()

final = pd.concat([main, pairs]).drop_duplicates()
print('concatenated: %d pair rows, %d already present -> %d final rows'
      % (len(pairs), already, len(final)))

assert final.BC.is_unique, 'a barcode carries more than one ID'
assert all(nr[b] >= 3 for b in final.BC), 'single/low-read barcode present'
assert not any(st[b] == 'CROSS_FAMILY' for b in final.BC), 'CROSS_FAMILY present'
assert not set(final.ID) & set(rename), 'un-renamed bare ID present'
final.sort_values('BC').to_csv('BC_ID_final.txt', sep='\t', index=False)
print('wrote BC_ID_final.txt: %d barcodes, %d elements, min reads %d'
      % (len(final), final.ID.nunique(), min(nr[b] for b in final.BC)))
