"""
build_corrected_map.py

Build a corrected BC -> element map from genotype_siblings.py output.

Re-calls each barcode from the sibgeno_per_BC.tsv columns, with two changes to
the genotype_siblings.py rules:

1. Cross-family reads. Every barcode carries a ~6.2% background of reads whose
   promoter belongs to another family. Those reads are full length, align
   perfectly, and land on families in proportion to library abundance (PCR
   template switching between promoter and barcode). The fixed 10% cut flagged
   40k barcodes mostly by binomial noise around that background. Here a barcode
   is CROSS_FAMILY only if its cross-family reads exceed the background at
   Bonferroni significance AND make up > 20% of its reads. The rest are judged
   on their dominant-family consensus.
2. Identical references. Lib2_refseqs.txt holds 8 sequences twice under two
   names (bare native ID == all-intact sibling). A barcode compatible only with
   such a pair is PASS; the bare ID is used as the element name and the pair is
   written to <out>_identical_ref_pairs.tsv.

Tiers
    1  PASS on >= 3 reads                               -> <out>.txt
    2  single/double-read barcode, not within 1 substitution of a >= 3-read
       barcode, read uniquely compatible with one sibling (annotated file only)
    -  everything else (annotated file only, with the reason)

Usage
    python build_corrected_map.py <ref_seqs.txt> <sibgeno_per_BC.tsv>
        [--old-map sharedPlusUnique_all.txt] [--current-map summary_filtered_noLengthFilter.txt]
        [--background 0.062] [--min-cross 0.20] [--out BC_ID_corrected]

Outputs
    <out>.txt                      BC, ID   (tier 1 only; drop-in BC/ID file)
    <out>_annotated.tsv            every barcode: tier, call, reason, counts
    <out>_per_ID.tsv               per element: BCs in old / current / corrected
    <out>_identical_ref_pairs.tsv  the duplicate-sequence reference pairs
"""

import re
import argparse
import pandas as pd
from scipy.stats import binom


def family_of(i):
	if not isinstance(i, str) or not i:
		return ''
	if i.endswith('_shuffled'):
		return i
	return re.split(r'[;_]', i, maxsplit=1)[0]


def one_sub_neighbours(s):
	for i in range(len(s)):
		for c in 'ACGT':
			if c != s[i]:
				yield s[:i] + c + s[i + 1:]


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('ref_seqs')
	ap.add_argument('per_bc')
	ap.add_argument('--old-map', default=None)
	ap.add_argument('--current-map', default=None)
	ap.add_argument('--background', type=float, default=0.062)
	ap.add_argument('--min-cross', type=float, default=0.20)
	ap.add_argument('--min-reads', type=int, default=3)
	ap.add_argument('--out', default='BC_ID_corrected')
	args = ap.parse_args()

	r = pd.read_csv(args.ref_seqs, sep='\t')
	r.columns = [c.strip() for c in r.columns]
	ref = {a.lstrip('>').strip(): s.strip().upper() for a, s in zip(r.ID, r.seq)}

	# identical-sequence reference groups
	by_seq = {}
	for i, s in ref.items():
		by_seq.setdefault(s, []).append(i)
	alias = {}
	pairs = []
	for ids in by_seq.values():
		if len(ids) > 1:
			ids = sorted(ids)
			for i in ids:
				alias[i] = ids[0]
			pairs.append((ids[0], ','.join(ids[1:])))
	pd.DataFrame(pairs, columns=['ID_used', 'identical_to']).to_csv(
		args.out + '_identical_ref_pairs.tsv', sep='\t', index=False)
	print('%d identical-sequence reference groups' % len(pairs))

	b = pd.read_csv(args.per_bc, sep='\t', dtype={'current_ID': str})
	b['called_ID'] = b.called_ID.fillna('')

	# --- cross-family test against the chimera background -------------------
	k = b.n_reads - b.n_reads_family
	tested = b.n_reads >= args.min_reads
	alpha = 0.05 / max(int(tested.sum()), 1)
	pval = binom.sf(k - 1, b.n_reads, args.background)
	b['cross_p'] = pval
	cross = tested & (pval < alpha) & (b.cross_family_frac > args.min_cross)

	# --- within-family call from the dominant-family consensus ---------------
	def compat_list(c):
		return [x for x in re.split(r'[,|]', c) if x]

	call, reason = [], []
	for cid, ncomp, nmix in zip(b.called_ID, b.n_compatible, b.n_diag_mixed):
		ids = compat_list(cid)
		if nmix > 0:
			call.append(''); reason.append('MIXED_SIBLINGS')
		elif ncomp == 1:
			call.append(ids[0]); reason.append('PASS')
		elif ncomp > 1 and len({ref[i] for i in ids if i in ref}) == 1:
			call.append(alias.get(ids[0], ids[0])); reason.append('PASS_IDENTICAL_REF')
		elif ncomp > 1:
			call.append(''); reason.append('UNRESOLVED')
		else:
			call.append(''); reason.append('NO_MATCH')
	b['call'] = call
	b['reason'] = reason
	b.loc[cross, 'reason'] = 'CROSS_FAMILY'
	b.loc[cross, 'call'] = ''

	# --- tiers ---------------------------------------------------------------
	hi = set(b.BC[b.n_reads >= args.min_reads])
	low = b.n_reads < args.min_reads
	sat = [low_i and any(x in hi for x in one_sub_neighbours(bc))
	       for bc, low_i in zip(b.BC, low)]
	b['satellite_of_hi_BC'] = sat

	tier = []
	for lo, st, rs in zip(low, sat, b.reason):
		ok = rs in ('PASS', 'PASS_IDENTICAL_REF')
		if not lo:
			tier.append('1' if ok else '-')
		elif st:
			tier.append('-')
		else:
			tier.append('2' if ok else '-')
	b['tier'] = tier
	b.loc[low & b.satellite_of_hi_BC, 'reason'] = 'SATELLITE_1SUB'
	b.loc[b.tier == '-', 'call'] = b.loc[b.tier == '-', 'call'].where(
		b.loc[b.tier == '-', 'reason'] == 'SATELLITE_1SUB', '')
	b['call_family'] = b.call.map(lambda x: family_of(x) if x else '')

	cols = ['BC', 'tier', 'call', 'reason', 'n_reads', 'n_reads_family',
	        'cross_family_frac', 'cross_p', 'family', 'n_diag', 'n_diag_called',
	        'n_diag_mixed', 'n_diag_deleted', 'n_compatible', 'nearest_mm',
	        'called_ID', 'satellite_of_hi_BC', 'current_ID']
	b[cols].to_csv(args.out + '_annotated.tsv', sep='\t', index=False)
	t1 = b[b.tier == '1'][['BC', 'call']].rename(columns={'call': 'ID'})
	t1.sort_values('BC').to_csv(args.out + '.txt', sep='\t', index=False)

	print('\nbarcodes: %d' % len(b))
	print(b.groupby(['tier', 'reason']).agg(BCs=('BC', 'size'),
	                                        reads=('n_reads', 'sum')).to_string())

	# --- per element comparison ---------------------------------------------
	per = pd.DataFrame({'corrected_tier1': t1.ID.value_counts(),
	                    'tier2': b[b.tier == '2'].call.value_counts()})
	maps = {}
	for name, path in (('old', args.old_map), ('current', args.current_map)):
		if path:
			m = pd.read_csv(path, sep='\t', dtype=str)
			m = m[m.BC != 'BC'].drop_duplicates()
			maps[name] = m
			per[name] = m.ID.value_counts()
			ma = m.assign(ID_alias=m.ID.map(lambda x: alias.get(x, x)))
			hit = ma.merge(t1.rename(columns={'ID': 'ID_alias'}), on=['BC', 'ID_alias'])
			per[name + '_confirmed'] = hit.ID.value_counts()
	per = per.fillna(0).astype(int)
	per.index.name = 'ID'
	per.insert(0, 'family', [family_of(i) for i in per.index])
	per.to_csv(args.out + '_per_ID.tsv', sep='\t')

	for name, m in maps.items():
		single = m.groupby('BC').ID.transform('size') == 1
		mm = m[single].merge(b[['BC', 'tier', 'call', 'reason']], on='BC', how='left')
		mm['call'] = mm.call.fillna('')
		mm['ID_alias'] = mm.ID.map(lambda x: alias.get(x, x))
		agree = mm.ID_alias == mm.call
		print('\n%s map: %d BCs (%d listed with >1 ID, excluded)'
		      % (name, m.BC.nunique(), m.BC.nunique() - single.sum()))
		print('  in tier 1, same element : %d' % ((mm.tier == '1') & agree).sum())
		print('  in tier 1, other sibling: %d' % ((mm.tier == '1') & ~agree &
		      (mm.call.map(family_of) == mm.ID.map(family_of))).sum())
		print('  in tier 1, other family : %d' % ((mm.tier == '1') & ~agree &
		      (mm.call.map(family_of) != mm.ID.map(family_of))).sum())
		print('  tier 2                  : %d' % (mm.tier == '2').sum())
		print('  excluded, by reason     :')
		ex = mm[mm.tier == '-']
		for rs, c in ex.reason.value_counts().items():
			print('      %-20s %d' % (rs, c))
		print('  not seen in this run    : %d' % mm.tier.isna().sum())


if __name__ == '__main__':
	main()
