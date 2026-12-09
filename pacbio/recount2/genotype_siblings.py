"""
genotype_siblings.py

Per-read sibling genotyping and per-barcode consensus for the Lib2 PacBio
barcode-element pairing.

Why
---
findBC_streaming.py takes mismatch positions from the CIGAR only. dorado /
minimap2 emit 'M' for both matches and mismatches, so base substitutions are
invisible to it -- and substitutions are the ONLY thing distinguishing the
members of a family (same coordinates, different MYT1L motif ablations; most
sibling pairs differ by 3 bp = one AAG->GTA site). The aligner's choice of
reference is therefore never checked. This script checks it.

Method
------
1. Families are defined from the reference IDs (text before the first ';' or
   '_'; '*_shuffled' IDs are their own family). All members of a family are the
   same length and differ only by substitutions, so a reference coordinate means
   the same thing in every sibling.
2. Diagnostic positions = reference positions where at least two members of the
   family differ.
3. For every primary, mapped, barcoded read the CIGAR is walked against the
   reference it was aligned to and the read base is recorded at each diagnostic
   position ('-' deleted, 'N' not covered or base quality < --min-bq). That
   string is the read's genotype. Each read is scored against every sibling
   (mismatches at called diagnostic positions) -> best sibling, margin.
4. Reads are pooled per barcode. Per diagnostic position a pileup consensus is
   called (top base >= --min-site-frac of informative reads). The consensus is
   matched against the siblings:
       PASS            exactly one sibling compatible with every called position
       UNRESOLVED      >1 sibling compatible (some diagnostic positions uncalled)
       NO_MATCH        no sibling matches the consensus (novel combination:
                       recombinant clone / synthesis error / misreference)
       MIXED_SIBLINGS  >=1 position with a real minority base (>= --min-minor
                       reads): the barcode is attached to >1 sibling
       CROSS_FAMILY    > --max-cross-frac of reads aligned to another family
       LOW_COUNT       fewer than --min-reads reads (call reported, tentative)
5. Optionally compared to the current map (summary_filtered_noLengthFilter.txt).

Barcode extraction is identical to findBC_streaming.py / BCseq.pyx: exactly one
FWD_UTR occurrence, FLANK1 and FLANK2 present, 15 nt between them.

Usage
-----
    python genotype_siblings.py <ref_seqs.txt> <alignment.sam[.gz]> [options]

Options
    --current-map FILE    summary_filtered_noLengthFilter.txt to compare against
    --min-align-frac F    minimum aligned fraction of the reference (0.90)
    --min-bq Q            mask read bases below this Phred quality (20)
    --min-reads N         reads needed for a non-LOW_COUNT call (3)
    --min-site-frac F     consensus fraction to call a position (0.90)
    --min-minor N         minority reads at a position to call MIXED (2)
    --max-cross-frac F    max fraction of reads in other families (0.10)
    --no-per-read         skip the (large) per-read output
    --families FILE       only genotype reads aligned to these families
                          (one family name per line, e.g. chrX:98937393-98937987)
    --out-prefix P        output prefix (sibgeno)
    --progress N          progress line every N records (1e6)

Outputs
-------
    <P>_families.tsv          family, members, diagnostic positions
    <P>_per_read.tsv.gz       one row per barcoded read
    <P>_per_BC.tsv            one row per barcode: consensus call + status
    <P>_per_ID.tsv            per element: BCs in current map vs new PASS calls
    <P>_report.txt            summary counts
"""

import sys
import os
import re
import gzip
import time
import argparse
from bisect import bisect_left
from collections import defaultdict, Counter

FWD_UTR = 'TCCCAGCCATTTTAG'
FLANK1 = 'ATAGTTGACCTC'   # 12 nt, 3' end of the UTR
FLANK2 = 'AGGACGAGTTAG'
BC_LEN = 15

CIGAR_RE = re.compile(r'(\d+)([MIDNSHPX=])')
SKIP_FLAGS = 0x4 | 0x100 | 0x800   # unmapped, secondary, supplementary


def family_of(i):
	if i.endswith('_shuffled'):
		return i
	return re.split(r'[;_]', i, maxsplit=1)[0]


# ---------------------------------------------------------------------------
# Reference / families
# ---------------------------------------------------------------------------

def load_reference(path):
	"""ID -> sequence. Same parsing as findBC_streaming.load_reference."""
	ref = {}
	with open(path) as fh:
		header = [h.strip() for h in fh.readline().rstrip('\n').split('\t')]
		i_id, i_seq = header.index('ID'), header.index('seq')
		for line in fh:
			f = line.rstrip('\n').split('\t')
			if len(f) <= max(i_id, i_seq):
				continue
			ref[f[i_id].lstrip('>').strip()] = f[i_seq].strip().upper()
	return ref


class Family(object):
	__slots__ = ('name', 'members', 'diag', 'sib_geno', 'cache')

	def __init__(self, name, members, ref):
		self.name = name
		self.members = sorted(members)
		lens = {len(ref[m]) for m in self.members}
		if len(lens) != 1:
			sys.exit('Family %s has members of different lengths %s; positional '
			         'genotyping assumes substitution-only siblings.' % (name, lens))
		L = lens.pop()
		self.diag = [p for p in range(L)
		             if len({ref[m][p] for m in self.members}) > 1]
		self.sib_geno = {m: ''.join(ref[m][p] for p in self.diag)
		                 for m in self.members}
		self.cache = {}

	def score(self, g):
		"""Return {member: mismatches over called positions} for genotype g."""
		hit = self.cache.get(g)
		if hit is not None:
			return hit
		res = {}
		for m, s in self.sib_geno.items():
			mm = 0
			for a, b in zip(g, s):
				if a != b and a != 'N' and a != '-':
					mm += 1
			res[m] = mm
		if len(self.cache) > 200000:
			self.cache.clear()
		self.cache[g] = res
		return res


def build_families(ref):
	groups = defaultdict(list)
	for i in ref:
		groups[family_of(i)].append(i)
	fams = {f: Family(f, m, ref) for f, m in groups.items()}
	id2fam = {i: fams[family_of(i)] for i in ref}
	return fams, id2fam


# ---------------------------------------------------------------------------
# Read-level helpers
# ---------------------------------------------------------------------------

def find_bc(seq):
	if seq.count(FWD_UTR) != 1:
		return None
	i1 = seq.find(FLANK1)
	i2 = seq.find(FLANK2)
	if i1 < 0 or i2 < 0:
		return None
	bc = seq[i1 + 12:i2]
	return bc if len(bc) == BC_LEN else None


def read_genotype(cigar, pos0, seq, qual, diag, min_bq):
	"""
	Read base at each diagnostic reference position.
	'-' = deleted in the read, 'N' = not covered or below min_bq.
	Returns (genotype, aligned reference span).
	"""
	out = ['N'] * len(diag)
	use_q = qual != '*'
	q = r = 0
	r = pos0
	span = 0
	for l, op in CIGAR_RE.findall(cigar):
		l = int(l)
		if op in 'M=X':
			if diag:
				k = bisect_left(diag, r)
				while k < len(diag) and diag[k] < r + l:
					qi = q + diag[k] - r
					if not use_q or ord(qual[qi]) - 33 >= min_bq:
						out[k] = seq[qi]
					k += 1
			q += l
			r += l
			span += l
		elif op in 'DN':
			if diag:
				k = bisect_left(diag, r)
				while k < len(diag) and diag[k] < r + l:
					out[k] = '-'
					k += 1
			r += l
			span += l
		elif op in 'IS':
			q += l
		# H, P consume nothing
	return ''.join(out), span


# ---------------------------------------------------------------------------
# Streaming pass
# ---------------------------------------------------------------------------

def stream(args, ref, fams, id2fam):
	# bc -> family name -> Counter(genotype -> reads)
	store = defaultdict(lambda: defaultdict(Counter))
	# bc -> Counter(aligned ID)
	aln_votes = defaultdict(Counter)
	stats = Counter()

	fh_read = None
	if not args.no_per_read:
		fh_read = gzip.open(args.out_prefix + '_per_read.tsv.gz', 'wt')
		fh_read.write('read_id\tBC\taligned_ID\tfamily\tn_diag\tn_called\t'
		              'aligned_mm\tbest_ID\tn_tied\tbest_mm\tsecond_mm\t'
		              'mapq\taln_frac\tAS\taln_start\taln_end\tgenotype\n')

	opener = gzip.open if args.sam.endswith('.gz') else open
	t0 = time.time()
	with opener(args.sam, 'rt') as fh:
		for line in fh:
			if line[0] == '@':
				continue
			f = line.rstrip('\n').split('\t')
			if len(f) < 11:
				continue
			stats['records'] += 1
			if args.progress and stats['records'] % args.progress == 0:
				print('  %d records | %d genotyped | %d BCs | %.1f min'
				      % (stats['records'], stats['genotyped'], len(store),
				         (time.time() - t0) / 60))
				sys.stdout.flush()

			flag = int(f[1])
			if flag & SKIP_FLAGS:
				stats['skip_flag'] += 1
				continue
			rname, cigar = f[2], f[5]
			fam = id2fam.get(rname)
			if fam is None or cigar == '*':
				stats['skip_ref'] += 1
				continue
			if args.families is not None and fam.name not in args.families:
				stats['skip_family'] += 1
				continue
			seq, qual = f[9], f[10]

			bc = find_bc(seq)
			if bc is None:
				stats['no_barcode'] += 1
				continue

			g, span = read_genotype(cigar, int(f[3]) - 1, seq, qual,
			                        fam.diag, args.min_bq)
			aln_frac = span / float(len(ref[rname]))
			if aln_frac < args.min_align_frac:
				stats['fail_length'] += 1
				continue
			stats['genotyped'] += 1

			store[bc][fam.name][g] += 1
			aln_votes[bc][rname] += 1

			if fh_read is not None:
				AS = ''
				for t in f[11:]:
					if t.startswith('AS:i:'):
						AS = t[5:]
						break
				n_called = sum(1 for c in g if c != 'N' and c != '-')
				if fam.diag:
					sc = fam.score(g)
					best_mm = min(sc.values())
					tied = sorted(m for m, v in sc.items() if v == best_mm)
					rest = sorted(sc.values())
					second = rest[len(tied)] if len(rest) > len(tied) else ''
					aligned_mm = sc[rname]
				else:
					best_mm, tied, second, aligned_mm = 0, [rname], '', 0
				best = rname if rname in tied else tied[0]
				pos0 = int(f[3]) - 1
				fh_read.write('%s\t%s\t%s\t%s\t%d\t%d\t%d\t%s\t%d\t%d\t%s\t%s\t%.4f\t%s\t%d\t%d\t%s\n'
				              % (f[0], bc, rname, fam.name, len(fam.diag), n_called,
				                 aligned_mm, best, len(tied), best_mm, second,
				                 f[4], aln_frac, AS, pos0, pos0 + span, g or '.'))

	if fh_read is not None:
		fh_read.close()
	return store, aln_votes, stats


# ---------------------------------------------------------------------------
# Per-barcode consensus
# ---------------------------------------------------------------------------

def consensus(fam, geno_counts, args):
	"""
	Column-wise pileup over the reads of one barcode within one family.
	Returns (consensus string, n_called, n_mixed, n_del).
	"""
	n = len(fam.diag)
	cons = []
	n_called = n_mixed = n_del = 0
	for i in range(n):
		col = Counter()
		for g, c in geno_counts.items():
			b = g[i]
			if b != 'N':
				col[b] += c
		depth = sum(col.values())
		if depth == 0:
			cons.append('N')
			continue
		ranked = col.most_common()
		top_b, top_c = ranked[0]
		minor = ranked[1][1] if len(ranked) > 1 else 0
		if top_c / float(depth) >= args.min_site_frac:
			if top_b == '-':
				n_del += 1
				cons.append('N')
			else:
				n_called += 1
				cons.append(top_b)
		else:
			if minor >= args.min_minor:
				n_mixed += 1
			cons.append('N')
	return ''.join(cons), n_called, n_mixed, n_del


def call_bcs(store, aln_votes, fams, current, args):
	rows = []
	for bc, by_fam in store.items():
		fam_reads = {fn: sum(c.values()) for fn, c in by_fam.items()}
		n_reads = sum(fam_reads.values())
		dom = max(fam_reads, key=fam_reads.get)
		cross = 1.0 - fam_reads[dom] / float(n_reads)
		fam = fams[dom]
		gc = by_fam[dom]

		# per-read votes for best sibling within the dominant family
		votes = Counter()
		if fam.diag:
			for g, c in gc.items():
				sc = fam.score(g)
				b = min(sc.values())
				tied = sorted(m for m, v in sc.items() if v == b)
				if len(tied) == 1:
					votes[tied[0]] += c
				elif len({fam.sib_geno[m] for m in tied}) == 1:
					votes['|'.join(tied)] += c
				else:
					votes['TIE'] += c
		else:
			votes[fam.members[0]] += fam_reads[dom]
		top_vote, top_vote_n = votes.most_common(1)[0]

		cons, n_called, n_mixed, n_del = consensus(fam, gc, args)
		if fam.diag:
			sc = fam.score(cons)
			# compatible = no mismatch at any called position
			compat = sorted(m for m, v in sc.items() if v == 0)
			nearest_mm = min(sc.values())
			nearest = sorted(m for m, v in sc.items() if v == nearest_mm)
		else:
			compat, nearest_mm, nearest = list(fam.members), 0, list(fam.members)

		# Lib2_refseqs.txt carries some sequences twice under two names (the
		# bare native ID and its all-intact sibling). Those cannot be told
		# apart, so they are one allele: report both names joined by '|'.
		same_seq = len(compat) > 1 and len({fam.sib_geno[m] for m in compat}) == 1
		if len(compat) == 1:
			called = compat[0]
		elif same_seq:
			called = '|'.join(compat)
		elif compat:
			called = ','.join(compat)
		else:
			called = ','.join(nearest)

		if n_reads < args.min_reads:
			status = 'LOW_COUNT'
		elif cross > args.max_cross_frac:
			status = 'CROSS_FAMILY'
		elif n_mixed > 0:
			status = 'MIXED_SIBLINGS'
		elif len(compat) == 1 or same_seq:
			status = 'PASS'
		elif len(compat) > 1:
			status = 'UNRESOLVED'
		else:
			status = 'NO_MATCH'

		cur = current.get(bc, '') if current is not None else ''
		if current is None or not cur:
			agree = 'NA'
		elif cur == called or cur in called.split('|'):
			agree = 'same'
		elif family_of(cur) == dom:
			agree = 'other_sibling'
		else:
			agree = 'other_family'

		top_aln, top_aln_n = aln_votes[bc].most_common(1)[0]
		rows.append((bc, status, called, dom, n_reads, fam_reads[dom],
		             '%.4f' % cross, len(fam.diag), n_called, n_mixed, n_del,
		             len(compat), nearest_mm, cons,
		             top_vote, top_vote_n, top_aln, top_aln_n,
		             len(aln_votes[bc]), cur, agree))
	rows.sort()
	return rows


BC_COLS = ['BC', 'status', 'called_ID', 'family', 'n_reads', 'n_reads_family',
           'cross_family_frac', 'n_diag', 'n_diag_called', 'n_diag_mixed',
           'n_diag_deleted', 'n_compatible', 'nearest_mm', 'consensus',
           'top_vote_ID', 'top_vote_reads', 'top_aligned_ID',
           'top_aligned_reads', 'n_aligned_IDs', 'current_ID', 'vs_current']


# ---------------------------------------------------------------------------

def load_current(path):
	cur = {}
	with open(path) as fh:
		header = fh.readline().rstrip('\n').split('\t')
		i_bc, i_id = header.index('BC'), header.index('ID')
		for line in fh:
			f = line.rstrip('\n').split('\t')
			cur[f[i_bc]] = f[i_id]
	return cur


def write_outputs(rows, fams, current, stats, args):
	P = args.out_prefix
	with open(P + '_per_BC.tsv', 'w') as fh:
		fh.write('\t'.join(BC_COLS) + '\n')
		for r in rows:
			fh.write('\t'.join(str(x) for x in r) + '\n')

	with open(P + '_families.tsv', 'w') as fh:
		fh.write('family\tn_members\tn_diag\tdiag_positions\n')
		for fn in sorted(fams):
			fm = fams[fn]
			fh.write('%s\t%d\t%d\t%s\n' % (fn, len(fm.members), len(fm.diag),
			                               ','.join(map(str, fm.diag))))

	ix = {c: i for i, c in enumerate(BC_COLS)}
	status_bc = Counter(r[ix['status']] for r in rows)
	status_reads = Counter()
	for r in rows:
		status_reads[r[ix['status']]] += r[ix['n_reads']]

	# per element
	per_id = defaultdict(Counter)
	for r in rows:
		if r[ix['status']] == 'PASS':
			per_id[r[ix['called_ID']]]['new_PASS'] += 1
		cur = r[ix['current_ID']]
		if cur:
			per_id[cur]['current'] += 1
			if r[ix['status']] == 'PASS':
				if cur in r[ix['called_ID']].split('|'):
					per_id[cur]['current_confirmed'] += 1
				else:
					per_id[cur]['current_reassigned_away'] += 1
					per_id[r[ix['called_ID']]]['gained_from_other'] += 1
			else:
				per_id[cur]['current_not_PASS'] += 1
	if current is not None:
		seen = set(r[ix['BC']] for r in rows)
		for bc, i in current.items():
			if bc not in seen:
				per_id[i]['current'] += 1
				per_id[i]['current_not_seen'] += 1
	id_cols = ['current', 'current_confirmed', 'current_reassigned_away',
	           'current_not_PASS', 'current_not_seen', 'new_PASS',
	           'gained_from_other']
	with open(P + '_per_ID.tsv', 'w') as fh:
		fh.write('ID\tfamily\t' + '\t'.join(id_cols) + '\n')
		for i in sorted(per_id):
			fh.write('%s\t%s\t%s\n' % (i, family_of(i),
			         '\t'.join(str(per_id[i][c]) for c in id_cols)))

	lines = []
	lines.append('records read          : %d' % stats['records'])
	lines.append('skipped (flag)        : %d' % stats['skip_flag'])
	lines.append('skipped (ref/CIGAR)   : %d' % stats['skip_ref'])
	lines.append('skipped (--families)  : %d' % stats['skip_family'])
	lines.append('no barcode            : %d' % stats['no_barcode'])
	lines.append('fail aln length       : %d' % stats['fail_length'])
	lines.append('genotyped reads       : %d' % stats['genotyped'])
	lines.append('barcodes              : %d' % len(rows))
	lines.append('')
	lines.append('status            BCs        reads')
	for s in ['PASS', 'LOW_COUNT', 'UNRESOLVED', 'NO_MATCH',
	          'MIXED_SIBLINGS', 'CROSS_FAMILY']:
		lines.append('%-15s %8d %12d' % (s, status_bc[s], status_reads[s]))
	if current is not None:
		lines.append('')
		lines.append('vs current map (%d BCs):' % len(current))
		for s in ['PASS', 'LOW_COUNT', 'UNRESOLVED', 'NO_MATCH',
		          'MIXED_SIBLINGS', 'CROSS_FAMILY']:
			c = Counter(r[ix['vs_current']] for r in rows
			            if r[ix['status']] == s and r[ix['current_ID']])
			lines.append('  %-15s same %8d | other_sibling %6d | other_family %6d'
			             % (s, c['same'], c['other_sibling'], c['other_family']))
		seen = set(r[ix['BC']] for r in rows)
		lines.append('  current BCs not seen here: %d'
		             % sum(1 for bc in current if bc not in seen))
		lines.append('  new PASS BCs absent from current map: %d'
		             % sum(1 for r in rows if r[ix['status']] == 'PASS'
		                   and not r[ix['current_ID']]))
	txt = '\n'.join(lines)
	print('\n' + txt)
	with open(P + '_report.txt', 'w') as fh:
		fh.write(txt + '\n')


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('ref_seqs')
	ap.add_argument('sam')
	ap.add_argument('--current-map', default=None)
	ap.add_argument('--min-align-frac', type=float, default=0.90)
	ap.add_argument('--min-bq', type=int, default=20)
	ap.add_argument('--min-reads', type=int, default=3)
	ap.add_argument('--min-site-frac', type=float, default=0.90)
	ap.add_argument('--min-minor', type=int, default=2)
	ap.add_argument('--max-cross-frac', type=float, default=0.10)
	ap.add_argument('--no-per-read', action='store_true')
	ap.add_argument('--families', default=None,
	                help='file of family names (one per line); other reads are skipped')
	ap.add_argument('--out-prefix', default='sibgeno')
	ap.add_argument('--progress', type=int, default=1000000)
	args = ap.parse_args()

	t0 = time.time()
	print('wd:', os.getcwd())
	ref = load_reference(args.ref_seqs)
	fams, id2fam = build_families(ref)
	multi = [f for f in fams.values() if len(f.members) > 1]
	print('%d references, %d families (%d with >1 member, %d diagnostic '
	      'positions in total)' % (len(ref), len(fams), len(multi),
	                               sum(len(f.diag) for f in multi)))
	current = load_current(args.current_map) if args.current_map else None
	if args.families:
		with open(args.families) as fh:
			args.families = {l.strip() for l in fh if l.strip()}
		unknown = args.families - set(fams)
		if unknown:
			sys.exit('unknown families in --families: %s' % sorted(unknown))
		print('restricted to %d families' % len(args.families))

	store, aln_votes, stats = stream(args, ref, fams, id2fam)
	rows = call_bcs(store, aln_votes, fams, current, args)
	write_outputs(rows, fams, current, stats, args)
	print('\nTotal runtime (min): %.2f' % ((time.time() - t0) / 60))


if __name__ == '__main__':
	main()
