"""
findBC_streaming.py

Single-pass, streaming replacement for findBC_modified.py.

Memory model
------------
The previous implementation loaded every read sequence into a pandas DataFrame,
duplicated it during a merge with the alignment summary, materialised it again
as a list of lists, then pickled that list into N forked worker processes six
separate times. Peak RSS scaled as
    (total sequence bytes) x (2 for the merge) x (n_workers touched pages)

Every operation in the barcode-finding step is local to a single alignment
record, so nothing requires the full table to be resident. This version streams
the SAM one line at a time and retains only:
    BC_first    : BC -> (ID, mismatch_str)
    BC_counts   : (BC, ID) -> count          [flat, not nested]
    dup_bcs     : set of BCs seen with >1 ID
Peak memory is therefore O(unique barcodes), not O(reads).

Alignment coordinates
---------------------
alignment_genome_start, alignment_genome_end and alignment_length from the
dorado summary are all exactly recoverable from the SAM:
    alignment_genome_start = POS - 1                       (POS is 1-based)
    alignment_length       = reference span of the CIGAR   (M/D/N/=/X)
    alignment_genome_end   = start + length
This was verified against alignment_summary_example.txt (identity holds on every
record, including those with indels). They are therefore derived from the SAM by
default at zero memory cost. Pass --verify-summary <file> to confirm the
identity on a sample of records; the file is read in a bounded stream and closed
immediately.

Usage
-----
    python findBC_streaming.py <ref_seqs.txt> <alignment.sam> [options]

Options
    --min-align-frac F     minimum fraction of the reference the alignment must
                           cover (default 0.90)
    --require-motif-span   additionally require the aligned interval to contain
                           every intact-motif position for the assigned element
    --verify-summary FILE  cross-check derived coordinates against a dorado
                           alignment summary on the first N records
    --verify-n N           number of records to verify (default 10000)
    --write-seq            emit summary_filtered_noLengthFilter_wSeq.txt
                           (streamed to disk, not held in RAM; off by default
                           because it is the single largest output)
    --progress N           print a progress line every N records (default 1e6)
"""

import sys
import os
import re
import time
import gzip
import argparse
import resource
from collections import defaultdict

import pandas as pd
from scipy.stats import hypergeom

from BCseq import find_bc_noMM, find_bc_MM

MOTIF_LEN = 5

CIGAR_RE = re.compile(r'(\d+)([MIDNSHPX=])')
REF_CONSUMING = frozenset('MDN=X')

FWD_UTR = 'TCCCAGCCATTTTAG'
FLANK1 = 'ATAGTTGACCTC'   # 12 nt
FLANK2 = 'AGGACGAGTTAG'
BC_LEN = 15


# ---------------------------------------------------------------------------
# CIGAR handling
# ---------------------------------------------------------------------------

def parse_cigar(cigar_string):
	"""Parse a CIGAR string into [(op, length), ...]."""
	return [(op, int(l)) for l, op in CIGAR_RE.findall(cigar_string)]


def cigar_ref_span(cigar_ops):
	"""Number of REFERENCE bases consumed (M, D, N, =, X)."""
	return sum(l for op, l in cigar_ops if op in REF_CONSUMING)


def mismatch_positions_ref(cigar_ops, ref_start, ref_end):
	"""
	0-based REFERENCE coordinates of alignment discrepancies.

	Walks the CIGAR with an explicit reference cursor initialised at ref_start.
	Emits:
	    I   -> the reference position immediately 3' of the insertion point
	    D/N -> every deleted reference position
	    X   -> every mismatched position (only if extended CIGARs are present;
	           minimap2/dorado emit 'M' by default)
	S, H and P consume neither reference nor a discrepancy coordinate.

	Positions outside [ref_start, ref_end) are dropped: a discrepancy outside
	the aligned interval is not an observation.
	"""
	pos = []
	ref = ref_start

	for op, l in cigar_ops:
		if op == 'M' or op == '=':
			ref += l
		elif op == 'X':
			pos.extend(range(ref, ref + l))
			ref += l
		elif op == 'D' or op == 'N':
			pos.extend(range(ref, ref + l))
			ref += l
		elif op == 'I':
			pos.append(ref)

	if not pos:
		return []
	return sorted({p for p in pos if ref_start <= p < ref_end})


# ---------------------------------------------------------------------------
# Reference table
# ---------------------------------------------------------------------------

def load_reference(path):
	"""
	Return (motifIdx, refLen) keyed by SAM RNAME (no leading '>').

	The motif window is MOTIF_LEN wide. The original used range(len(i2)), i.e.
	the length of the intactMotifs *string*, which produced a 4 nt window for
	'(88)' and an 8 nt window per motif for '(88_312)'.
	"""
	ref_seqs = pd.read_csv(path, sep='\t')
	ref_seqs.columns = [c.strip() for c in ref_seqs.columns]

	motifIdx = {}
	refLen = {}
	for i1, i2, s in zip(ref_seqs.ID, ref_seqs.intactMotifs, ref_seqs.seq):
		key = str(i1).lstrip('>').strip()
		refLen[key] = len(str(s).strip())
		i2 = str(i2).strip()
		if len(i2) > 2:
			motifIdx[key] = frozenset(
				int(x) + y
				for x in i2[1:-1].split('_')
				for y in range(MOTIF_LEN)
			)
		else:
			motifIdx[key] = frozenset()

	del ref_seqs
	return motifIdx, refLen


# ---------------------------------------------------------------------------
# Optional verification against the dorado alignment summary
# ---------------------------------------------------------------------------

def verify_against_summary(summary_path, derived, n_check):
	"""
	Confirm that derived (start, end, length) match the dorado summary.

	`derived` maps read_id -> (start, end, length) for a bounded sample of
	records. The summary is streamed and abandoned as soon as the sample is
	exhausted, so nothing large stays resident.
	"""
	opener = gzip.open if summary_path.endswith('.gz') else open
	checked = 0
	mismatched = 0
	examples = []

	with opener(summary_path, 'rt') as fh:
		header = fh.readline().rstrip('\n').split('\t')
		header = [h.strip() for h in header]
		try:
			i_read = header.index('read_id')
			i_start = header.index('alignment_genome_start')
			i_end = header.index('alignment_genome_end')
			i_len = header.index('alignment_length')
		except ValueError:
			print('  [verify] summary is missing a required column; skipping.')
			return

		for line in fh:
			f = line.rstrip('\n').split('\t')
			rid = f[i_read].strip()
			if rid not in derived:
				continue
			got = derived[rid]
			exp = (int(f[i_start]), int(f[i_end]), int(f[i_len]))
			checked += 1
			if got[:2] != exp[:2]:
				mismatched += 1
				if len(examples) < 5:
					examples.append((rid, got, exp))
			if checked >= n_check:
				break

	print('  [verify] %s records cross-checked against %s'
	      % (checked, os.path.basename(summary_path)))
	print('  [verify] coordinate disagreements: %s' % mismatched)
	for rid, got, exp in examples:
		print('  [verify]   %s derived=%s summary=%s' % (rid, got, exp))


# ---------------------------------------------------------------------------
# Main streaming pass
# ---------------------------------------------------------------------------

def stream_sam(sam_path, motifIdx, refLen, min_align_frac,
               require_motif_span, write_seq, progress_every,
               verify_summary, verify_n):
	"""
	One pass over the SAM. Returns the small aggregate structures only.
	"""
	# BC -> [ID, mismatch_str]   (first observation wins, as before)
	BC_first = {}
	# flat (BC, ID) -> count. A nested dict-of-dicts costs an extra dict object
	# (~64 B minimum, typically 200+ B) per barcode; a flat dict with tuple keys
	# is a single table.
	BC_counts = defaultdict(int)
	# BCs observed with more than one ID
	dup_bcs = set()
	# same, restricted to motif-mismatch (discard) reads
	BC_first_discard = {}

	# per-element totals and mismatch-pattern counts for the enrichment test
	total_per_ID = defaultdict(int)
	mm_pattern_counts = defaultdict(int)

	stats = defaultdict(int)
	frac_sum = 0.0

	# bounded sample for optional summary verification
	derived_sample = {} if verify_summary else None

	fh_short = open('discard_shortAlignment.txt', 'w')
	fh_short.write('read_id\tID\taln_start\taln_end\taln_len\tref_len\taln_frac\n')
	fh_discard = open('discard.txt', 'w')
	fh_discard.write('read_id\tID\taln_start\taln_end\tmismatch\n')
	fh_seq = None
	if write_seq:
		fh_seq = open('summary_filtered_noLengthFilter_wSeq.txt', 'w')
		fh_seq.write('BC\tID\tmismatch\tseq\n')

	opener = gzip.open if sam_path.endswith('.gz') else open
	t0 = time.time()

	with opener(sam_path, 'rt') as fh:
		for line in fh:
			if line[0] == '@':
				continue

			# Split only as far as SEQ (field index 9). Splitting the whole
			# line would also materialise QUAL and every SAM tag as separate
			# string objects for every read.
			f = line.split('\t', 10)
			if len(f) < 10:
				continue

			stats['records'] += 1
			read_id = f[0]
			rname = f[2]
			if rname == '*':
				stats['unmapped'] += 1
				continue

			ref_len = refLen.get(rname)
			if ref_len is None:
				stats['ref_not_in_table'] += 1
				continue

			cigar = f[5]
			if cigar == '*':
				stats['no_cigar'] += 1
				continue

			cig_ops = parse_cigar(cigar)
			aln_len = cigar_ref_span(cig_ops)
			aln_start = int(f[3]) - 1          # SAM POS is 1-based
			aln_end = aln_start + aln_len
			aln_frac = aln_len / ref_len
			frac_sum += aln_frac

			if derived_sample is not None and len(derived_sample) < verify_n:
				derived_sample[read_id] = (aln_start, aln_end, aln_len)

			# --- FILTER 1: alignment length ---------------------------------
			if aln_frac < min_align_frac:
				stats['fail_length'] += 1
				fh_short.write('%s\t%s\t%d\t%d\t%d\t%d\t%.4f\n'
				               % (read_id, rname, aln_start, aln_end,
				                  aln_len, ref_len, aln_frac))
				continue

			stats['pass_length'] += 1
			motifs = motifIdx.get(rname, frozenset())

			# --- FILTER 2 (optional): motif span ----------------------------
			is_discard = False
			if require_motif_span and motifs:
				if not all(aln_start <= m < aln_end for m in motifs):
					stats['motif_unspanned'] += 1
					is_discard = True

			# --- mismatch calling in reference coordinates -------------------
			mmPos = mismatch_positions_ref(cig_ops, aln_start, aln_end)
			if not is_discard and mmPos and motifs:
				if any(p in motifs for p in mmPos):
					stats['motif_mismatch'] += 1
					is_discard = True

			mm_str = str(mmPos)
			if is_discard:
				fh_discard.write('%s\t%s\t%d\t%d\t%s\n'
				                 % (read_id, rname, aln_start, aln_end, mm_str))

			# --- barcode --------------------------------------------------
			# seq is f[9]; f[10] (QUAL + tags) is never touched again and is
			# released when the loop rebinds f on the next iteration.
			seq = f[9]

			# The .pyx tests len(seq_data[1]) == 2 for "no mismatch", which is
			# the length of the string '[]'. Passing a bare list made that test
			# true only for reads with exactly two mismatches, so clean reads
			# produced no barcode at all.
			rec = [rname, mm_str, seq]
			hits = find_bc_noMM(rec, FWD_UTR, FLANK1, FLANK2) if not mmPos \
				else find_bc_MM(rec, FWD_UTR, FLANK1, FLANK2)

			if not hits:
				stats['no_barcode'] += 1
				continue

			hit = hits[0]
			bc = hit[2]
			stats['barcoded'] += 1

			# aggregate -- note that hit[3] (the full read) is deliberately
			# not retained anywhere in memory
			prev = BC_first.get(bc)
			if prev is None:
				BC_first[bc] = (rname, mm_str)
				if fh_seq is not None:
					fh_seq.write('%s\t%s\t%s\t%s\n' % (bc, rname, mm_str, seq))
			elif prev[0] != rname:
				dup_bcs.add(bc)

			BC_counts[(bc, rname)] += 1
			total_per_ID[rname] += 1
			if mmPos:
				mm_pattern_counts[(rname, mm_str)] += 1

			if is_discard and bc not in BC_first_discard:
				BC_first_discard[bc] = (rname, mm_str)

			if progress_every and stats['records'] % progress_every == 0:
				rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)
				print('  %d records | %d barcoded | %d unique BC | peak RSS %.2f GB | %.1f min'
				      % (stats['records'], stats['barcoded'], len(BC_first),
				         rss, (time.time() - t0) / 60))
				sys.stdout.flush()

	fh_short.close()
	fh_discard.close()
	if fh_seq is not None:
		fh_seq.close()

	if verify_summary and derived_sample:
		print('\n--- coordinate verification ---')
		verify_against_summary(verify_summary, derived_sample, verify_n)
		derived_sample.clear()

	stats['mean_aln_frac'] = frac_sum / max(stats['records'], 1)

	return (BC_first, BC_counts, dup_bcs, BC_first_discard,
	        total_per_ID, mm_pattern_counts, stats)


# ---------------------------------------------------------------------------
# Mismatch-enrichment test
# ---------------------------------------------------------------------------

def mismatch_enrichment(mm_pattern_counts, total_per_ID, refLen):
	"""
	Hypergeometric test for over-represented mismatch patterns per element.

	Returns the set of 'ID|pos_pos' keys to drop, plus the summary frame.
	"""
	if not mm_pattern_counts:
		print('\nNo mismatch-bearing alignments retained; skipping enrichment.')
		return set(), pd.DataFrame(
			columns=['ID:mismatch', 'count', 'ID', 'total', 'hypergeom_pval'])

	promoter_mm_total = defaultdict(int)
	for (pid, _mm), c in mm_pattern_counts.items():
		promoter_mm_total[pid] += c

	rows = []
	for (pid, mm), c in mm_pattern_counts.items():
		positions = [x for x in mm.strip('[]').replace(' ', '').split(',') if x]
		key = pid + '|' + '_'.join(positions)
		M = refLen.get(pid, 594)          # per-element, not hard-coded
		n = promoter_mm_total[pid]
		N = total_per_ID.get(pid, 0)
		pval = hypergeom.sf(c - 1, M, n, N)
		rows.append({'ID:mismatch': key, 'count': c, 'ID': pid,
		             'total': N, 'hypergeom_pval': pval})

	sumDF = pd.DataFrame(rows).sort_values('ID:mismatch').reset_index(drop=True)
	sumDF.to_csv('hypergeom_summary.txt', sep='\t', index=False)

	drop = set(sumDF.loc[sumDF.hypergeom_pval <= 0.05, 'ID:mismatch'])
	print('There are %s mismatch alignments that are likely real (p <= 0.05).'
	      % len(drop))
	return drop, sumDF


def mm_key(pid, mm_str):
	"""Build the 'ID|pos_pos' key. Must match mismatch_enrichment exactly."""
	positions = [x for x in mm_str.strip('[]').replace(' ', '').split(',') if x]
	if not positions:
		return pid
	return pid + '|' + '_'.join(positions)


# ---------------------------------------------------------------------------

def main():
	ap = argparse.ArgumentParser()
	ap.add_argument('ref_seqs')
	ap.add_argument('sam')
	ap.add_argument('--min-align-frac', type=float, default=0.90)
	ap.add_argument('--require-motif-span', action='store_true')
	ap.add_argument('--verify-summary', default=None)
	ap.add_argument('--verify-n', type=int, default=10000)
	ap.add_argument('--write-seq', action='store_true')
	ap.add_argument('--progress', type=int, default=1000000)
	args = ap.parse_args()

	total_start = time.time()
	print('wd:', os.getcwd())

	motifIdx, refLen = load_reference(args.ref_seqs)
	print('%s reference elements loaded.' % len(refLen))

	print('\n--- streaming %s ---' % args.sam)
	(BC_first, BC_counts, dup_bcs, BC_first_discard,
	 total_per_ID, mm_pattern_counts, stats) = stream_sam(
		args.sam, motifIdx, refLen, args.min_align_frac,
		args.require_motif_span, args.write_seq, args.progress,
		args.verify_summary, args.verify_n)

	print('\n--- alignment length filter (>= %.0f%% of reference) ---'
	      % (args.min_align_frac * 100))
	print('  records read            : %s' % stats['records'])
	print('  unmapped / no CIGAR     : %s' % (stats['unmapped'] + stats['no_cigar']))
	print('  RNAME absent from table : %s' % stats['ref_not_in_table'])
	print('  passing length filter   : %s' % stats['pass_length'])
	print('  failing length filter   : %s' % stats['fail_length'])
	print('  mean aln_frac (all)     : %.3f' % stats['mean_aln_frac'])

	print('\n--- mismatch calling (reference coordinates) ---')
	print('  motif-overlapping mismatch : %s' % stats['motif_mismatch'])
	if args.require_motif_span:
		print('  not spanning all motifs    : %s' % stats['motif_unspanned'])
	print('  no barcode recovered       : %s' % stats['no_barcode'])
	print('  barcoded reads             : %s' % stats['barcoded'])
	print('  unique barcodes            : %s' % len(BC_first))

	if not BC_first:
		sys.exit('No barcodes recovered; nothing further to do.')

	# --- outputs mirroring the original script ----------------------------
	pd.DataFrame(
		[(bc, v[0], v[1]) for bc, v in BC_first.items()],
		columns=['BC', 'ID', 'mismatch']
	).sort_values('BC').to_csv('summary_noLengthFilter.txt', sep='\t', index=False)

	pd.DataFrame(
		[(bc, BC_first[bc][0], BC_first[bc][1]) for bc in sorted(dup_bcs)],
		columns=['BC', 'ID', 'mismatch']
	).to_csv('duplicates_noLengthFilter.txt', sep='\t', index=False)

	pd.DataFrame(
		[(bc, pid, c) for (bc, pid), c in BC_counts.items()],
		columns=['BC', 'ID', 'count']
	).to_csv('counts_noLengthFilter.txt', sep='\t', index=False)

	pd.DataFrame(
		[(bc, v[0]) for bc, v in BC_first_discard.items()],
		columns=['BC', 'ID']
	).sort_values('BC').to_csv('summary_noLengthFilter_discard.txt',
	                           sep='\t', index=False)

	# --- mismatch enrichment ----------------------------------------------
	hgeom_drop, _sumDF = mismatch_enrichment(mm_pattern_counts, total_per_ID, refLen)

	n_pre = len(BC_first)
	for bc in [b for b, v in BC_first.items() if mm_key(v[0], v[1]) in hgeom_drop]:
		del BC_first[bc]
	print('  barcodes dropped by mismatch-enrichment filter: %s'
	      % (n_pre - len(BC_first)))

	# --- duplicate resolution ---------------------------------------------
	# regroup the flat counter only for the barcodes that are actually
	# contested, rather than building a nested dict for every barcode
	contested = defaultdict(dict)
	for (bc, pid), c in BC_counts.items():
		if bc in dup_bcs:
			contested[bc][pid] = c

	rescued, discarded = [], []
	for bc, id_counts in contested.items():
		max_id = max(id_counts, key=id_counts.get)
		max_count = id_counts[max_id]
		ordered = sorted(id_counts.values(), reverse=True)
		ratio = max_count / ordered[1] if len(ordered) > 1 else float('inf')
		rescued.append({
			'BC': bc, 'ID': max_id, 'count': max_count,
			'ratio_to_second': ratio,
			'num_competing_ids': len(id_counts),
			'competing_ids': ','.join('%s(%s)' % (k, v)
			                          for k, v in id_counts.items() if k != max_id)
		})
		for other_id, other_count in id_counts.items():
			if other_id != max_id:
				discarded.append({'BC': bc, 'ID': other_id, 'count': other_count,
				                  'kept_ID': max_id, 'kept_count': max_count})

	rescued_df = pd.DataFrame(rescued)
	if len(rescued_df):
		rescued_df = rescued_df.loc[rescued_df.ratio_to_second >= 10.0]
		rescued_df.to_csv('duplicates_rescued.txt', sep='\t', index=False)
	if discarded:
		pd.DataFrame(discarded).to_csv('duplicates_discarded_assignments.txt',
		                               sep='\t', index=False)

	rescued_ids = dict(zip(rescued_df.BC, rescued_df.ID)) if len(rescued_df) else {}

	final = []
	for bc, (pid, mm) in BC_first.items():
		if bc in dup_bcs:
			keep = rescued_ids.get(bc)
			if keep is None:
				continue
			final.append((bc, keep, mm))
		else:
			final.append((bc, pid, mm))

	final_df = pd.DataFrame(final, columns=['BC', 'ID', 'mismatch']).sort_values('BC')
	final_df.to_csv('summary_filtered_noLengthFilter.txt',
	                columns=['BC', 'ID'], sep='\t', index=False)

	peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)
	print('\nFinal summary:')
	print('  Minimum alignment fraction required : %s' % args.min_align_frac)
	print('  Total unique barcodes found         : %s' % len(BC_first))
	print('  Duplicate barcodes encountered      : %s' % len(dup_bcs))
	print('  Barcodes after duplicate resolution  : %s' % len(final_df))
	print('  Barcodes rescued from duplicates    : %s' % len(rescued_df))
	print('  Peak RSS                            : %.2f GB' % peak)
	print('\nTotal runtime (in minutes): %.2f' % ((time.time() - total_start) / 60))


if __name__ == '__main__':
	main()
