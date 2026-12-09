#!/bin/bash
#SBATCH --cpus-per-task=1
#SBATCH --mem=128G
#SBATCH -o sibgeno.out
#SBATCH -e sibgeno.err

cd $1

# usage: sbatch Genotype_siblings.sh <workdir> <ref_seqs.txt> <alignment.sam> [min_align_frac]
# use the same min_align_frac as the Pair_BC.sh run being checked
python genotype_siblings.py $2 $3 \
	--current-map summary_filtered_noLengthFilter.txt \
	--min-align-frac ${4:-0.90} \
	--out-prefix sibgeno
