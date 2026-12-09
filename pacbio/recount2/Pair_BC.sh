#!/bin/bash
#SBATCH --cpus-per-task=1
#SBATCH --mem=128G
#SBATCH -o BCseq.out
#SBATCH -e BCseq.err

cd $1

# usage: findBC_modified.py <ref_seqs.txt> <alignment.sam> <alignment_summary.txt> [min_align_frac]
python findBC_streaming.py $2 $3 --min-align-frac $4 --require-motif-span --write-seq
