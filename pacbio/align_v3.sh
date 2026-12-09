#!/bin/bash
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH -o bam_align.out
#SBATCH -e bam_align.err
set -euo pipefail

eval $(spack load --sh samtools@1.13)

cd $1
data=$2            # file prefix without extension
ref=Lib2_refseqs.fasta
out=bam_alignment
mkdir -p ${out}
# mkdir bam_alignment

source /ref/jdlab/software/CF_conda/etc/profile.d/conda.sh
conda activate ont

# dorado aligner -t 14 --mm2-preset --emit-summary -o bam_alignment/${data}.filtered.bam ${ref} ${data}.bam

dorado aligner -t 14 ${ref} ${data}.bam \
  | samtools view -@ 2 -b -F2308 -x fi -x fp -x ri -x rp -x ip -x pw \
      -o ${out}/${data}.filtered.bam -

# Unsorted alignments stream to stdout -> filter in one pass -> single BAM.
# -F 2308 = 4 (unmapped) + 256 (secondary) + 2048 (supplementary)
# dorado aligner -t 14 --mm2-preset -x map-hifi ${ref} ${data}.bam \
#   | samtools view -@ 2 -b -F2308 -x fi -x fp -x ri -x rp -x ip -x pw \
#       -o ${out}/${data}.filtered.bam -

# conda deactivate

# Per-reference counts (replaces idxstats, which needs a sorted + indexed BAM)
# samtools view -@ 12 ${out}/${data}.filtered.bam \
#   | awk -F'\t' '{c[$3]++} END{for(k in c) print k"\t"c[k]}' \
#   | sort -k1,1 > "$out/${data}.counts.txt"