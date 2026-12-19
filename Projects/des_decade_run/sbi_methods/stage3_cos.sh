#!/bin/bash
# Stage 3a (cosmology): every statistic set, per sample and all four (direct + separate), mixed IA, VMIM k=4 on
# (Om, s8), block PCA 96 for blocks > 256 features (peaks, pdf, minkowski). mom2 / mom3 / mom2+mom3 reuse stage 1-2.
# Writes the command lists; run with xargs -P.
STATS_NEW=("peaks" "pdf" "minkowski" "mom2 peaks" "mom2 pdf" "mom2 minkowski" "mom3 peaks pdf minkowski" "mom2 mom3 peaks pdf minkowski")
SAMPLES=("DESY6" "BFD" "SGC" "NGC" "DESY6 BFD SGC NGC")
: > cmds_3a_comp.txt; : > cmds_3a_inf.txt
for st in "${STATS_NEW[@]}"; do sn=${st// /+}
  for s in "${SAMPLES[@]}"; do n=${s// /+}
    echo "\$PY -u compress.py --samples $s --stats $st --ia mixed --method vmim --targets cos --k 4 --pca 96" >> cmds_3a_comp.txt
    echo "\$PY -u infer.py --comp ${n}__${sn}__mixed__vmim__cos_k4__pca96 --ia mixed --K 3 --threads 4" >> cmds_3a_inf.txt
  done
  echo "\$PY -u infer.py --comp DESY6__${sn}__mixed__vmim__cos_k4__pca96 BFD__${sn}__mixed__vmim__cos_k4__pca96 SGC__${sn}__mixed__vmim__cos_k4__pca96 NGC__${sn}__mixed__vmim__cos_k4__pca96 --ia mixed --K 3 --threads 4 --name J4sep__${sn}__vmim_cos_k4_pca96__npe_mixed_K3" >> cmds_3a_inf.txt
done
for sn in mom2 mom3 mom2+mom3; do
  echo "\$PY -u infer.py --comp DESY6__${sn}__mixed__vmim__cos_k4 BFD__${sn}__mixed__vmim__cos_k4 SGC__${sn}__mixed__vmim__cos_k4 NGC__${sn}__mixed__vmim__cos_k4 --ia mixed --K 3 --threads 4 --name J4sep__${sn}__vmim_cos_k4_pca96__npe_mixed_K3" >> cmds_3a_inf.txt
done
# separate compressions for the stage-2 sets that only exist as direct joint: per-sample mom2+mom3/mom3 exist already.
