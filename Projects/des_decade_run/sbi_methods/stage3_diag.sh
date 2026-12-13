#!/bin/bash
# Stage 3c: DIAGNOSTICS for the known mock SC problems (never baseline): drop bin-0 features, drop the 3' scale,
# or exclude the flagged (kurtosis-spike) tasks from compressor and NPE training. VMIM k4 cos, mixed IA, PCA 96.
STATS=("mom2" "mom3" "peaks" "pdf" "minkowski" "mom2 mom3 peaks pdf minkowski")
: > cmds_3c_comp.txt; : > cmds_3c_inf.txt
for st in "${STATS[@]}"; do sn=${st// /+}
  for s in DESY6 BFD SGC NGC; do
    for d in "--drop-bin0:__DIAG_nob0:" "--drop-scales 3:__DIAG_no3:" "--drop-flagged:__DIAG_noflag:--drop-flagged"; do
      IFS=: read fl suf ifl <<< "$d"
      echo "\$PY -u compress.py --samples $s --stats $st --ia mixed --method vmim --targets cos --k 4 --pca 96 $fl" >> cmds_3c_comp.txt
      echo "\$PY -u infer.py --comp ${s}__${sn}__mixed__vmim__cos_k4__pca96${suf} --ia mixed --K 3 --threads 4 $ifl" >> cmds_3c_inf.txt
    done
  done
done
