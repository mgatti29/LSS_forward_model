#!/bin/bash
# Stage 3g (2026-12-13, user request): nuisance-retaining compressors + group NPEs for each individual statistic
# (mom3, peaks, pdf, mom2+peaks, mom2+pdf; minkowski and mom2+minkowski are in stage3_nuis_mink.sh), NLA and halo
# IA training separately, per sample.  Same settings as stage3_nuis.sh (mse_joint, targets nuis, pca96, K=2).
STATS=("mom3" "peaks" "pdf" "mom2 peaks" "mom2 pdf")
: > cmds_3g_comp.txt; : > cmds_3g_inf.txt
for st in "${STATS[@]}"; do sn=${st// /+}
  for ia in nla halo; do
    for s in DESY6 BFD SGC NGC; do
      echo "\$PY -u compress.py --samples $s --stats $st --ia $ia --method mse_joint --targets nuis --pca 96" >> cmds_3g_comp.txt
      echo "\$PY -u infer_nuis.py --comp ${s}__${sn}__${ia}__mse_joint__nuis__pca96 --ia $ia --K 2 --threads 4 --name ${s}__${sn}__${ia}" >> cmds_3g_inf.txt
    done
  done
done
