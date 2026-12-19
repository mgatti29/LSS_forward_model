#!/bin/bash
# Stage 3f (2026-12-13, user request): nuisance-retaining compressors + group NPEs for Minkowski functionals alone and
# mom2+Minkowski, same settings as stage3_nuis.sh (mse_joint, targets nuis, pca96, K=2), per sample and J4sep.
STATS=("minkowski" "mom2 minkowski")
: > cmds_3f_comp.txt; : > cmds_3f_inf.txt
for st in "${STATS[@]}"; do sn=${st// /+}
  for ia in nla halo mixed; do
    for s in DESY6 BFD SGC NGC; do
      echo "\$PY -u compress.py --samples $s --stats $st --ia $ia --method mse_joint --targets nuis --pca 96" >> cmds_3f_comp.txt
      echo "\$PY -u infer_nuis.py --comp ${s}__${sn}__${ia}__mse_joint__nuis__pca96 --ia $ia --K 2 --threads 4 --name ${s}__${sn}__${ia}" >> cmds_3f_inf.txt
    done
    echo "\$PY -u infer_nuis.py --comp DESY6__${sn}__${ia}__mse_joint__nuis__pca96 BFD__${sn}__${ia}__mse_joint__nuis__pca96 SGC__${sn}__${ia}__mse_joint__nuis__pca96 NGC__${sn}__${ia}__mse_joint__nuis__pca96 --ia $ia --K 2 --threads 4 --name J4sep__${sn}__${ia}" >> cmds_3f_inf.txt
  done
done
