#!/bin/bash
# Stage 3b (nuisances): mse_joint compressors with the nuisance-retaining targets ('nuis'), per sample and IA model,
# for mom2, mom2+mom3, all NG, mom2 + all NG; then NPE on parameter groups (infer_nuis.py), per sample and all four
# (separate compressions concatenated).
STATS=("mom2" "mom2 mom3" "mom3 peaks pdf minkowski" "mom2 mom3 peaks pdf minkowski")
: > cmds_3b_comp.txt; : > cmds_3b_inf.txt
for st in "${STATS[@]}"; do sn=${st// /+}
  for ia in nla halo mixed; do
    for s in DESY6 BFD SGC NGC; do
      echo "\$PY -u compress.py --samples $s --stats $st --ia $ia --method mse_joint --targets nuis --pca 96" >> cmds_3b_comp.txt
      echo "\$PY -u infer_nuis.py --comp ${s}__${sn}__${ia}__mse_joint__nuis__pca96 --ia $ia --K 2 --threads 4 --name ${s}__${sn}__${ia}" >> cmds_3b_inf.txt
    done
    echo "\$PY -u infer_nuis.py --comp DESY6__${sn}__${ia}__mse_joint__nuis__pca96 BFD__${sn}__${ia}__mse_joint__nuis__pca96 SGC__${sn}__${ia}__mse_joint__nuis__pca96 NGC__${sn}__${ia}__mse_joint__nuis__pca96 --ia $ia --K 2 --threads 4 --name J4sep__${sn}__${ia}" >> cmds_3b_inf.txt
  done
done
