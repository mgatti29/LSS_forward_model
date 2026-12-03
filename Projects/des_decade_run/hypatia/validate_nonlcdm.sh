#!/usr/bin/env bash
# Runs validate_nonlcdm.py (writes manifests/<VAL>/PASSED or FAILED); submitted by campaign_ctl.py once every
# validation simulation has its mocks, then a controller pass so a PASSED gate takes effect at once.
#SBATCH -J ctl_validate
#SBATCH -p CORES40,RCIF,CORES64,SMP
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=40G
#SBATCH -t 01:00:00
#SBATCH --dependency=singleton
#SBATCH -o logs/ctl_validate_%j.out
set -u
HERE=${HERE:-/share/lustre/mgatti/lfm_opt/Projects/des_decade_run/hypatia}
cd "$HERE"
source env.sh
"$PY" validate_nonlcdm.py "${VAL:-val_nonlcdm}"
echo "validation exit $?"
timeout 1500 /usr/bin/python3 campaign_ctl.py --submit --quiet >> logs/ctl.log 2>&1 || echo "controller pass failed"
