#!/bin/bash
set -eu
export LFM=/share/lustre/mgatti/lfm_sc
cd $LFM/Projects/des_decade_run/hypatia
source env.sh
echo "=== Environment ==="
echo "LFM=$LFM"
echo "PY=$PY"
echo "DES_DECADE_SC_PRODUCTS=$DES_DECADE_SC_PRODUCTS"
echo "DES_DECADE_INPUTS=$DES_DECADE_INPUTS"
echo "=== deploy_check ==="
$PY deploy_check.py 2>&1
