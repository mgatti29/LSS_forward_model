#!/bin/bash
set -eu
export LFM=/share/lustre/mgatti/lfm_sc
T=/share/lustre/mgatti/des_decade_run_inputs/transfer
cd $T

echo "=== 1. Verify archive checksum ==="
sha256sum -c lpor_v2_hypatia_1f3b2fe3f2.tar.sha256

echo "=== 2. Extract archive ==="
tar -xf lpor_v2_hypatia_1f3b2fe3f2.tar
cd lpor_v2_hypatia_1f3b2fe3f2

echo "=== 3. Verify all file checksums ==="
sha256sum -c SHA256SUMS

echo "=== 4. Deploy SC products ==="
cd $LFM/Projects/des_decade_run/hypatia
source env.sh
mkdir -p $DES_DECADE_SC_PRODUCTS
cp -nv $T/lpor_v2_hypatia_1f3b2fe3f2/sc_products/*.npz $DES_DECADE_SC_PRODUCTS/

echo "=== 5. Verify config files match checkout ==="
cd $T/lpor_v2_hypatia_1f3b2fe3f2
for f in sc_priors.json sc_priors_historical.json decade_fd_mask.json large_inputs.json; do
    if cmp -s config/$f $LFM/Projects/des_decade_run/config/$f; then
        echo "OK   config/$f"
    else
        echo "FAIL config/$f differs from checkout"
    fi
done
for f in campaign_lpor_v2.conf env.sh; do
    if cmp -s config/$f $LFM/Projects/des_decade_run/hypatia/$f; then
        echo "OK   config/$f"
    else
        echo "FAIL config/$f differs from checkout"
    fi
done

echo "=== 6. Run sc_manifest.py verify ==="
cd $LFM/Projects/des_decade_run/hypatia
$PY sc_manifest.py verify 2>&1

echo "=== 7. Full deploy_check ==="
$PY deploy_check.py 2>&1

echo "=== DONE ==="
