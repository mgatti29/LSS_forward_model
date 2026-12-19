#!/usr/bin/env bash
# Transfer the frozen reference products (config/reference/v1/) from LADON to CESGA.
#
# These are the per-sample extrema edges and PDF normalisations built by build_reference.py:
#   {DESY6,NGC,SGC,BFD}_extrema_edges.npz
#   {DESY6,NGC,SGC,BFD}_pdf_norm.npz
#   provenance.json
#
# They must be identical across all sites (LADON, CESGA, Hypatia, NERSC).
# Once prepared on LADON, they should also be committed to the git repo.
#
# usage: transfer_reference.sh SOURCE_HOST SOURCE_REF_DIR
#
# Example (from LADON):
#   ./transfer_reference.sh ladon /path/to/LSS_forward_model/Projects/des_decade_run/measure/config/reference/v1
set -euo pipefail

SOURCE="${1:?usage: transfer_reference.sh SOURCE_HOST SOURCE_REF_DIR}"
REMOTE="${2:?usage: transfer_reference.sh SOURCE_HOST SOURCE_REF_DIR}"
LFM="${LFM:-$HOME/research/LSS_forward_model}"
LOCAL="$LFM/Projects/des_decade_run/measure/config/reference/v1"

echo "=== Transfer frozen reference products ==="
echo "source: ${SOURCE}:${REMOTE}"
echo "dest:   ${LOCAL}"
echo ""

mkdir -p "$LOCAL"

rsync -avhP \
    "${SOURCE}:${REMOTE}/" \
    "$LOCAL/"

echo ""
echo "=== Reference products staged ==="
ls -lh "$LOCAL"
