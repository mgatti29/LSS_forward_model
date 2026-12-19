#!/usr/bin/env bash
# Transfer one LCDM simulation from Hypatia to CESGA Lustre scratch.
#
# Transfers ONLY the final galaxy shear mocks and parameter files:
#   mock_*.npy, nuisance_*.npy, IA_params_*.npy, mocks_done.json,
#   delta_b_1024_*.npy, sys_baryo_*.npy, z_values.txt, sims_parameters.txt
#
# Excludes: density shells, CMB maps, halo catalogues, FoF, intermediate products.
# Source files on Hypatia are NEVER deleted.
#
# usage: transfer_sim.sh HYPATIA_HOST REMOTE_SIM_DIR [LOCAL_DIR]
#
# Example (uses SSH config alias 'hypatia' -> ProxyJump via zuserver1.star.ucl.ac.uk):
#   ./transfer_sim.sh hypatia /share/lustre/mgatti/mocks/runsW/run001
#
# LCDM simulations: runsW and runsX. File list on Hypatia:
#   /share/lustre/mgatti/mocks/lcdm_WX_files.txt (802 completed simulations)
#
# Run from dtn.srv.cesga.es for best bandwidth:
#   ssh dtn "bash -l $PWD/transfer_sim.sh hypatia ..."
set -euo pipefail

HYPATIA_HOST="${1:?usage: transfer_sim.sh HYPATIA_HOST REMOTE_SIM_DIR [LOCAL_DIR]}"
REMOTE_SIM="${2:?usage: transfer_sim.sh HYPATIA_HOST REMOTE_SIM_DIR [LOCAL_DIR]}"
LUSTRE="${LUSTRE:?LUSTRE not set — run from a CESGA login/compute node}"
LOCAL_DIR="${3:-$LUSTRE/mocks/$(basename "$(dirname "$REMOTE_SIM")")/$(basename "$REMOTE_SIM")}"

echo "=== CESGA ← Hypatia transfer ==="
echo "source:  ${HYPATIA_HOST}:${REMOTE_SIM}"
echo "dest:    ${LOCAL_DIR}"
echo ""

mkdir -p "$LOCAL_DIR"

# Include only mock products, parameter files and metadata
# Exclude everything else (density shells, halos, CMB, fof, tarballs)
START=$(date +%s)
rsync -avhP --stats \
    --include='mock_*.npy' \
    --include='nuisance_*.npy' \
    --include='IA_params_*.npy' \
    --include='mocks_done.json' \
    --include='delta_b_1024_*.npy' \
    --include='sys_baryo_*.npy' \
    --include='z_values.txt' \
    --include='sims_parameters.txt' \
    --include='CLASS_*.txt' \
    --exclude='*' \
    "${HYPATIA_HOST}:${REMOTE_SIM}/" \
    "$LOCAL_DIR/"
ELAPSED=$(($(date +%s) - START))

echo ""
echo "=== Transfer complete in ${ELAPSED} s ==="
du -sh "$LOCAL_DIR"
ls -lh "$LOCAL_DIR"

# Record transfer metadata
cat > "$LOCAL_DIR/transfer_meta.json" <<EOF
{
  "source_host": "$HYPATIA_HOST",
  "source_path": "$REMOTE_SIM",
  "local_path": "$LOCAL_DIR",
  "elapsed_s": $ELAPSED,
  "timestamp": "$(date -Iseconds)",
  "files": $(ls "$LOCAL_DIR" | wc -l)
}
EOF
