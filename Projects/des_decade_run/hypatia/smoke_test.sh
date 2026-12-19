#!/usr/bin/env bash
# Benchmark / smoke test on Hypatia: one simulation from the tarballs (FoF + lightcone extraction), the three stages:
# IA halo lightcone, baryonification of both draws + kappa_CMB, mocks of baryon draw 0 / rotation 0 (all samples,
# halo IA + NLA); output in a scratch directory (not the simulation).  SC prescription SC_PRESCRIPTION (default
# production: lpor_v2 + DECADE C0.3, needs the SC products staged in $DES_DECADE_SC_PRODUCTS; historical: the campaign
# started before 2026-12-18).
# Timings per stage and peak RSS: OUT/{prep,baryons,mocks}_done.json and the job log.
#
# usage: sbatch -p PART -N1 -n1 -c CORES --mem=MEM smoke_test.sh SUITE RUN_DIR
#SBATCH -J dd_smoke
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 12:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
set -euo pipefail
suite="${1:?usage: smoke_test.sh SUITE RUN_DIR}"
sim="${2:?usage: smoke_test.sh SUITE RUN_DIR}"
TAR_ROOT=${TAR_ROOT:-/share/gowerst/ucapwhi/GowerStreetExtendedSims/runs${suite}}
OUT=${OUT:-/share/lustre/mgatti/des_decade_smoke/runs${suite}_$(basename "$sim")}
source "${LFM:-/share/lustre/mgatti/LSS_forward_model}/Projects/des_decade_run/hypatia/env.sh"   # not dirname $0: sbatch runs a spool copy
cd "$LFM/Projects/des_decade_run"

# staged inputs present (sizes from config/large_inputs.json; cat_BFD, the full BFD catalogue, is not used)
"$PY" - <<'PY'
import json, os
from pathlib import Path
stage = Path(os.environ['DES_DECADE_INPUTS'])
files = json.loads(Path('config/large_inputs.json').read_text())['files']
bad = [f"{k}: {v['file']}" for k, v in files.items() if k != 'cat_BFD' and
       (not (stage/v['file']).exists() or (stage/v['file']).stat().st_size != v['size'])]
assert not bad, f'missing or wrong size in {stage}: {bad}'
print('staged inputs OK')
# SC products of the production prescription (sc_removal_*.npz, decade_fd03_mask_*.npz): size and sha256
import hashlib
spec = json.loads(Path('config/large_inputs.json').read_text())['sc_products']
prod = Path(os.environ.get(spec['env']) or spec['source_dir'])
def sha(f):
    h = hashlib.sha256()
    with open(f, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()
bad = [n for n, v in spec['files'].items() if not (prod/n).exists() or (prod/n).stat().st_size != v['size']
       or sha(prod/n) != v['sha256']]
if bad and os.environ.get('SC_PRESCRIPTION', 'production') != 'historical':
    raise SystemExit(f'SC products missing or wrong in {prod}: {bad}')
print(f'SC products in {prod}:', 'OK' if not bad else f'missing {bad} (historical prescription: not needed)')
PY
mkdir -p "$OUT"
id="smoke/runs${suite}/$(basename "$sim")"
common=(--sim-id "$id" --nproc "${SLURM_CPUS_PER_TASK:-$(nproc)}" --sc-prescription "${SC_PRESCRIPTION:-production}")
tars=(--fof-tar "$TAR_ROOT/$(basename "$sim").fof.tar.gz" --lightcone-tar "$TAR_ROOT/$(basename "$sim").tar.gz")

# 1. prep (FoF extraction, IA halo lightcone) -- extracted files deleted, IA lightcone kept for steps 2 and 3
start=$(date +%s)
"$PY" -u make_mocks.py "$sim" --out "$OUT" --stage prep "${tars[@]}" --cleanup "${common[@]}"
echo "prep wall $(( $(date +%s) - start )) s; temporary files left: $(du -sh "$sim/fof" 2>/dev/null || echo none)"

# 1b. IA halo lightcone: built by the fixed code (provenance metadata), every halo inside its own step's
# [z_near, z_far), catalogue reaching Z_MAX_IA = 2 (the pre-fix code stopped at z ~ 1.2 on Gower St shell tables)
"$PY" - "$OUT/halo_catalog_ia.parquet" "$sim/z_values.txt" <<'PY'
import sys, numpy as np, pyarrow.parquet as pq
from LSS_forward_model.cosmology import recover_shell_info
f = pq.ParquetFile(sys.argv[1])
prov = {k.decode(): v.decode() for k, v in (f.metadata.metadata or {}).items() if b'halo_lightcone' in k}
print('provenance', prov)
assert any(k.endswith('distance_convention') for k in prov), 'IA halo lightcone without fixed-code provenance'
t = f.read(columns=['redshift', 'simulation_step'])
z, step = t['redshift'].to_numpy()/1e4, t['simulation_step'].to_numpy()
info = recover_shell_info(sys.argv[2], max_z=49)
lo = dict(zip(np.asarray(info['Step']).astype(int), np.asarray(info['z_near'])))
hi = dict(zip(np.asarray(info['Step']).astype(int), np.asarray(info['z_far'])))
zl, zh = np.vectorize(lo.get)(step), np.vectorize(hi.get)(step)
bad = np.mean((z < zl - 1e-4) | (z > zh + 1e-4))
print(f'IA halo lightcone: {len(z):,} halos, z_max {z.max():.3f}, fraction outside their step: {bad:.2e}')
assert z.max() > 1.9 and bad < 1e-3, 'IA halo lightcone geometry wrong'
PY

# 2. baryons (lightcone extraction, both draws, kappa_CMB) -- extracted shells deleted
start=$(date +%s)
"$PY" -u make_mocks.py "$sim" --out "$OUT" --stage baryons "${tars[@]}" --cleanup "${common[@]}"
echo "baryons wall $(( $(date +%s) - start )) s; temporary files left: $(du -sh "$OUT/_lightcone" 2>/dev/null || echo none)"

# 3. mocks
start=$(date +%s)
"$PY" -u make_mocks.py "$sim" --out "$OUT" --stage mocks --models halo nla --baryons 0 --rots 0 "${common[@]}"
echo "mocks wall $(( $(date +%s) - start )) s"

du -sh "$OUT"/* | sort -h | tail -20
[[ -n "${SLURM_JOB_ID:-}" ]] && sacct -j "$SLURM_JOB_ID" --format=JobID,Elapsed,MaxRSS,TotalCPU,State || true
