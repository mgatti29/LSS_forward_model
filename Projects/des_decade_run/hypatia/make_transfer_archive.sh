#!/usr/bin/env bash
# Single transfer archive of every NEW input of lpor_v2 mock generation on Hypatia (run at NERSC):
#   sc_products/   the six frozen SC products (four sc_removal_<S>.npz: LPO-r reconstructions with b in [0.8, 2.8],
#                  nothing clipped; two DECADE C0.3 masks decade_fd03_mask_{NGC,SGC}.npz), byte copies of
#                  $SRC = /global/cfs/cdirs/m5099/des_decade_run_outputs/sc_noise_unified/v2/production
#   config/        reference copies of the prescription / prior / footprint / large-input configs (the checkout of
#                  branch sc-lpor-batched carries the same files; deploy_check verifies they are identical)
#   manifest_lpor_v2.json, DEPLOY.tsv (file, size, sha256, NERSC source, Hypatia destination), SHA256SUMS
# No noise-variance reference product is needed: lpor_v2 normalises each realisation analytically from the
# sc_removal products (source_clustering.analytic_noise_normalisation).
# usage: make_transfer_archive.sh [OUT_DIR]   -> OUT_DIR/lpor_v2_hypatia_<commit>.tar(.sha256)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
RUN=$(dirname "$HERE")
SRC=/global/cfs/cdirs/m5099/des_decade_run_outputs/sc_noise_unified/v2/production
DST_PROD=/share/lustre/mgatti/des_decade_run_inputs/sc_noise_unified_v2_production
OUT=${1:-/global/cfs/cdirs/m5099/des_decade_run_outputs/sc_noise_unified/v2/transfer}
commit=$(git -C "$RUN" rev-parse --short=10 HEAD)
if [[ -n $(git -C "$RUN" status --porcelain -- config hypatia/manifest_lpor_v2.json hypatia/campaign_lpor_v2.conf) ]]; then
    echo "config or manifest has uncommitted changes: commit first"; exit 1
fi
name=lpor_v2_hypatia_$commit
tmp=$(mktemp -d -p "${TMPDIR:-/tmp}")
mkdir -p "$tmp/$name/sc_products" "$tmp/$name/config" "$OUT"
cfgs="config/sc_priors.json config/sc_priors_historical.json config/decade_fd_mask.json config/large_inputs.json hypatia/campaign_lpor_v2.conf hypatia/env.sh"
prods="sc_removal_DESY6.npz sc_removal_BFD.npz sc_removal_NGC_fd03.npz sc_removal_SGC_fd03.npz decade_fd03_mask_NGC.npz decade_fd03_mask_SGC.npz"
for f in $prods; do cp -L "$SRC/$f" "$tmp/$name/sc_products/"; done
for f in $cfgs; do cp "$RUN/$f" "$tmp/$name/config/$(basename "$f")"; done
cp "$HERE/manifest_lpor_v2.json" "$tmp/$name/"
{
  printf 'file\tsize\tsha256\tnersc_source\thypatia_destination\n'
  for f in $prods; do
    p=$tmp/$name/sc_products/$f
    printf 'sc_products/%s\t%s\t%s\t%s\t%s\n' "$f" "$(stat -c %s "$p")" "$(sha256sum "$p" | cut -d' ' -f1)" "$SRC/$f" "$DST_PROD/$f"
  done
  for f in $cfgs; do
    b=$(basename "$f"); p=$tmp/$name/config/$b
    printf 'config/%s\t%s\t%s\t%s\t%s\n' "$b" "$(stat -c %s "$p")" "$(sha256sum "$p" | cut -d' ' -f1)" \
      "git sc-lpor-batched@$commit:Projects/des_decade_run/$f" "\$LFM/Projects/des_decade_run/$f (from git; must be identical)"
  done
} > "$tmp/$name/DEPLOY.tsv"
# the products must match the pinned checksums of the configuration
python3 - "$tmp/$name" <<'PY'
import json, sys, csv
d = sys.argv[1]
li = json.load(open(f'{d}/config/large_inputs.json'))['sc_products']['files']
rows = {r['file'].split('/')[-1]: r for r in csv.DictReader(open(f'{d}/DEPLOY.tsv'), delimiter='\t')}
bad = [f for f, v in li.items() if rows[f]['sha256'] != v['sha256'] or int(rows[f]['size']) != v['size']]
sys.exit(f'products differ from config/large_inputs.json: {bad}') if bad else print('products match config pins')
PY
(cd "$tmp/$name" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
tar -C "$tmp" -cf "$OUT/$name.tar" "$name"
(cd "$OUT" && sha256sum "$name.tar" > "$name.tar.sha256")
cp "$tmp/$name/DEPLOY.tsv" "$OUT/$name.DEPLOY.tsv"
rm -r "$tmp"
ls -la "$OUT/$name".*
cat "$OUT/$name.tar.sha256"
