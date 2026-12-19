#!/usr/bin/env bash
# Check the i3PCF pair files (provenance config/I3PCF_PAIRS.md).  The pair files fix the patch centres of the
# estimator: they are copied between clusters, never regenerated (a PixPoint 8.1.0 rebuild with the same settings
# selects different patches).
# usage: verify_i3pcf_pairs.sh [--full]
#            the files the measurement configuration opens (config/measure.json or $MEASURE_CONFIG,
#            statistics.i3pcf.pairs_cut over .pairs, $VARS expanded: production = DESY6/BFD in $I3PCF_PAIRS_DIR,
#            NGC/SGC fd03_v1 in $I3PCF_PAIRS_FD03_DIR), sizes and sha256 looked up in config/i3pcf_pairs*.size|sha256;
#            run by submit_measure_gpu.sh before every i3PCF job
#        verify_i3pcf_pairs.sh [--full] [--list NAME] DIR
#            every file of the list config/NAME.size|sha256 in DIR (NAME: i3pcf_pairs = the 16 historical files,
#            default; i3pcf_pairs_fd03_v1 = the 8 NGC/SGC files of the DECADE C0.3 footprint)
#        default: existence + byte sizes (seconds); --full: SHA-256 as well (run once after each transfer).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
full=0; list=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --full) full=1; shift ;;
        --list) list="${2:?--list NAME}"; shift 2 ;;
        *) break ;;
    esac
done
dir="${1:-}"
if [[ -n "$dir" ]]; then                   # one list, one directory
    list="${list:-i3pcf_pairs}"
    bad=0
    while read -r size name; do
        [[ -z "$name" || "$size" == \#* ]] && continue
        f="$dir/$name"
        if [[ ! -r "$f" ]]; then echo "MISSING $f"; bad=1; continue; fi
        s=$(stat -c %s "$f")
        [[ "$s" == "$size" ]] || { echo "SIZE MISMATCH $f: $s != $size"; bad=1; }
    done < "$here/config/$list.size"
    if (( full )) && (( bad == 0 )); then
        (cd "$dir" && sha256sum --strict -c "$here/config/$list.sha256") || bad=1
    fi
    (( bad == 0 )) && echo "i3PCF pair files ($list) OK in $dir ($( ((full)) && echo sha256 || echo sizes))" \
        || { echo "i3PCF pair files ($list) NOT OK in $dir"; exit 1; }
    exit 0
fi
[[ -z "$list" ]] || { echo "--list needs DIR"; exit 2; }
"${PYTHON:-python3}" - "$here" "${MEASURE_CONFIG:-$here/config/measure.json}" "$full" <<'EOF'
import glob, hashlib, json, os, sys
here, config, full = sys.argv[1], sys.argv[2], sys.argv[3] == '1'
size, sha = {}, {}
for p in glob.glob(f'{here}/config/i3pcf_pairs*.size'):
    for line in open(p):
        if line.strip() and not line.startswith('#'):
            s, n = line.split()
            size[n] = int(s)
for p in glob.glob(f'{here}/config/i3pcf_pairs*.sha256'):
    for line in open(p):
        if line.strip():
            h, n = line.split()
            sha[n] = h
S = json.load(open(config))['statistics']['i3pcf']
bad = []
for obs in S['pairs']:
    pattern = (S.get('pairs_cut') or {}).get(obs) or S['pairs'][obs]
    for t in (70, 50, 30, 110):
        f = os.path.expanduser(os.path.expandvars(pattern.format(theta_Q=t)))
        n = os.path.basename(f)
        if '$' in f:
            bad.append(f'{obs}: unset variable in {f}')
        elif n not in size:
            bad.append(f'{f}: not in any config/i3pcf_pairs*.size list')
        elif not os.access(f, os.R_OK):
            bad.append(f'MISSING {f}')
        elif os.path.getsize(f) != size[n]:
            bad.append(f'SIZE MISMATCH {f}: {os.path.getsize(f)} != {size[n]}')
        elif full:
            h = hashlib.sha256()
            with open(f, 'rb') as fh:
                for b in iter(lambda: fh.read(1 << 26), b''):
                    h.update(b)
            if h.hexdigest() != sha.get(n):
                bad.append(f'SHA256 MISMATCH {f}')
            else:
                print(f'{f}: OK')
print('\n'.join(bad) if bad else f'i3PCF pair files of {os.path.basename(config)} OK ({"sha256" if full else "sizes"}, '
      f'{4*len(S["pairs"])} files)')
sys.exit(1 if bad else 0)
EOF
