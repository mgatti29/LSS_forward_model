#!/usr/bin/env bash
# Check that $I3PCF_PAIRS_DIR holds the exact production i3PCF pair files (config/i3pcf_pairs.sha256, provenance
# config/I3PCF_PAIRS.md).  The pair files fix the patch centres of the estimator: they are copied between clusters,
# never regenerated (a PixPoint 8.1.0 rebuild with the same settings selects different patches).
# usage: verify_i3pcf_pairs.sh [--full] [DIR]   default: existence + byte sizes (seconds; run by submit_measure_gpu.sh
#        before every i3PCF job); --full: SHA-256 of all 16 files (~250 GB; run once after each transfer).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
full=0; [[ "${1:-}" == "--full" ]] && { full=1; shift; }
dir="${1:-${I3PCF_PAIRS_DIR:?set I3PCF_PAIRS_DIR or pass DIR}}"
bad=0
while read -r size name; do
    [[ -z "$name" || "$size" == \#* ]] && continue
    f="$dir/$name"
    if [[ ! -r "$f" ]]; then echo "MISSING $f"; bad=1; continue; fi
    s=$(stat -c %s "$f")
    [[ "$s" == "$size" ]] || { echo "SIZE MISMATCH $f: $s != $size"; bad=1; }
done < "$here/config/i3pcf_pairs.size"
if (( full )) && (( bad == 0 )); then
    (cd "$dir" && sha256sum --strict -c "$here/config/i3pcf_pairs.sha256") || bad=1
fi
(( bad == 0 )) && echo "i3PCF pair files OK in $dir ($( ((full)) && echo sha256 || echo sizes))" || { echo "i3PCF pair files NOT OK in $dir"; exit 1; }
