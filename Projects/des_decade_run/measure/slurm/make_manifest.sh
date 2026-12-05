#!/usr/bin/env bash
# Simulations of one suite whose mocks are finished (mocks_done.json), for the measurement.
# usage: bash make_manifest.sh SUITE [N_PER_JOB]   ->  manifests/runsSUITE/all.txt and chunks all_NNN of N_PER_JOB
set -euo pipefail
suite="${1:?usage: make_manifest.sh SUITE [N_PER_JOB]}"
per="${2:-40}"
base="${MOCKS_BASE:?set MOCKS_BASE (mock root, <MOCKS_BASE>/runs<SUITE>/run*)}/runs${suite}"
out="manifests/runs${suite}"
mkdir -p "$out"
: > "$out/all.txt"
for d in "$base"/run*; do
    [[ -f "$d/mocks_done.json" ]] && echo "$d" >> "$out/all.txt"
done
rm -f "$out"/all_[0-9]*
split -l "$per" -d -a 3 "$out/all.txt" "$out/all_"
echo "$(wc -l < "$out/all.txt") finished simulations in $(ls "$out"/all_[0-9]* 2>/dev/null | wc -l) chunks of <= $per"
