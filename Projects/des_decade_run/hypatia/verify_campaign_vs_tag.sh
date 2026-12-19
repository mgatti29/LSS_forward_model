#!/bin/bash
# Read-only check that a running Hypatia mock campaign uses exactly the des_decade_v0.4 code and configuration.
# Changes nothing, submits nothing, does not touch running jobs.
#
# usage: verify_campaign_vs_tag.sh CHECKOUT [TAG]
#   CHECKOUT  the repository the campaign's jobs actually run from (the directory campaign_lpor_v2.conf / run_node.sh use)
#   TAG       default des_decade_v0.4 (commit 0b34a7a43e315a007070f072167dfc535a2de976)
# exit 0 = everything matches; 1 = a mismatch (each printed as MISMATCH ...).
set -u
CO=${1:?usage: verify_campaign_vs_tag.sh CHECKOUT [TAG]}
TAG=${2:-des_decade_v0.4}
EXPECT=0b34a7a43e315a007070f072167dfc535a2de976
cd "$CO" || exit 1
bad=0
say() { echo "$*"; }
miss() { echo "MISMATCH $*"; bad=1; }

git fetch -q --tags origin 2>/dev/null || say "note: git fetch failed (offline?); using local tags"
T=$(git rev-parse -q --verify "$TAG^{commit}") || { miss "tag $TAG not found locally"; exit 1; }
[ "$T" = "$EXPECT" ] || miss "tag $TAG -> $T, expected $EXPECT"
H=$(git rev-parse HEAD)
say "checkout HEAD $H  branch $(git rev-parse --abbrev-ref HEAD)  tag $TAG $T"

# 1. mock-generation code + configuration identical to the tag (committed and working tree)
PATHS="LSS_forward_model Projects/des_decade_run/make_mocks.py Projects/des_decade_run/footprint_cut.py
Projects/des_decade_run/config Projects/des_decade_run/hypatia/campaign_lpor_v2.conf Projects/des_decade_run/hypatia/env.sh
Projects/des_decade_run/hypatia/node_settings.sh Projects/des_decade_run/hypatia/run_node.sh Projects/des_decade_run/hypatia/campaign.sh
Projects/des_decade_run/hypatia/campaign_ctl.py Projects/des_decade_run/measure"
d=$(git diff --stat "$T" -- $PATHS ':(exclude)*.pyc' ':(exclude)*__pycache__*')
[ -z "$d" ] && say "OK  code/config identical to $TAG (committed + working tree)" || { miss "files differ from $TAG:"; echo "$d"; }
u=$(git status --porcelain --untracked-files=normal -- $PATHS | grep -v -E '__pycache__|\.pyc$')
[ -z "$u" ] || { miss "uncommitted/untracked files on the mock path:"; echo "$u"; }

# 2. products and pinned configs (sha256) + environment
cd Projects/des_decade_run/hypatia
python sc_manifest.py verify && say "OK  manifest_lpor_v2.json verified (SC products via \$DES_DECADE_SC_PRODUCTS)" || miss "sc_manifest verify failed"
python deploy_check.py >/tmp/deploy_check.$$ 2>&1 && say "OK  deploy_check" || { miss "deploy_check failed:"; tail -20 /tmp/deploy_check.$$; }
rm -f /tmp/deploy_check.$$

# 3. what the live campaign actually points at (read-only)
say "--- campaign_lpor_v2.conf (as tagged)"; grep -v '^\s*#' campaign_lpor_v2.conf | grep -v '^\s*$'
say "--- running/pending jobs (squeue) and their working directories (sacct)"
squeue -u "$USER" -h -o '%i %j %T %M %Z' 2>/dev/null | while read -r id name st t wd; do
  echo "$id $name $st $t $wd"
  case "$wd" in "$CO"*|"") ;; *) echo "  note: job $id runs from $wd (not under $CO) - check which checkout it uses";; esac
done
say "--- sc_noise_norm / SC product resolution recorded in recent job logs (if logged)"
grep -l -r -m1 -E 'sc_noise_norm|lpor' "${OUT_ROOT:-/share/lustre/mgatti}"/*/logs 2>/dev/null | head -3

[ $bad = 0 ] && echo "RESULT: campaign checkout matches $TAG" || echo "RESULT: MISMATCH - report before continuing; do NOT stop running jobs"
exit $bad
