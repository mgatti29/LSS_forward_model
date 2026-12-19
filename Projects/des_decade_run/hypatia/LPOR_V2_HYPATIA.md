# lpor_v2 on Hypatia: checkout, staging, MOCK_PROCS audit, benchmark (instructions for Claude on Hypatia)

Written 2026-12-19 at NERSC. Scope of this round: **prepare and benchmark only**.

- **Do NOT** launch the regeneration controller or heartbeat (`campaign_ctl.py ... --submit`, `ctl_heartbeat.sh`).
- **Do NOT** delete or move any historical mock, measurement, simulation product or log.
- **Do NOT** touch the running historical campaign (its checkout, manifests, heartbeat, jobs).
- Cancel only jobs you submitted, by ID.

The user starts the regeneration after reading your report. Read `hypatia/CLAUDE.md` first (NFS login node: git,
Python and heavy file work on a compute node).

## 0. What lpor_v2 is

The production SC prescription was frozen on 2026-12-18. The authoritative KB fiber is
`weak-lensing/source-clustering/sc-production-prescription`.

- **SC noise model:** observed SC is removed with a joint-tomographic LPO-r Wiener reconstruction. Simulated SC is
  injected, with an analytic per-realisation variance normalisation.
- **SC bias priors:** U[0.6,1.8], U[0.7,2.0], U[0.8,2.6], U[1.0,2.8].
- **DECADE footprint:** NGC/SGC permanently cut at fracdet < 0.3 (C0.3).

The code is on branch `sc-lpor-batched`: the batched staged pipeline plus lpor_v2. In historical mode it is
bit-identical to the current campaign code. Outputs go to `OUT_ROOT/OUT_TAG/runs<SUITE>/<run>` and never into the
simulation directories.

## 1. Separate checkout of sc-lpor-batched (compute node)

```bash
srun -p CORES40 -N1 -n1 -c4 -t 01:00:00 --pty bash      # git on Lustre: not on the login node
cd /share/lustre/mgatti
git clone --branch sc-lpor-batched git@github.com:mgatti29/LSS_forward_model.git LSS_forward_model_lpor_v2
#   (or: git -C LSS_forward_model fetch origin sc-lpor-batched && git -C LSS_forward_model worktree add \
#        ../LSS_forward_model_lpor_v2 origin/sc-lpor-batched   -- never switch the historical campaign's checkout)
cd LSS_forward_model_lpor_v2 && git log --oneline -3      # record the commit (or tag, once tagged) in your report
```

Every command below uses `LFM=/share/lustre/mgatti/LSS_forward_model_lpor_v2`.

## 2. Deploy the transfer archive and verify everything

All new inputs of lpor_v2 mock generation come in one archive, built at NERSC by `hypatia/make_transfer_archive.sh`
(about 390 MB):

- `/global/cfs/cdirs/m5099/des_decade_run_outputs/sc_noise_unified/v2/transfer/lpor_v2_hypatia_<commit>.tar`
- its `.tar.sha256`
- its `.DEPLOY.tsv`, which lists file, size, sha256, NERSC source and Hypatia destination.

| Archive member | What it is | Hypatia destination |
|---|---|---|
| `sc_products/sc_removal_{DESY6,BFD}.npz`, `sc_removal_{NGC,SGC}_fd03.npz` | LPO-r reconstructions of the observed SC, fitted b in the broad bound [0.8, 2.8], nothing clipped | `$DES_DECADE_SC_PRODUCTS` = `/share/lustre/mgatti/des_decade_run_inputs/sc_noise_unified_v2_production/` |
| `sc_products/decade_fd03_mask_{NGC,SGC}.npz` | DECADE fracdet >= 0.3 footprint masks | same directory |
| `config/{sc_priors,sc_priors_historical,decade_fd_mask,large_inputs}.json`, `config/{campaign_lpor_v2.conf,env.sh}` | prescription, SC bias priors U[0.6,1.8]/[0.7,2.0]/[0.8,2.6]/[1.0,2.8], footprint, product pins, campaign, environment | already in the checkout; reference copies only, which must be identical to `$LFM/Projects/des_decade_run/{config,hypatia}/` |
| `manifest_lpor_v2.json`, `DEPLOY.tsv`, `SHA256SUMS` | versioned manifest and checksums | keep with the archive |

There is no separate noise-variance reference product: lpor_v2 normalises every realisation analytically from the
sc_removal products. Every other mock-generation input (catalogues, n(z), BFD N3 mask, simulations, delta_b) is
unchanged and already staged for the historical campaign.

The copy needs NERSC credentials (sshproxy/MFA). If you have none, ask the user to run the rsync line:

```bash
T=/share/lustre/mgatti/des_decade_run_inputs/transfer && mkdir -p $T && cd $T
rsync -av --progress <nersc-user>@dtn01.nersc.gov:/global/cfs/cdirs/m5099/des_decade_run_outputs/sc_noise_unified/v2/transfer/lpor_v2_hypatia_<commit>.tar{,.sha256} .
# then, on a compute node:
sha256sum -c lpor_v2_hypatia_<commit>.tar.sha256
tar -xf lpor_v2_hypatia_<commit>.tar && cd lpor_v2_hypatia_<commit> && sha256sum -c SHA256SUMS
source $LFM/Projects/des_decade_run/hypatia/env.sh                      # sets DES_DECADE_SC_PRODUCTS
mkdir -p $DES_DECADE_SC_PRODUCTS && cp -n sc_products/*.npz $DES_DECADE_SC_PRODUCTS/   # -n: never overwrite
for f in sc_priors.json sc_priors_historical.json decade_fd_mask.json large_inputs.json; do
    cmp config/$f $LFM/Projects/des_decade_run/config/$f; done
for f in campaign_lpor_v2.conf env.sh; do cmp config/$f $LFM/Projects/des_decade_run/hypatia/$f; done
cd $LFM/Projects/des_decade_run/hypatia && $PY sc_manifest.py verify        # full sha256; must print OK
```

- **If a product already exists in `$DES_DECADE_SC_PRODUCTS` with different content:** stop and report it. Never
  overwrite it.
- **If `cmp` fails:** the checkout is not the archive's commit. Check out the commit named in `DEPLOY.tsv` (or the
  release tag) and do not edit files to make them match.
- **If `sc_manifest.py verify` FAILs:** you have a stale or partial copy, or a checkout that is not the manifest's
  commit. Fix the cause; never edit the manifest to make it pass.

**Measurement-side changes (committed 2026-12-19, not needed for mock generation):**

- **DECADE i3PCF pair files `fd03_v1`.** NGC/SGC pair files whose aperture areas follow the C0.3 footprint;
  `measure.json` selects them through `statistics.i3pcf.pairs_cut` and `$I3PCF_PAIRS_FD03_DIR`. Only the GPU i3PCF
  measurement needs them. Transfer them to the GPU measurement site (CESGA/Ladon), not to Hypatia's mock pipeline:
  - NERSC master copy: `/global/cfs/cdirs/des/mgatti/i3pcf_pairs/pixpoint_8.1.0_planB_fd03_v1/`, 8 files, 116 GB;
  - checksums: `measure/config/i3pcf_pairs_fd03_v1.sha256`;
  - check with `measure/slurm/verify_i3pcf_pairs.sh`.
- **Minkowski functionals, historical + corrected.** The CPU measurement stores the historical estimator
  (`minkowski`, labels `V0|V1|V2`, configuration hashes unchanged) and, alongside it, the corrected one
  (`minkowski_corrected`: `pixels: interior2`, `normalisation: pixels`, labels `V0c|V1c|V2c`, ~+18% CPU per task).
  Nothing changes for mock generation; the choice between the two is made at the compression / inference stage.

The manifest pins both through `measure.json` and the checksum lists.

### 2b. Dependencies

lpor_v2 adds no NERSC-only path to mock generation. Every SC product path resolves through
`$DES_DECADE_SC_PRODUCTS`, and every large input through `$DES_DECADE_INPUTS`, both set in `env.sh`. The only new
Python imports are `scipy.optimize.brentq` and the repository modules `LSS_forward_model.source_clustering` and
`Projects/des_decade_run/footprint_cut.py`. Check them, with the products and the large inputs, in the production environment on a compute node:

```bash
source $LFM/Projects/des_decade_run/hypatia/env.sh
cd $LFM/Projects/des_decade_run/hypatia && $PY deploy_check.py
```

`deploy_check.py` (tested at NERSC: all OK) checks the following:

- the packages and the new imports;
- that every SC product resolves through `$DES_DECADE_SC_PRODUCTS`, with no fallback to the NERSC default, passes
  its sha256 and loads as v2 with b bounds [0.8, 2.8];
- the two masks;
- that every large input exists in `$DES_DECADE_INPUTS` with its configured size;
- that no hard-coded `/global/` or `/pscratch/` path is reachable on the mock path.

Report its full output. Any FAIL blocks the deployment.

The definitive test is the smoke test, which loads every product with its sha256 check and makes one simulation's
mocks:

```bash
sbatch -p CORES64 -N1 -n1 --exclusive --mem=0 --export=ALL,LFM=$LFM,SC_PRESCRIPTION=production smoke_test.sh X <runsX run dir>
```

It writes to `/share/lustre/mgatti/des_decade_smoke/...`, not the campaign roots.

## 3. Audit the historical MOCK_PROCS=4 runs (read-only)

At NERSC, `make_mocks.py --mock-procs 4` failed in three test runs:

- **Error:** `KeyError` in `_forked_call` (`return _FORKED[key](k)`), raised inside a `multiprocessing.pool` worker.
- **Where:** the lpor_v2 code and the unmodified `opt/batched-pipeline` code alike (logs:
  `/pscratch/sd/m/mgatti/des_decade_test/pilot_lpor_batched/timing/failed_mockprocs4/`).

The likely mechanism:

1. `ForkedMap` registers the function in `_FORKED`, forks the pool, and deletes the entry right away.
2. If a pool worker dies (OOM killer, signal), `multiprocessing.Pool` forks a replacement from the parent.
3. The replacement no longer has the entry, so it raises the KeyError on its next task.
4. The task of the dead worker is lost; on Hypatia the job would then stall until `STALL_S`.

So the KeyError is a secondary symptom of a worker death. Its root cause at NERSC is unknown.

On Hypatia, `run_node.sh` defaults to `MOCK_PROCS=4` on non-SMP partitions (2 on SMP). Check how the historical
campaign actually fared:

```bash
cd /share/lustre/mgatti/LSS_forward_model/Projects/des_decade_run/hypatia   # the HISTORICAL checkout, read only
grep -l "mock procs 4" logs/*.out | wc -l                    # mocks jobs that ran with 4
grep -l -E "_FORKED|KeyError|RemoteTraceback" logs/*.out logs/*.err 2>/dev/null
grep -h -E "stalled|STALL|Killed|MemoryError|oom|signal 9|exit code 137" logs/*.out logs/*.err 2>/dev/null | sort | uniq -c
grep -h "FAILED" logs/*.out | head
sacct -u mgatti -S 2026-11-25 --name=<mocks job names, see campaign.conf MOCKS_TAG_*> \
      --format=JobID,JobName%20,Partition,State,ExitCode,Elapsed,MaxRSS,NodeList -X | grep -v COMPLETED
```

Also count simulations whose `mocks_done.json` exists against mocks jobs that ended FAILED, TIMEOUT or stalled, per
partition. Report:

- (a) how many mocks jobs ran with MOCK_PROCS 4;
- (b) any `_FORKED` KeyError, stall, OOM or killed worker, with job IDs, nodes and partitions;
- (c) whether failures are confined to particular nodes, for example the reduced-memory compute-0-31.

If the KeyError or stalls appear, stop and report: the fix (keep the `_FORKED` entry alive until `get()` returns,
and fail fast on a dead worker) will be made at NERSC and pushed. Do not patch production code on Hypatia.

## 4. Benchmark lpor_v2 on CORES64, RCIF and CORES40

**Goal:** wall time per simulation and node memory for the prep and mocks stages, with the real per-node
packing. These numbers feed the node-hours and completion-time estimate.

**Inputs:**
- LCDM simulations from runsX whose historical baryon stage is done (`baryons_done.json`); different simulations
  per partition.
- Outputs go to a bench root, never to `mocks_sc/lpor_v2`.

```bash
cd $LFM/Projects/des_decade_run/hypatia
$PY make_manifest.py --suites X --include-done --out /share/lustre/mgatti/mocks_sc_bench/manifests   # writes lists only
M=/share/lustre/mgatti/mocks_sc_bench/manifests/lcdm/runsX.txt
head -6  $M            > bench_C64.txt          # CORES64: 6 per node (production packing; 5 on compute-0-31)
sed -n 7,9p  $M        > bench_RCIF.txt         # RCIF: 3 per node
sed -n 10,12p $M       > bench_C40.txt          # CORES40: 3 per node
#   every listed simulation must have baryons_done.json (REQUIRE_SIM of campaign_lpor_v2.conf); replace any that lack it
mkdir -p logs
common="LFM=$LFM,SC_PRESCRIPTION=production,OUT_ROOT=/share/lustre/mgatti/mocks_sc_bench/lpor_v2,CLASS=lcdm"
for P in CORES64:C64 RCIF:RCIF CORES40:C40; do part=${P%%:*}; tag=${P##*:}
  j=$(sbatch --parsable -p $part --exclusive --mem=0 -J bench_prep_$tag \
        --export=ALL,STAGE=prep,$common run_node.sh X bench_$tag.txt)
  sbatch -p $part --exclusive --mem=0 -J bench_mocks_$tag -d afterok:$j \
        --export=ALL,STAGE=mocks,MOCK_PROCS=4,$common run_node.sh X bench_$tag.txt
done
```

- **Do not set CTL:** without it, `run_node.sh` runs no controller pass.
- **Memory:** sample node memory during the mocks stage, e.g. a background
  `while sleep 60; do free -g | awk 'NR==2{print strftime("%T"),$3}'; done > logs/mem_<job>.txt` started from an
  `srun --overlap --jobid <id>` shell. Nodes have no memory cgroup, so process-tree RSS double counts the
  copy-on-write pages of forked workers.
- **If MOCK_PROCS=4 fails or stalls** (section 3 signature): rerun that partition's mocks with `MOCK_PROCS=1` and
  report both.
- **The `--cleanup` IA halo lightcone (~24–31 GB per sim) is deleted after the mocks:** that is expected.

**Per partition, report:**
- wall time of the prep and mocks stages per node, and per simulation (from `*_done.json` and the job log);
- peak node memory (`free`) for both stages;
- failures;
- output size per simulation (`du -sh` of one `runsX/<run>`).

**Compare** with the historical numbers in `node_settings.sh`:

| partition | historical mocks | historical prep |
|---|---|---|
| CORES64 | 2433 s per sim, 6 per node, 443 of 503 GB | 728 s |
| CORES40 / RCIF | 3 per node, 246 GB | 638 / 788 s |

and with NERSC: lpor_v2 mocks 4197 s per sim with `--mock-procs 1`, 98.9 GB RSS; lpor adds about 110 s of setup
per simulation.

**Then estimate, for 801 LCDM simulations (runsW 600 + runsX 201), halo + NLA:**
- node-hours of prep and of mocks;
- wall time to completion with the pools of `campaign_lpor_v2.conf` (S13, SMP, CORES64 and the fallback
  CORES40/RCIF);
- storage under `/share/lustre/mgatti/mocks_sc/lpor_v2` (about 11 GB per simulation), against `MIN_FREE_TB`.

**Finally, the dry run of the real campaign (no submission):**

```bash
$PY make_manifest.py --suites W X --include-done --out manifests_lpor_v2
$PY campaign_ctl.py --conf campaign_lpor_v2.conf     # default is a dry run (plan + backlog); NEVER add --submit
```

## 5. Regression check of one benchmark output

The NERSC pilot showed lpor_v2 staged output equal to the NERSC lpor_v2 driver within float32 round-off (relative
rms 1e-8 to 6e-8). On one benchmark simulation, run:

```bash
$PY ../measure/tests/regression_sc_prescription.py --help     # pick the staged-driver comparison mode
```

Check that the mock files are finite, have the four samples × 4 bins, and satisfy the DECADE C0.3 footprint:
- no stored NGC/SGC pixel in `removed_pix` of `decade_fd03_mask_<S>.npz`, after mapping the simulation frame to
  the data frame;
- the per-mock SC parameters (`sims_parameters`: `sc_norm_c`, SC biases inside the per-bin box of
  `config/sc_priors.json`).

## 6. Report back

Write `hypatia/bench_lpor_v2_report.md` in your checkout; do not commit it, the user forwards it. Include:

- the commit;
- the manifest verification output;
- the MOCK_PROCS audit (section 3);
- the benchmark table and the 801-simulation estimate (section 4);
- the regression result (section 5);
- anything that blocks the launch.

Record durable findings in the KB (`bin/kb commit`, never push without asking): node packing and throughput in
`simulations/processing-pipelines/des-decade-pipeline-profiling`, and the MOCK_PROCS outcome in
`weak-lensing/source-clustering/sc-production-prescription`.

Measurement of the regenerated mocks (CESGA/Ladon GPU; Hypatia or NERSC CPU) starts with the first finished
batches, with the configuration and frozen products in this manifest. Changing any of them requires a new manifest
version.

## 7. Verify that the running campaign matches the production tag (read-only)

Production tag: `des_decade_v0.4` = commit `0b34a7a43e315a007070f072167dfc535a2de976` (pushed 2026-12-19).
Do not stop, resubmit or modify any running job. On a compute node (or the login node; the checks are light):

```bash
cd <checkout the campaign runs from>   # the repository used by run_node.sh / campaign_lpor_v2.conf
git fetch origin --tags
git show des_decade_v0.4:Projects/des_decade_run/hypatia/verify_campaign_vs_tag.sh > /tmp/vct.sh 2>/dev/null \
  || git show origin/sc-lpor-batched:Projects/des_decade_run/hypatia/verify_campaign_vs_tag.sh > /tmp/vct.sh
source Projects/des_decade_run/hypatia/env.sh        # sets $DES_DECADE_SC_PRODUCTS and the python env
bash /tmp/vct.sh "$PWD" des_decade_v0.4 | tee ~/verify_v0.4_$(date +%Y%m%d_%H%M).log
```

The script checks (1) that the mock-generation code and configuration (library, make_mocks.py, footprint_cut.py,
config/, campaign/env/node settings, measure/) are identical to the tag, committed and in the working tree; (2) the
manifest sha256 of the SC products and pinned configs, plus deploy_check.py; (3) lists the live jobs with their working
directories. Report the RESULT line and any MISMATCH lines back to NERSC. If the checkout is ahead of the tag only in
files outside those paths (e.g. this script), it still matches.
