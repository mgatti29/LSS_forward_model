# Hypatia: regenerate the finished CLASS-mode mocks with the 2026-12-23 baseline

This is a **deploy-and-run recipe** for the agent or person running the DES/DECADE campaign on Hypatia. NERSC cannot
reach Hypatia.

**Ground rules:**
- **Code.** NERSC is the sole development authority for LSS_forward_model. On Hypatia, check out the released
  commit and run it. Do not edit, patch or cherry-pick code or configuration. If something fails, stop and report;
  the fix comes as a new NERSC release.
- **Products.** Do not delete or overwrite any existing product.
- **Reporting.** Report every number asked for below back to the NERSC session, through the knowledge base or the
  user.

What changes and why: `docs/neutrinos_and_partition.md`; KB
`weak-lensing/pipeline/neutrino-lensing-prescriptions/production-baseline-decision`.

**Baseline changes:**
- `make_mocks.py` defaults to `--partition-method restrict --nu-lensing auto`.
- **CLASS-mode runs** (runsT/U/V/3B) lens with f_cb δ_cb + f_ν δ_ν, where δ_ν is the exact phase-matched linear
  neutrino field. It is reconstructed once per simulation from control.par + the CLASS HDF5, in a subprocess
  (~1 min, < 1 GB).
- **κ_CMB native z ≤ 2 part:** same prescription. The ladder is unchanged.
- **TF runs** (runsW/X/3A) keep total matter. Their mocks are retained and are not regenerated.

**Retained without regeneration:**
- δ_b (`delta_b_1024_{0,1}.npy`), `sys_baryo_*`, halo catalogues and tSZ maps (none were made on Hypatia).
- No re-baryonification.

## 0. Code version

- Use only the tag/commit that the NERSC session pushes and names in its hand-off (the release after
  des_decade_v0.4). The working tree must be clean.
- Work on a compute node (`srun`/`sbatch`). The login-node NFS breaks git and Python.

```bash
cd $LFM                        # the checkout campaign_nu_v1 will run from (not the running lpor_v2 checkout)
git fetch origin && git checkout <COMMIT>
git status --porcelain -- '*.py' '*.c' '*.cpp' '*.h' '*.conf' '*.json' '*.sh'   # must be empty (tracked __pycache__/*.pyc are ignored)
git rev-parse HEAD                                                 # report it
source Projects/des_decade_run/hypatia/env.sh
python -c "import glass.shells as s, inspect; print(inspect.signature(s.partition))"   # must offer method='restrict'
python -c "import h5py, numba; from LSS_forward_model import nu_reconstruction as nr; print(nr.build_libraries())"
```

`build_libraries` compiles the white-noise and projection kernels with gcc/g++ `-O3 -fopenmp` into
`LSS_forward_model/nu_reconstruction_src/build`, or into `$LFM_NU_LIBDIR`. Report a compiler error and stop.

## 1. Tests

```bash
PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8 python -m pytest -q tests/test_nu_partition_baseline.py -rs
```

Some tests skip on Hypatia because they need NERSC-only inputs (`LFM_TEST_FID`, `LFM_TEST_U067`, `LFM_NU_PILOT`). To run
the CLASS ones, point them at a Hypatia CLASS run:
- `LFM_TEST_U067=/share/lustre/mgatti/mocks/runsU/run067`, if present;
- otherwise any runsU simulation directory with `class_processed*.hdf5`. In that case the reconstruction checksum test
  will not match and may be ignored.

Report which tests passed and which were skipped. The legacy-identity checksums are NERSC-environment specific and are
skipped here.

## 2. Which simulations

```bash
cd Projects/des_decade_run/hypatia
python3 nu_regen_manifest.py --base /share/lustre/mgatti/mocks --roots /share/lustre/mgatti/mocks_sc/lpor_v2 \
        --out manifests_nu_v1
```

The command writes these files:
- `manifests_nu_v1/classification_nu.csv`: every finished output, with its convention, auto mode, config, SC
  prescription, δ_b and κ_CMB.
- `summary_nu.json`.
- `manifests_nu_v1/{wcdm,w0wacdm}/runs<SUITE>.txt`: the regeneration list. It holds the CLASS-mode simulations with
  finished legacy (nnls + omega_m) mocks; about 65 are expected.

**Stop and report if any of these happens:**
- `regenerate_without_reconstruction_inputs` is non-empty. A CLASS file is missing in the simulation directory.
  - Report the simulations and whether `achClassFilename` of control.par is inside the base tarball
    (`tar tzf runNNN.tar.gz | grep class_processed`).
  - Stage the data file only if NERSC/the user instructs it.
  - Never run these simulations with the `cb` fallback without the user's approval.
- `regenerate_without_delta_b_in_sim` is non-empty. That would need baryonification, which is excluded.
- A finished CLASS output already has a non-legacy config.
- The count differs strongly from ~65.

The lpor_v2 SC prescription (production) is used for the new mocks. If some of the existing CLASS outputs used the
historical SC prescription (`sc_prescription` column), report their count. The new mocks then differ in SC as well as
in ν/partition. Comparisons against those old mocks must keep this in mind.

## 3. Smoke test on one simulation (one node, before the campaign)

Take the first runsU entry of the list (`SIM=/share/lustre/mgatti/mocks/runsU/runNNN`):

```bash
OUT=/share/lustre/mgatti/mocks_nu_v1/lpor_v2
# stages given explicitly, as in campaign_nu_v1.conf (never --stage all: that would also run the tsz stage, and
# --cleanup would then delete the halo catalogue after tsz_done.json)
for ST in prep baryons mocks; do
  python -u ../make_mocks.py $SIM --out-root $OUT --stage $ST --models auto --tar-root /share/gowerst/ucapwhi/GowerStreetExtendedSims/runsU \
         --cleanup --sc-prescription production --workers 1 --nproc 32 2>&1 | tee -a logs/nu_smoke_$(basename $SIM).log
done
```

The run must log:
- `nu lensing: cb_recnu (CLASS run; CLASS run, reconstruction inputs present (iSeed ..., ... ncdm species))`;
- `cb_recnu: reconstruction {...}`. Report the noise/fields/total seconds, `maxrss_gb` and `subprocess_wall`;
- for the baryons stage, **no** "baryonifying draw" line (δ_b reused). Only κ_CMB is recomputed, after extracting the
  z ≤ 2 shells.

Then run the acceptance check against the legacy output of the same simulation:

```bash
python3 nu_regen_check.py --commit <COMMIT> $OUT/runsU/runNNN <OLD_DIR> --json logs/nu_smoke_check.json
```

`<OLD_DIR>` is the simulation directory, or its `mocks_sc/lpor_v2` output.

The check passes when all of the following hold:
- **Configuration:** `mocks_config.json` is restrict/cb_recnu with no fallback, and the same mock files as OLD exist.
- **Mock provenance:** restrict/cb_recnu/CLASS, 0.9 < f_cb < 1, and the reconstruction seed equals iSeed.
- **κ_CMB metadata:** cb_recnu, `ladder_rescaled false`, `native_without_nu []`, and the same `z_start`.
- **κ_CMB new/old band ratios:** within [f_cb² − 0.003, 1.003], with r > 0.995. At NERSC, Fiducial/100_big gave
  0.9956–0.9967 with r = 0.999998 (f_cb = 0.9955).

Also report the node-hours of each stage: the `timings` in `prep_done.json`, `baryons_done.json` and
`mocks_done.json`.

## 4. Campaign (production configuration)

**Production configuration.** No flags beyond the campaign's own:
- make_mocks defaults `--partition-method restrict --nu-lensing auto`;
- `--nu-grid 256 --nu-nside 256 --nu-dr 4`;
- `--sc-prescription production` (lpor_v2), `--models auto` (wCDM/w0waCDM: halo IA);
- 2 baryon draws × 4 rotations × 4 samples, `--cleanup`;
- simulations: `manifests_nu_v1/{wcdm,w0wacdm}/runs*.txt`;
- outputs: `/share/lustre/mgatti/mocks_nu_v1/lpor_v2/`.

Running the legacy configuration (`--partition-method nnls --nu-lensing omega_m`) is not part of this campaign.

```bash
python3 campaign_ctl.py --conf campaign_nu_v1.conf            # dry run: lists what it would submit
sbatch -J ctl_heartbeat_nu_v1 -o logs/ctl_heartbeat_nu_v1.out \
       --export=ALL,HERE=$PWD,CAMPAIGN_CONF=campaign_nu_v1.conf ctl_heartbeat.sh
# stop: touch manifests_nu_v1/STOP_HEARTBEAT
```

`campaign_nu_v1.conf` sets up the campaign as follows:
- **Stages:** prep (IA halo lightcone), then baryons (κ_CMB only, since δ_b exists), then mocks.
- **Output:** `/share/lustre/mgatti/mocks_nu_v1/lpor_v2/runs<SUITE>/<run>`.
- **Job names:** prefix `N1`, mock tags `N13`/`NSM`/`N64`, distinct from the running campaigns.
- **Seeds:** those of the existing mocks (sim id `runs<SUITE>/<run>`), so old and new mocks are matched realisations.
- **Running campaigns:** neither the lpor_v2 nor the historical campaign is touched.

Expected cost for ~65 wCDM/w0waCDM simulations (halo IA only, 2 draws × 4 rotations × 4 samples = 32 mocks):

| step | node-h |
|---|---|
| prep | ~13 |
| κ_CMB, incl. extraction | ~7–13 |
| mocks | ~40 (CORES64 0.63 node-h/sim) |
| CPU statistics | ~8 |
| GPU statistics | ~4 |
| **total** | **≈ 75–80** |

The ν reconstruction adds ≤ 1 min per simulation.

New storage is about 2.5 GB of mocks plus 0.05 GB of κ_CMB per simulation, ≈ 0.2 TB in total, **plus the IA halo
catalogues** (`halo_catalog_ia.parquet`, 25–31 GB each, ≈ 1.6–2 TB for ~65 simulations). This campaign has no tsz stage,
and since bdc2848 `--cleanup` deletes a catalogue only after tsz_done.json, so the catalogues are **not** transient here:
they stay until removed by hand after validation (section 6, step 4). Peak ≈ 2.2 TB; check `MIN_FREE_TB` headroom first.


**Other campaigns running with this release.** campaign_lpor_v2.conf and campaign_lpor_v2_aggressive.conf (wCDM/w0waCDM
production, tSZ stage) pick up the new defaults automatically when they run from this checkout:
- **TF runs:** restrict + omega_m.
- **CLASS runs:** restrict + cb_recnu. κ_CMB in their baryons stage also uses cb_recnu.
- **Retained-mock directories:** `make_mocks.check_mocks_config` refuses to add mocks of the new configuration to a
  directory that already holds legacy (nnls + omega_m) mocks (SystemExit). Report such partially finished simulations;
  do not force them. They are regenerated in `mocks_nu_v1`.
- **tSZ stage:** independent of the lensing source and of n(z). Its maps are not regenerated.

## 5. Statistics

Run these on the new root (`MOCKS_BASE=/share/lustre/mgatti/mocks_nu_v1/lpor_v2`, a new `STATS_BASE`, e.g.
`/share/lustre/mgatti/stats_nu_v1`), with the frozen measurement configuration of the checkout:
- **CPU:** `measure/slurm/make_manifest.sh <SUITE> 40`, then `submit_measure.sh production <chunk>`.
- **GPU:** `submit_measure_gpu.sh <chunk> --stats dst i3pcf`, wherever the GPU measurement runs (CESGA or NERSC; copy
  the mocks there). The i3PCF pair files are verified by the script.
- **Statistics included:** κ_CMB statistics (`kappa_cmb_2048_b{b}.npy` in measure.json), so the WL × κ_CMB crosses
  are remeasured.
- **Statistics not included:** no tSZ maps exist on Hypatia and measure.json has no tSZ observable, so there is no
  WL × tSZ to redo here.
- **Provenance:** CPU `meta/json` now carries `mock_provenance` (partition, ν mode, reconstruction, commit) per
  observable.

## 6. Validation before the new products replace the old

1. Run `nu_regen_check.py` on **every** regenerated simulation (`--commit <COMMIT>`, NEW OLD pairs). All must pass: a missing kappa_cmb_2048_meta.json, control.par or mocks_config.json, a different git commit or git_dirty true is a failure. Report the JSON.
2. Report the median and range of the κ_CMB `300-1000` ratio and of f_cb. The ratio is expected to be ≈ 1 − 2 f_ν × (native
   fraction ≈ 0.4) − small, i.e. 0.985–0.999.
3. For 5 simulations, report the CPU-statistics mom2 ratio new/old per sample and bin. Expect about f_cb² to 1, with
   restrict changing mom2 by ≲ 0.5% (NERSC matched comparison: KB `abcde-matched-mock-comparison`).
4. With no tsz stage in this campaign, `--cleanup` keeps the IA halo catalogues (`halo_catalog_ia.parquet`, 25–31 GB,
   ~2 TB in total; bdc2848 deletes them only after tsz_done.json). Delete them in `mocks_nu_v1` once steps 1–3 pass.
5. Only after the user approves, point the training-set manifests at `mocks_nu_v1`. Keep the old CLASS-mode products
   until then.
