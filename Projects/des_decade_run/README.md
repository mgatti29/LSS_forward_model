# DES / DECADE / BFD shear mocks: halo IA + source clustering v2

`make_mocks.py` makes the DES Y6 metadetection, DES Y6 BFD, DECADE NGC and DECADE SGC shear mocks (plus noiseless
kappa_CMB, NSIDE 2048) for one Gower St simulation: per baryon draw (`delta_b_1024_{0,1}.npy`) and rotation, one IA draw
shared by the four samples; per sample an n(z)/m draw, a source-clustering draw and the map maker
(`lensing.make_WL_sample`, `bfd_utils.make_BFD_sample`).  Resumable; writes `mocks_done.json` with the package git hash.

## Contents

| path | content |
|---|---|
| `make_mocks.py` | driver (one simulation per call) |
| `PRIORS.md` | adopted SC and IA priors and rationale |
| `config/ia_priors.json` | IA priors: halo IA (default) and NLA |
| `config/sc_priors.json` | production source-clustering prescription lpor_v2: per-bin SC bias box, sc_removal products (file + sha256) |
| `config/sc_priors_historical.json` | historical SC prescription (des_decade_v0.3), `--sc-prescription historical` |
| `config/decade_fd_mask.json`, `footprint_cut.py` | permanent DECADE NGC/SGC footprint cut C0.3 (masks + sha256), default for mocks and data |
| `config/samples.json` | the four samples: catalogue, n(z)/m model, SC calibration, map maker |
| `config/large_inputs.json` | catalogues and n(z)/m realisations staged outside git (file name, size, sha256, NERSC source) |
| `data/` | SC v2 calibrations (`SC_v2_*_nside1024_sim1.json`) and mean n(z) of each sample |
| `hypatia/` | campaign controller (`campaign_ctl.py`, `campaign.conf`, `campaign_lpor_v2.conf`), `run_node.sh`, `node_settings.sh`, `make_manifest.py`, `smoke_test.sh` |
| `measure/` | summary-statistics measurement of the mocks (moments, peaks/minima, Minkowski functionals, PDF, cumulants per sample; `LSS_forward_model.summary_statistics`), calibration of the frozen PDF normalisation and extrema edges, coverage check, joint data vectors; see `measure/README.md` |
| `hypatia/measure/` | measurement jobs on Hypatia: `env.sh`, `make_manifest.sh`, `bench.sh`, `submit_measure.sh reference\|production` |

## Model choices (package defaults, des_decade_v0.3)

* Halo IA: virtual-halo model, local cap s = min(1, sqrt(var_noise / var_IA)) per pixel, IA term divided by the
  source-clustering density D (`ia_over_D=True`).  NLA: pure NLA (`nla_over_D=False`, no b delta term on the IA);
  source clustering acts on the gravitational shear and on the noise.
* Source clustering, production prescription lpor_v2 (2026-12-18, user decision; `config/sc_priors.json`, PRIORS.md):
  Poisson noise model, bias per bin with a within-bin z slope drawn from the per-bin box [0.6,1.8], [0.7,2.0],
  [0.8,2.6], [1.0,2.8]; the observed SC is removed from the rotated-noise maps with precomputed LPO-r products
  (`sc_removal_<S>.npz`, staged in `$DES_DECADE_SC_PRODUCTS`, default
  `/global/cfs/cdirs/m5099/des_decade_run_outputs/sc_noise_unified/v2/production`, sha256-checked) and the simulated SC
  of the simulation's density is injected; analytic per-realisation variance normalisation per bin, no kurtosis
  matching.  DECADE NGC/SGC on the C0.3 footprint (DR3 fracdet < 0.3 pixels removed from mocks and data).
  `--sc-prescription historical` reproduces the des_decade_v0.3 mocks (U[0.8,1.7], calibrated noise, uncut DECADE)
  bit for bit.  One prescription per output directory (`sc_prescription.json`): directories holding historical mocks
  are refused for production, so new mocks need a separate `--out`.
* BFD: count-normalised estimator, g = -(1/N) Rbar^-1 Q, N >= 3 mask (`cat_BFD_N3`, `mask_BFD_N3`, `meta_BFD_N3`).
* Rotations 2, 3 mirror the sky; BFD maps are in the catalogue frame, the other samples in the simulation frame.

## Large inputs

`DES_DECADE_INPUTS` (default `/global/cfs/cdirs/m5099/des_decade_run_inputs`, symlinks at NERSC) must contain the files
of `config/large_inputs.json`, except `cat_BFD` (unused).  On Hypatia: `rsync -L` to `/share/lustre/mgatti/des_decade_run_inputs`.
The production SC prescription also reads the six frozen SC products listed under `sc_products` of the same file
(`sc_removal_{DESY6,BFD,NGC_fd03,SGC_fd03}.npz`, `decade_fd03_mask_{NGC,SGC}.npz`, sha256-checked at load) from
`$DES_DECADE_SC_PRODUCTS`; on Hypatia: `rsync -L
/global/cfs/cdirs/m5099/des_decade_run_outputs/sc_noise_unified/v2/production/
/share/lustre/mgatti/des_decade_run_inputs/sc_noise_unified_v2_production/` (the default of `hypatia/env.sh`;
`hypatia/smoke_test.sh` checks size and sha256).

## Hypatia

Staged pipeline (`make_mocks.py --stage prep|baryons|mocks`, several simulations per node with `--workers`), run by the
campaign controller `hypatia/campaign_ctl.py` (configuration `hypatia/campaign.conf`, jobs `hypatia/run_node.sh`,
workers per node `hypatia/node_settings.sh`, heartbeat `hypatia/ctl_heartbeat.sh`).

* `campaign.conf`: the campaign started before 2026-12-18, `SC_PRESCRIPTION="historical"` (pinned: its mocks stay
  identical to those already made), outputs in the simulation directories.
* `campaign_lpor_v2.conf`: regeneration of the LCDM suites runsX/runsW with the production prescription lpor_v2 + C0.3
  into `OUT_ROOT/OUT_TAG/runs<SUITE>/<run>` (`make_mocks.py --out-root`), stages prep (IA halo lightcone, rebuilt: the
  historical one is deleted after its mocks) and mocks; the baryonified densities of the simulation directories are
  reused (never rebaryonified), kappa_CMB is not recomputed.  Own manifests (`manifests_lpor_v2`), job names (`L2...`)
  and heartbeat; see the header of the file for the launch commands.
* `sbatch -p CORES64 --exclusive --mem=0 hypatia/smoke_test.sh SUITE RUN_DIR`: one simulation from the tarballs, the
  three stages into a scratch directory (`SC_PRESCRIPTION`, default production); checks the staged inputs and SC
  products first.

Validation and prior studies (tests, end-to-end checks, prior tests, data preparation) are kept outside the repository.
