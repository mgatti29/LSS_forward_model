# Summary-statistics measurement of the DES Y6 / DECADE mocks

One driver (`measure_mocks.py`) reads the mocks (`mock_{model}_b{b}_r{r}_{DESY6,NGC,SGC,BFD}.npy`,
`kappa_cmb_2048_b{b}.npy`), prepares the convergence maps once per field and computes the selected statistics. The
estimators are survey independent and live in the package:

| module | content |
|---|---|
| `LSS_forward_model/summary_statistics.py` | frames (exact rotation permutations), KS E mode, harmonic smoothing, moments, peaks/minima, fast Minkowski functionals (all three are the production estimators, regression-tested bit for bit), PDF and cumulants (new), the production bin-edge algorithm for extrema |
| `LSS_forward_model/i3pcf.py` | optional GPU integrated shear 3PCF (pixpoint), the production estimator and shear preprocessing of `Projects/RR2/run_i3pcf.py` |

Requirements: python >= 3.9 (tested 3.11), numpy, scipy, healpy >= 1.16 (tested 1.18) and the package on `PYTHONPATH`
(or `pip install -e`). The package imports its submodules lazily, so the CPU statistics never load CCL, CAMB, GLASS,
BaryonForge or a GPU library; only `--stats i3pcf` needs the GPU stack (pixpoint, cupy). The generic functions contain
no site paths; paths in `config/measure.json` are relative to this directory or expand `$VARS`/`~` (the production
products are in `config/reference/v1`; only the opt-in i3PCF/ACT entries point to NERSC files).

## Pipeline (per task = simulation, IA model, baryon draw, rotation)

1. Read the sparse mocks (per bin `e1, e2, idx_`; BFD also `n_source`). Noise-only and noiseless maps are not needed
   by any statistic (the production estimators use the observed `e1, e2` only).
2. Per field: zero-filled shear maps (merged footprints: later surveys overwrite earlier ones, as in production) ->
   KS E mode, 50 <= l <= 2000 -> data frame -> smoothed maps at all scales, written to a per-task scratch directory
   (float32 by default) and released from memory.
   * mdet / DECADE mocks are stored in the rotated simulation frame: the E map is moved to the data frame with the
     exact HEALPix permutation of the rotation and transformed again (production order). Rotations 2, 3 include
     the north-south mirror; a scalar map needs no sign change.
   * BFD (count estimator) mocks are made in the catalogue frame, which is the data frame: no rotation.
   * kappa_CMB (NSIDE 2048, simulation frame, noiseless) is permuted to the data frame at its native resolution,
     multiplied by the ACT mask, band-limited (50 <= l <= 2000) and smoothed like the galaxy fields.
3. Statistics load the maps of one scale at a time. The mask of a set is that of its first field (bin 0 in
   production). Fields used by several sets are prepared once and deleted after the last set that needs them.
4. Output `stats_{model}_b{b}_r{r}.npz` (in the simulation directory, or `--out/<suite>/<run>/`), written atomically
   after every set: `<set>/<stat>/values` (float64), `labels`, `config_hash`; `params/<observable>/<key>` (cosmology,
   nuisance, IA, SC parameters of each sample, nuisance and IA parameter files); `meta/json` (ids, configuration, code
   version = package git hash + file hashes, timings, peak RSS, CPU time). A (set, stat) with the same configuration
   hash is skipped; another hash is an error unless `--rerun`. Scratch is removed at the end of each task, also on
   failure or SIGTERM.

## Statistics (`config/measure.json`)

| stat | definition | entries per 4-bin set |
|---|---|---|
| moments | full-sky uncentred <k_i k_j>, <k_i k_j k_k>, i <= j <= k (production) | 70 + 140 |
| peaks | maxima / minima (strictly above / below all 8 neighbours, tested on the mask) of single maps and pair / triple / all-bin sums, histograms in 14 bins between frozen per-sample edges (`config/reference/v1/<SET>_extrema_edges.npz`, separate for peaks and minima, per combination and scale) | 2940 |
| minkowski | fast eStats estimator (production, historical configuration), 14 thresholds on [-3.5, 3.5] in units of each map's rms | 4410 |
| pdf | fraction of mask pixels per bin of x = (kappa - mean_fid)/rms_fid with the frozen fiducial normalisation of the sample, combination and scale (`config/reference/v1/<SET>_pdf_norm.npz`), 20 bins on [-4, 4], underflow, overflow, map mean, map rms | 2520 |
| cumulants | unstandardised k2, k3, k4 of the field on the mask pixels (float64), 15 combinations | 315 |
| i3pcf | GPU, 218 features (4 bins), optional | 218 |

Default (production) sets, user decision 2026-12-05: the four galaxy samples are measured separately, DESY6
(metadetection), BFD, SGC and NGC (DECADE), each with its own data vector; joint data vectors are built later by
concatenation (and joint compression / SBI likelihood that learns the correlations between samples), see
`collect_stats.py`. Optional (`"default": false`, run only when named with `--sets`, not in production):
* DESY6+SGC: the contiguous combination. DECADE SGC borders DES Y6 on the southern sky (shared boundary of ~29k
  NSIDE-1024 pixels, 110 deg2 overlap, run050 data-frame footprints: DES Y6 4825, SGC 4135, NGC 6392 deg2;
  `/global/cfs/cdirs/m5099/des_decade_run_outputs/measure_validation/footprints_desy6_sgc_ngc.png`).
* DESY6+SGC+NGC: historical production merge (NGC is disjoint from both).
* DESY6xKCMB, BFDxKCMB: CMB lensing, off until realistic ACT mocks (reconstruction noise, observational effects) exist.

Merged fields merge the pixel shear before KS, later surveys overwriting earlier ones as in production. BFD is not
merged with the others (different frame; the driver refuses it). The `default` flag is not part of the configuration
hash, so switching a set on or off does not invalidate its outputs. Valid pixels of a field = its stored `idx_`
(identical to the production `e2 != 0` on every historical and new mock checked; non-finite stored shear is an error).

### Data-vector size (final definition, 2026-12-05)

Per 4-bin sample: 7 scales x [30 moments (10 second + 20 third order) + 15 field combinations (4 single bins, 6 pairs,
4 triples, all four summed) x (2 x 14 extrema bins + 3 x 14 MF thresholds + 24 PDF entries + 3 cumulants)]
= 210 + 2940 + 4410 + 2520 + 315 = **10,395**; the four samples **41,580** (peak totals, 210 per sample, are
diagnostics, not features). The PDF entries are 20 bins, under/overflow, mean and rms.

### Joint data vectors (`collect_stats.py`)

Each task file holds all four samples of one (simulation, IA model, baryon draw, rotation), so the correspondence is
by construction. `collect_stats.py OUT.npz ROOT... [--sets DESY6 BFD SGC NGC] [--stats ...]` stacks them into
`<set>/<stat>/values` (N_tasks x n) with one common row order (`index/{sim_id, model, baryon, rotation, file}`),
skips (and lists) tasks missing any requested entry, refuses differing configuration hashes or labels and duplicate
tasks, and checks that cosmology, baryonification and the IA draw are identical for the four samples of every task
(`params/shared/<key>`); per-sample draws (dm, dz, source clustering b and slope, n(z) row, IA noise fraction) are in
`params/<sample>/<key>`, the nuisance / IA parameter files in `params/nuisance/`, `params/IA/` (NaN where a key does
not apply, e.g. halo-IA parameters of NLA tasks).

## Measurement definition (user decisions 2026-12-05)

* Mean shear (user decision 2026-12-05): before the (unweighted) KS mass mapping, every shear sample's per-bin
  weighted mean shear is removed, identically for data and mocks (`maps.mean_subtraction`). Weights:
  `config/weights/v1/pixel_weights_{DESY6,SGC,NGC}.npz` (sum of catalogue weights per pixel; the weighted pixel
  mean equals the catalogue-level weighted mean) and `n_source` for BFD (N per pixel; = the count estimator's
  catalogue mean -Rbar^-1 sum Q / sum N). Removed means are stored per task (`mean_shear/<OBS>:<bin>`). The
  historical regression configurations (`tests/config_*.json`) have no `mean_subtraction` key: off.
* Smoothing: historical spherical top hat, radii 3, 6, 12, 24, 48, 96, 192 arcmin (`maps.kernel: "gaussian"` = FWHM,
  optional).
* PDF: 20 bins on [-4, 4] of the field normalised with a FIXED fiducial mean and rms per sample, tomographic
  combination and scale (not each mock's own rms); underflow, overflow, map mean and map rms retained.
* Cumulants: unstandardised k2, k3, k4 for all 15 combinations.
* Peaks / minima: historical 14 bins and algorithm (widest equal-width window, >= 100 extrema per bin and map), with
  sample-specific frozen edges from ~10-20 near-fiducial simulations including all rotations (IA models and baryon
  draws pooled), separately per kind, combination and scale; coverage checked across cosmologies before freezing.
* Minkowski functionals: fast implementation, historical configuration.
* Production sets: DESY6, BFD, SGC, NGC only; merged footprints, CMB lensing and the i3PCF optional, off by default.
* Not implemented (by decision): angular power spectra, flat-sky WPH / scattering transforms.

## Configuration products (`config/reference/<version>/`, applied unchanged to simulations and data)

The calibration pass uses the production map definition, i.e. the products are derived after mean subtraction:
reference outputs carry `<SET>/reference/maps_hash` (KS band, NSIDE, smoothing, dtype, mean subtraction and its
weights by content), `build_reference.py` requires one value and records it in `provenance.json` (`maps_hash`,
`maps_definition`), and `measure_mocks.py` / `measure_data.py` refuse products whose `maps_hash` differs from the
current configuration (products without it, e.g. dry-run test products, only give a warning).

| file | content |
|---|---|
| `<SET>_pdf_norm.npz` | `mean_<combo>_<j>`, `rms_<combo>_<j>`: fiducial normalisation (average mask mean; sqrt of the average mask variance over the calibration maps) |
| `<SET>_extrema_edges.npz` | `peaks_<combo>_<j>`, `minima_<combo>_<j>`: 15 edges each (14 bins); `<combo>` = field positions joined by `_` (e.g. `0_2_3`), `<j>` = scale index |
| `provenance.json` | calibration simulations / maps and their cosmologies, algorithm settings, code version, file hashes, fraction of calibration extrema outside the edges |

The content hash of the products used by a statistic is part of its configuration hash, so outputs made with other
products are never mixed (the driver refuses to overwrite them without `--rerun`; `collect_stats.py` and
`coverage_report.py` refuse mixed hashes). To apply the definition to the data, point the observables of the data
maps at the same configuration (same `config/measure.json` and products).

Building them (Hypatia, where the mocks are):
1. `select_sims.py PREFIX $(cat manifests/runsX/all.txt)`: calibration = the 16 simulations nearest the fiducial
   (Omega_m 0.3, S8 0.8, w0 -1, wa 0; distance scaled by the spread of the candidates), coverage = 40 further
   simulations spanning the parameters (extremes, then farthest-point sampling).
2. Calibration pass: `measure_mocks.py SIMS --stats reference --out CAL` (16 sims x 16 maps = 256 maps per sample).
   Per map, combination and scale it stores the mask mean, variance and the extrema heights (int16 in units of
   1e-3 map rms, ~60 MB per task, ~15 GB for 256 maps) in `reference_<model>_b<b>_r<r>.npz`.
3. `build_reference.py config/reference/v1 CAL` (window search grid fine_factor 50, see its docstring): two passes over the files (pooled min/max, then fine histograms:
   `edges_from_fine_counts` gives exactly the pooled-sample edges, unit-tested), writes the products; refuses to
   overwrite a non-empty version directory.
4. Measure the coverage simulations with the new products, `coverage_report.py PREFIX OUT`: fraction of extrema
   outside the edges and of PDF pixels outside [-4, 4] per sample, combination, scale (mean, 95th percentile, max,
   worst mock with cosmology). Freeze (commit the products) only after reviewing it.

## Running on a cluster (`slurm/`)

Site independent; everything site specific is in one environment file passed as `MEASURE_ENV`:

1. `cp slurm/env_template.sh <site>/env.sh` and set `LFM` (clone of GitHub main), `MOCKS_BASE`, `STATS_BASE`,
   `LFM_SCRATCH` (fast scratch, ~1.5 GB per worker, not RAM-backed tmpfs), the python activation and
   `CPUS_PER_WORKER_FACTOR` (2 on SMT nodes where `srun -c` counts hardware threads, else 1). Hypatia example:
   `../hypatia/measure/env.sh`.
2. `MOCKS_BASE=... bash slurm/make_manifest.sh SUITE [N_PER_JOB]` -> `manifests/runs<SUITE>/all.txt` and chunks.
3. Benchmark one node: `MEASURE_ENV=... sbatch -N 1 --exclusive slurm/bench.sh SIM` (K workers x T threads grid,
   `tests/bench_summary.py` prints tasks/hour and memory) and choose K, T.
4. `MEASURE_ENV=... sbatch -N 1 --exclusive -t 1-00:00:00 [-p PART] slurm/submit_measure.sh reference|production
   MANIFEST K T`; one job per node and manifest chunk (split the manifest for 2-3 nodes). Resumable.
5. `collect_stats.py` assembles the data vectors (refuses mixed configuration hashes).

## Observed data (`make_data_maps.py`, `measure_data.py`; NERSC)

1. `make_data_maps.py DATA_DIR [--compare-mock SIM]` writes `DATA_DIR/data_<SAMPLE>.npy` in the sparse mock format
   (`{bin: {e1, e2, idx_, n_source}}` + `data_provenance`) from the catalogues the mock makers use
   (`../config/large_inputs.json`, staged in `$DES_DECADE_INPUTS`, sha256 recorded):
   * DESY6 (mdet), SGC, NGC: `sum w e / sum w` per NSIDE-1024 pixel on `sum w > 0` (= mock pixels at rotation 0);
   * BFD: count estimator `g = -(1/N) Rbar_code^-1 Q` on N >= 3 with the global full-catalogue response of
     `BFD_light_N3_meta.json` (`bfd_utils.make_bfd_map_count`, unrotated; mask = the mocks' mask file). Not the
     historical ML estimator.
   * Convention: catalogue shears enter as `(-e1, +e2)`, as in the historical data vectors (mocks carry
     `-gamma(GLASS)`). Data are in the catalogue frame: no rotation, permutation or reflection.
2. `measure_data.py DATA_DIR --out OUT [--sets ...] [--stats ...]` runs `measure_mocks.run_task` on them with the
   production configuration, only switching the shear observables to `data_<OBS>.npy` in the catalogue frame. Same
   products (missing ones are an error, nothing is derived from the data), labels and order as the mocks; output
   `OUT/<name>/stats_data_b0_r0.npz` with `config_hash`, `mock_config_hash` (= the mocks' hash of that set and
   statistic), `definition_hash` and `data/provenance`.
   Mean subtraction (production default): `maps.mean_subtraction = {"per": "bin", "weights": {OBS: W}}`
   removes each sample's per-bin weighted mean shear before KS, identically for data and mocks (no mock
   regeneration). W = `pixel_weights_<SAMPLE>.npz` of make_data_maps.py (sum w per pixel, data frame; moved to the
   simulation frame of rotated mocks), `n_source` (BFD: N, i.e. the count estimator's catalogue mean
   -Rbar^-1 sum Q / sum N) or `uniform`. With these weights the map-level operation equals the catalogue-level
   subtraction. The removed means are stored as `mean_shear/<OBS>:<bin>`; the weights enter the hash by content.
   Study: `tests/mean_shear_study.py`.
3. `tests/validate_data.py`: historical data vectors (`tests/config_historical_data.json`), sign (kappa_E x
   foreground density, mdet x BFD), labels/hashes against a mock output. All four catalogues are unblinded
   (user, 2026-12-05): no blinding step.

## Usage

```bash
export OMP_NUM_THREADS=8
python measure_mocks.py /global/cfs/cdirs/m5099/DESY6_mocks_new/runsW/run050 [--models halo nla] [--baryons 0 1] \
    [--rots 0 1 2 3] [--sets DESY6 BFD] [--stats moments peaks] [--out DIR] [--scratch DIR] [--worker I/N]
```
Under Slurm every task of `srun -n N` takes the tasks `SLURM_PROCID::SLURM_NTASKS`. Scratch: first usable of
`--scratch`, `$LFM_SCRATCH`, `$SLURM_TMPDIR`, `$TMPDIR`, `$PSCRATCH`, `$SCRATCH`, cwd; RAM-backed tmpfs (Perlmutter
`/tmp`) is skipped.

## Tests (`tests/`)

All in git. `test_summary_statistics.py` runs anywhere (comparisons with the 2026-04/05 production scripts only when
`LFM_RR2_DIR` points to them, otherwise independent checks); `compare_outputs.py` checks bit-identity of two output
trees; `bench_node.sh`/`bench_summary.py` benchmark a node. The regression and frame scripts need inputs that exist
only at NERSC (set `LFM_RR2_DIR`, `LFM_DESY3_DIR`, `LFM_FRAME_TEST_SIM`, `LFM_ACT_MASK`, `LFM_SCRATCH`).

* `test_summary_statistics.py`: rotation permutations = production `unrotate_map`; vectorised extrema = production
  loop; restricted Minkowski = production full-sky function; cumulant closed forms, additivity, Gaussian fields;
  PDF normalisation; moments = production `compute_moments`.
* `regression_production.py`: one historical NERSC mock (`maps_Gower_baryonified_*.h5`): maps, moments, peaks and
  Minkowski functionals against the production functions and the stored 2026-04/05 outputs.
* `validate_frames.py`: new mocks: mdet x BFD correlation per rotation (frames), shear-first rotation with/without the
  mirror sign, kappa_CMB x galaxy correlations (frame of kappa_CMB).
* `test_known_shear_frames.py` (regression test): a known kappa (Gaussian field + compact blob) in the simulation frame
  and its exact shear are turned into mocks as the generators do (metadetection: simulation frame, no sign change;
  BFD: catalogue frame with the rot 2/3 e2 flip; kappa_CMB scalar) on the real run050 footprints and run through
  `Fields.prepare`; the E maps must recover the data-frame truth (> 0.98; measured 0.992-0.994, cut-sky leakage), the
  wrong variants (extra flip, missing generator flip) must fail (|r| < 0.1), and the i3PCF shear pull-back must equal
  the exact data-frame shear.  `python test_known_shear_frames.py OUT_DIR [--rots 0 1 2 3]`, ~15 min, exit code 1 on
  failure.  Output of 2026-12-04: `/global/cfs/cdirs/m5099/des_decade_run_outputs/measure_validation/frame_known_shear/`.
* `bench_node.sh`: node throughput for K workers x T threads.

## Validation results (2026-12-04)

* Regression (runsT/run001 DESY6, noise 0, rotations 0-3, `--maps-dtype float64`): E maps, smoothed maps and masks
  identical to production `pre_process_maps`; mom_2 (70), mom_3 (140), peaks_minima (2940) and minkowski (4410)
  bit-identical to the stored 2026-04/05 production outputs, also through the full driver.
* float32 scratch (default): moments <= 1.6e-5 relative, 0-6 of 2940 extrema counts change by one, MFs <= 7.5e-5.
* Frames (runsW/run050): mdet x BFD 24' correlations rotation independent (0.07-0.40 per bin); the rot 2/3 e2 flip
  is required; kappa_CMB x bin 4 = 0.24-0.35 in the data frame, 0.002-0.007 unrotated.
* Outputs: `/global/cfs/cdirs/m5099/des_decade_run_outputs/measure_validation/`.

## Validation of the final definition (2026-12-05, job 62684643)

Outputs: `/global/cfs/cdirs/m5099/des_decade_run_outputs/measure_validation/definition_20261205/`.
* Unit tests 24/24 (incl. fiducial PDF normalisation, `equal_width_edges` == production
  `choose_equal_width_range_fast`, accumulated-histogram edges == pooled edges).
* Historical configuration through the new driver (float64, runsT/run001 rot 0, 2): all 10 (stat, rotation) vectors
  bit-identical to the 2026-12-04 driver outputs (= production); regression against the production functions and the
  stored 2026-04/05 outputs (rot 0): moments, peaks/minima, Minkowski functionals identical; known-shear frame test
  passed (rot 0-3).
* Calibration chain on runsW/run050 (one simulation, 16 maps; machinery test, not production products): reference pass
  (~590 s per task, 16 workers x 2 threads), `build_reference.py`, measurement with the test products (~790 s per
  task at that low node load), `coverage_report.py` (consistent with the build diagnostics; PDF pixels outside +-4
  fiducial rms 0.03%), `collect_stats.py` (16 x 41,580, 40 shared parameters checked).
* Extrema window search grid: with the historical fine_factor 5 the pooled edges left 1.4-2.3% (max 11.7%) of the
  calibration extrema outside; fine_factor 20: 0.2-0.4% (max 0.7%); 50 (default): 0.2-0.3% (max 0.5%).

## Node benchmark (Perlmutter CPU, 128 cores / 256 threads, 512 GB; `tests/bench_node.sh`)

One task = one (model, baryon draw, rotation) of runsW/run050 with the 7 sets of the first configuration (incl. the two
kappa_CMB sets, without DESY6+SGC+NGC) and all CPU statistics
(moments, peaks, minkowski, pdf, cumulants; ~25 fields x 7 scales). K workers x T threads, one `srun -n K` step.

| K x T | wall (s) | tasks / node-h | core-h / task | CPU util | node mem peak | maxRSS / task | scratch / task |
|---|---|---|---|---|---|---|---|
| 16 x 8 | 643 | 89.6 | 1.43 | 0.37 | 78 GB | 2.8 GB | 4.4 GB |
| 32 x 4 | 984 | 117.1 | 1.09 | 0.51 | 112 GB | 2.8 GB | 4.4 GB |
| 64 x 2 | 1800 | 128.0 | 1.00 | 0.67 | 174 GB | 2.8 GB | 4.4 GB |

Mean seconds per task at K=64: mass_map (KS + band limit, 2 x map2alm/alm2map per field) 570, minkowski 305, peaks
207, moments 123, smooth 122, pdf 119, cumulants 80, rotate 70, read 15, write 12. The spherical harmonic
transforms dominate. Going from 16 x 8 to 64 x 2 makes each task 2.9x slower (mass_map 3.8x), but quadrupling
the number of workers still raises node throughput (CPU utilisation 0.37 -> 0.67): the threaded parts scale poorly, so
more, thinner workers win. Memory (<= 3 GB per worker) and scratch (4.4 GB per worker, ~280 GB per node at K=64; use
`$PSCRATCH`, not RAM-backed `/tmp`) are not limiting. Four-sample production configuration (2026-12-05; from the per-set completion times of the K=64 x 2 benchmarks,
which measure DESY6, NGC, SGC, BFD first: mean 1225 s, max 1288 s per task on both nodes, the same within 1%):
~0.72 core-h per task, ~175 tasks / node-h, i.e. 16 tasks = ~0.09 node-h per simulation (~11 simulations per
node-hour; ~90 node-h per 1000 simulations), ~60% of the six-set cost (2487 s per 64 tasks, 92.6 tasks / node-h,
job 62620130) and output ~0.45 MB per task. K=128 x 1 gave no gain (job 62620130: >= 3637 s for 128 six-set tasks,
265 GB node memory). Use K=64, T=2 (`run_measure.sh 64 2 SIM...`). For the seven-set configuration of the table:
~1 core-hour per (mock, rotation), 16 tasks (2 IA models x 2 baryon draws x 4 rotations) = 0.125 node-hours per
simulation, i.e. ~8 simulations per node-hour.
