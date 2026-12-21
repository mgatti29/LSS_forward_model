# CosmoGridV1 auxiliary ensemble: feasibility, compatibility and cost (Project B, v0 pilot, 2026-12-20)

Production code: /pscratch/sd/m/mgatti/lfm_sc_lpor_batched (des_decade_v0.4 + 1 docs commit; package files identical),
imported unchanged. lpor_v2, gamma = 0, C0.3 DECADE footprint, production n(z)/m realisations and noise products.
Nothing in production code, configs, the frozen GPU pipeline or wl_dr1_sbi was modified. The campaign was NOT launched.

## 1. Inventory (/global/cfs/cdirs/des/cosmogrid, group des, read-only, owner tomaszk7)
| set | cosmologies x runs | compressed_shells (NSIDE 2048 counts) | pkd_halos (FoF) | Halofile (MinParts 100) | CG baryonified (NSIDE 512) | total |
|---|---|---|---|---|---|---|
| grid | 2500 x 7 = 17,500 | 17,500, 53.2 TB | 17,500, 21.1 TB | none | 17,500, 11.1 TB | 85.6 TB |
| fiducial (+12 derivative) | 17 entries x 200 = 3,400 | 2,600 (13 cosmologies), 8.2 TB | 2,600, 3.2 TB | 2,600, 2.1 TB | 3,400, 2.2 TB | 15.7 TB |
| benchmarks (box_size, fiducial_bench, particle_count, redshift_resolution) | 4 x 5 | 15 (redshift_resolution only FITS) | 20, 0.25 TB | 20 | 20 | 0.4 TB |
All 20,920 run directories complete and readable. No transfer needed (read in place). Formats and conventions: see
cg_adapter.py docstrings; 69 shells z 0-3.5 (uint16 counts, RING), FoF 276-byte records (positions int32 / 2^31 box
units), nMinMembers 150, b = 0.2, M_FoF in rho_crit,0 L^3 units (same as Gower).

## 2. Coverage (reports/coverage/)
LCDM 5-D vs 801 Gower LCDM production sims: overlapping 346, boundary 438, out-of-domain 1716 (in box 1431, in hull 366);
overlapping with |w0+1| < 0.1: 125. wCDM 6-D vs Gower LCDM + wCDM design proxy (1648 points): 714 / 669 / 1117.
All 13 fiducial/derivative cosmologies are 'overlapping'. Fixed differences: sum m_nu = 0.06 eV (3 x 0.02) vs Gower
0.06-0.14; wa = 0; Omega_m includes nu and s8 is total-matter sigma_8 in both (checked vs CAMB to < 3e-4).

## 3. Numerical compatibility (reports/compatibility/)
Noiseless DES Y6 tomographic kappa (Born, glass, production downgrade 2048 -> 1024), ratio to Limber/Mead x pixwin^2.
Theory-normalised double ratio CosmoGrid(cosmo_172798, 7 runs) / Gower Fiducial big (8 runs), bins 1-4:
l 30-100: 1.006/0.999/1.000/1.008 (+-0.01); 100-300: 0.995/0.999/1.000/0.999 (+-0.005);
300-1000: 0.994/0.997/1.001/1.002 (+-0.003); 1000-2000: 0.994/0.994/0.996/0.998 (+-0.002).
CG fiducial (Omega_m 0.26) sits +2-4.5% above the Mead prediction at l < 300 (fiducial and fiducial_bench seeds alike),
not seen at cosmo_172798 or in Gower: theory-model accuracy at low Omega_m or CG large-scale feature; open.
Benchmarks (paired seeds): particle_count (2048^3) / standard: +0.2/+0.5/+1.1-1.5/+1.2-1.8% at l 30-100/100-300/
300-1000/1000-2000 (resolution); box_size (2250 Mpc/h): consistent within 0.5% at l > 100.
Particle shot noise of the CG shells: 2.0/1.4/0.9/0.8% of C_kk at l = 1000 and 7.4/4.9/3.0/2.4% at l = 2000 (bins 1-4);
particle_count benchmark 0.1-0.5%.
HOS (noiseless kappa, Gaussian FWHM 5/10/20'): CG(172798)/Gower variance 0.996-1.007; S3 +3-5% (3-6 sigma) but
0.98-1.00 after the first-order Omega_m rescaling (Omega_m 0.303 vs 0.319); S4 +4-10% (1-3 sigma); peak counts within
1% at nu < 3, +1-5% at nu > 3. particle_count/standard: S3, S4 within 1%, variance +0.5-1%.
Production CPU statistics on full mocks (stats_vs_gower.*; local-linear prediction from the 60x4 nearest Gower LCDM
production realisations, z per entry): DESY6 and BFD median |z| 0.35-0.62, mean z within +-0.4, fraction |z| > 3
< 1% (consistent with one noisy realisation). NGC/SGC disagree (Minkowski mean z ~ -31) because the Gower LCDM CPU
archive predates the C0.3 footprint cut (its stats carry no decade_fd_mask): not a CosmoGrid effect; NGC/SGC need a
reference measured with the v0.4 footprint.
Conventions verified: shell edges and comoving distances (CG com vs package < 2e-4), step mapping (Step = 140 - i),
HEALPix RING, pixel window handling (production downgrade), FoF frame (+0.5 corner, matches Halofile at 0.36').

## 4. Baryonification: production prescription exact, catalogue approximate
The production code path is used unchanged (BaryonForge Schneider19 shells, BARYON_PRIORS, M_FoF > 1e13 Msun, z < 1,
NSIDE 1024, no_calib) on the CosmoGrid gravity-only counts and converted CosmoGrid FoF catalogues. CosmoGrid's own
baryonified shells are never used. Difference: the CG FoF catalogue stops at 150 particles (1.5-3.9e13 Msun across
the grid, ~2.0e13 at the CG fiducial), so halos between 1e13 Msun and the floor are missing (Gower resolves them).
Measured on Gower Fiducial 1_big with the production call: removing halos below 10^13.3 (10^13.6) raises C_kk by
0.03-0.10% / 0.3-0.6% / 0.8-1.7% (0.1-0.4% / 0.9-1.9% / 2.6-4.8%) at l 100-300 / 300-1000 / 1000-2000 for a central
draw, about twice that for a strong draw; i.e. 3-6% (12-20%) of the baryonic suppression is lost.
Verdict: approximate; expected bias up to ~1-2% in C_kk at l > 1000 for typical cosmologies, up to ~5% for high Omega_m
(floor 3.9e13). Mitigation options: treat as CG-specific domain shift (pretraining only), or correct with a
per-cosmology transfer T(l) measured as above.

## 5-6. Production configuration and pilot: see production/ and pilot/ scripts, numbers in the handback report.

## 5. Production configuration (prepared, not launched)
production/cg_aux_v1.json (config + hashes of production configs/n(z)), production/cg_make_manifest.py ->
production/manifests/cg_aux_v1_tier{500,1000,2500}.txt (+ _classes.csv), production/cg_splits.py (grouped by
cosmology = N-body realisation, deterministic hash, test written once), production/cg_campaign.sbatch (-A des, array,
RUNS_PER_NODE, MEASURE_ON_THE_FLY). Driver cg_make_mocks.py imports make_mocks.py unchanged; two driver-level
safeguards: lensing fields computed in a forked child with OpenMP threads (parent stays single-threaded) and a pool
wrapper that keeps the job registered (production ForkedMap failed with KeyError after a pool worker was replaced).

## 6. Pilot (v0_pilot, /pscratch/sd/m/mgatti/cosmogrid_aux/v0_pilot)
Cosmologies: CG fiducial run_0000, cosmo_172798 (near Gower fiducial), cosmo_188195 (low Om, high s8),
cosmo_204482 (high Om, low s8), cosmo_002971 (corner: s8 1.22, S8 1.15, w0 -0.55, outside Gower box);
each baryonified + gravity-only, 16 mocks (4 rots x DESY6/BFD/NGC/SGC), production CPU stats; GPU dST (4 rots) and
i3PCF (2 rots) for the fiducial pair.
Per-run stage times (one node, 64 procs): read 27-31 s (3.1 GB, ~110 MB/s), downgrade 51-134 s, FoF extract 11-117 s
+ convert 3-5 s + lightcone 7-15 s, baryonify 105-198 s (6-13 M halos), lensing fields 48-73 s, 16 mocks 485-535 s
(16 procs, BFD-limited), driver RSS 56-63 GB + 78-85 GB children. Sample loading 310-356 s once per job.
CPU stats: 8 tasks in 440-476 s (8 workers x 8 threads, 1.8 GB each). GPU (4 A100): dST 8 mocks in 261 s
(incl. 48 s start-up; ~104 s GPU/mock); i3PCF 4 mocks in 1004 s.
Gravity-only vs baryonified (paired, CPU stats): mean |diff|/sigma 0.01-0.06 for weak draws, 0.15-0.43 for strong
draws (M_c > 1e14.5); dST |diff| < 0.3 sigma(rot) median, i3PCF up to several sigma(rot) in single entries.
Usage: CPU job 63533807 2.90 node-h (-A des), GPU job 63537470 0.39 node-h (des_g); pscratch ~55 GB.

## 7. Audit follow-up (2026-12-20)
- cg_campaign.sbatch fixed: parents OMP_NUM_THREADS=1, OpenMP only in the forked lensing child (64 threads), 2 driver
  streams per node (16 mock procs, 64 baryonify procs each), CPU stats on the fly, mocks deleted after 4 stats files.
  2-run pilot with the exact sbatch (job 63541618, cosmo_152014 + cosmo_172798): 35.3 min = 0.59 node-h, no deadlock,
  0 failed tasks; mocks 1705 s (incl. 5.3 min sample loading; per run 23 min per stream), stats 410 s; driver max RSS
  89 GB per stream; mocks bit-identical to the v0 pilot for cosmo_172798. Projected 12 runs/node: ~3.1 h,
  0.25-0.30 CPU node-h per cosmology -> 125-150 / 250-295 / 640-740 node-h for 500/1000/2500.
- Floor-matched transfer (masscut_gower_fid1_v2.json): monotonic in l and in the cut for every draw; at l 1000-2000
  bin 1 the cut-13.4 excess is +0.07% (lowMc), +2.5% (central), +5.0% (strong), +6.8% (prior corner); lost fraction
  of the suppression 3.6/10.4/5.0/5.2% -> not proportional to the suppression (peaks at intermediate M_c).
- Low-l excess: Omega_m ~ 0.26 grid points (cosmo_168548 near-twin of the fiducial, 162875, 055012; 7 runs each) do
  not show it; it is specific to the CosmoGrid fiducial/fiducial_bench set (same pkdgrav build and parameters;
  As-sigma_8 consistent to 2e-4).
- Baryon response in per-realisation noise units: reports/baryonification/baryon_response_noise_units.json.

## 8. Follow-up 2 and campaign scope (2026-12-20; campaign NOT launched)
Scope (user): 2,500 grid cosmologies x run_0 x one baryon draw (3 parameters, production prior, shared by the 4
rotations: verified for cosmo_152014, identical M_c/theta_ej/eta in sys_baryo_0.npy and in the params of all 4
rotations x 4 samples) x 4 rotations, no IA, all statistics; two stages (generate everything, then measure).
- Deletion safety: production/cg_verify_stats.py (4 rotations x {DESY6,NGC,SGC,BFD} x 6 CPU stats config_hash +
  non-empty values; GPU: 6 dST families x 4 samples, i3PCF 4 scales x 4 samples per rotation) and
  production/cg_finalize.py (worker exit codes + verifier; bookkeeping files). Tested: all 12 pilot stats dirs
  COMPLETE; a copy with BFD removed from one rotation and a truncated npz -> INCOMPLETE, mocks kept; worker-failure
  flag -> kept; GPU stage with one i3PCF file missing -> kept. cg_finalize now deletes only mock_noia_b0_r*_*.npy:
  delta_b_1024_0.npy and kappa_cmb_2048_*.npy are never deleted.
- Two-stage scripts: production/cg_generate.sbatch (keeps everything) -> cg_measure_cpu.sbatch (cg_finalize cpu
  --keep-mocks -> gpu_queue.txt) -> cg_gpu_pass.sh (dST + i3PCF 4 rotations, verify CPU + GPU, then delete mocks).
  cg_campaign.sbatch marked superseded. End-to-end tests: GPU pass on copies of 2 pilot runs (job 63547340: dST 4 rot
  352 s, i3PCF 2 rot 1190 s, both verified, mocks deleted, buffer 2.8 GB -> 0.4 GB); generation + CPU stage on
  cosmo_152014 (alloc 63553635: generation 1974 s incl. 9 min imports/sample loading, CPU stats 387 s, verified,
  queued for GPU).
- kappa_CMB: the CosmoGrid path did not produce it (production make_kappa_cmb reads Gower/Hypatia lightcone files).
  cg_make_mocks --kappa-cmb calls the unchanged production maps.make_kappa_cmb with only its shell reader redirected
  to the in-memory CosmoGrid NSIDE-2048 counts: NSIDE 2048 RING float32, dmo + b0 (201 MB each), 485 s per run
  (16 readers). Check (reports kappa_cmb_check.json in the run dir): dmo / halofit Limber = 0.99-1.01 at l 30-1000,
  0.985 at 1000-2000, 0.978 at 2000-3000, 0.89 at l 8-30 (box 900 Mpc/h replication + cosmic variance); b0/dmo =
  0.991 at l 1000-2000 for this draw. --keep-delta-b keeps delta_b_1024_0.npy (3.47 GB; 46 of 69 shells differ from
  the DMO downgrade).
- Noise units (reports/noise_calibration/noise_calibration.json): cosmo_172798 gravity-only runs 0-6 x 4 rotations.
  sigma_run / sigma_rot = 0.97-1.06 (median per sample/statistic; 16-84% of entries 0.90-1.19) for all 6 CPU families
  and 0.96-1.04 for the 6 dST families; scatter of the 4-rotation mean / sigma_run = 0.45-0.55 (~1/sqrt(4)). The
  rotation scatter is a faithful per-realisation noise unit for these footprints; the 4 rotations are nearly
  independent. baryon_response_noise_units_v2.json (sigma = N-body run scatter): CPU numbers change by <~20% except
  cumulants/moments of strong draws (p95 2.9 -> 3.4); GPU dST p95 decreases (v1 used only 3 dof).
- Low-l excess: cosmo_delta_s8_p (6 runs, seeds paired with cosmo_fiducial) has the same excess as cosmo_fiducial
  (R_theory bin 1 l 30-100 1.037 vs 1.036); paired (C/T)_s8p/(C/T)_fid = 1.000 +- 0.0004 at l 30-300, 0.996 at
  1000-2000. fiducial_bench (5 different seeds) shows it too (1.029). So it is common to 11 independent seeds at the
  fiducial cosmology and follows the theory derivative in sigma_8: not a seed fluctuation, not specific to the
  fiducial-run setup vs the derivative runs; still unexplained relative to the grid points (open).
- Common halo mass threshold (reports/baryonification/floor_units.json; masscut gower_fid1_v3/v4): the catalogue
  masses and the production mass_cut are both log10 M_FoF/Msun (rho_crit,0 L^3 unit, no h; the "Msun/h" in
  load_halo_catalog's docstring is a label only); 151 m_p = 10^13.389 for cosmo_172798 vs catalogue minimum
  10^13.386. Floors over the grid: 10^12.81-10^13.61 (median 13.33, p99 13.57). Gower transfer of a common cut vs
  10^13.0, l 1000-2000, bins 1-4:
    central (M_c 1e14, theta 6.5, eta 0.089): 13.55 -> C_kk +4.1/3.5/2.7/2.2%, suppression kept 81-84%;
                                             13.61 -> +4.9/4.2/3.2/2.7%, kept 78-80% (l 100-300: 87-88%)
    strong  (1e15, 8, 0.32):                 13.55 -> +8.3/7.0/5.3/4.4%, kept 91-92%; 13.61 -> +9.9/8.5/6.4/5.4%, kept 89-90%
    corner  (10^15.5, 10, 0.79):             13.55 -> +11.0/9.5/7.4/6.3%, kept 91-92%; 13.61 -> +13.1/11.4/8.8/7.5%, kept 89-90%
  Pros of a common cut (>= 10^13.61): identical, cosmology-independent halo selection definition across the grid
  (today the selection threshold moves from 10^12.81 to 10^13.61 with Omega_m), so the baryon model is one model and
  a Gower/Hypatia transfer T(l) can be calibrated at one matched cut. Cons: 10-22% of the l 1000-2000 suppression is
  removed (more for central/low-M_c draws, relative), i.e. the CosmoGrid baryon signal is a truncated version of the
  production one (C_kk +3 to +13% vs the 10^13 cut); the fraction of halo mass between 10^13 and 10^13.61 varies across
  the grid from 0.26 to 0.90 (Tinker08 proxy, 500 grid points; correlation with sigma_8 -0.97), so the missing part is
  strongly cosmology dependent and must be modelled or accepted as a domain shift; the cut also discards resolved halos
  for ~99% of the grid. Decision: user.
- Cost for 2,500 cosmologies (measured; generation per run, one stream uncontended: read 37 s, downgrade 81 s, FoF +
  lightcone 84 s, baryonify 137 s, kappa_CMB 485 s, lensing 62 s, 16 mocks 508 s = 23 min; 2 streams/node contend by
  ~1.5x): generation 0.25-0.35 CPU node-h/run -> 625-875 (central 775); CPU stats ~4.3 min per (run, rotation) unit
  on 16 workers -> ~0.03 node-h/run -> ~75; dST 64 s per (run, rotation) per A100 -> ~0.02 GPU node-h/run -> ~50;
  i3PCF ~270 s node per (run, rotation) -> ~0.30 GPU node-h/run (4 rot) -> ~750. Totals with 25% margin: CPU ~1,050
  node-h (generation ~970 + stats ~95), GPU ~1,000 node-h (i3PCF ~940 + dST ~60).
- Storage: per run delta_b 3.47 GB (2.31 GB if only the 46 baryonified shells are kept), kappa_CMB 0.40 GB, halo
  lightcone 0.21-0.24 GB, mocks 1.27 GB (transient), stats 4 MB. 2,500: permanent 10.3 TB (7.4 TB compact delta_b),
  mocks 3.2 TB transient, peak scratch ~13.6 TB if everything is generated before measuring. m5099 CFS has 2.2 TB free
  (97% of 102 TB): cannot host without a quota increase; des CFS has 45 TB free (91%): fits but needs the allocation
  owner's approval; pscratch only as staging (purge); HPSS backup advised.
- Layout: generation array 250 tasks x 10 runs (2 streams), -t 06:00 (expected ~3.3 h), throttle %20-25 (sample
  loading reads the 28 GB BFD catalogue from CFS: 6 min alone, 22 min with 3 concurrent readers); archive after each
  batch; CPU stats array 40 tasks x 64 runs (~70 min); GPU pass 157 jobs x 16 runs (~5.2 h, i3PCF dominated).
- Robustness note: during this pilot two driver streams hung (all pool workers idle in futex) after the node came
  within 14 GB of its 503 GB while an extra 64-process mass-cut job ran; restarted runs completed. Production nodes
  must not be co-scheduled with other memory-heavy work; a per-stream wall-clock watchdog would turn such a hang into
  a recorded failure (not implemented).

## 9. Overrun campaign machinery, audit fixes, i3PCF profiling (2026-12-20)

**Audit fixes (blocking CPU), all in the aux layer:**
- Atomic writes (tmp + os.replace) for delta_b, kappa_CMB dmo/b0 + meta, mocks, delta_dmo and mocks_done (cg_make_mocks.py `atomic_save`).
- Content verifier `production/cg_verify_gen.py` checks delta_b (69, 12582912) f32 finite; kappa (50331648,) f32 finite with nonzero variance and b0 != dmo; the halo parquet (rows, log_M >= 13000, z finite); sys_baryo within the prior; the 16 mocks (load, 4 bins, finite e1/e2, carry the draw).
  - Tested: the pilot run passes; a truncated kappa and a truncated mock are both caught.
- Restart re-verifies instead of testing existence: kappa skip, delta_b reuse, the mock to-do list and "done already". A reclaimed run's directory is wiped.
- `cg_campaign.sbatch` now refuses to run (exit 2). The cg_archive reference is removed: cg_aux_v1.json stages.archive = "pending user decision, not m5099 CFS".
- BFD readers: the production large inputs are staged read-only on pscratch (`v1_campaign/inputs`, 16-stripe, sha256 = large_inputs.json for all 8 files), used via DES_DECADE_INPUTS. There are no CFS reads of the 28 GB catalogue in the campaign.
- Watchdog (cg_generate.sbatch): if a stream's process tree gains no CPU time for 15 min, it is killed, its claim recorded as a failed attempt, and the stream restarted. Node MemAvailable is sampled every 30 s.

**Work queue** `production/cg_queue.py`:
- Claim by mkdir; DONE json written only after verification, carrying sizes, wall time and draw.
- Failed attempts are recorded; maximum 2.
- The reaper releases claims of jobs that are no longer RUNNING and of dead same-host pids.
- Unit-tested: double claim refused, stale release, exhaustion, done never reclaimed.

**Stages, all `-A m5099 -q overrun -t 2h --exclusive --no-requeue`:**
- Stage 1 `cg_generate.sbatch`: 2 streams, deadline-aware claiming.
- Stage 2a `cg_measure_cpu.sbatch` + `cg_stats_finish.py`.
- 2b (prepared, not launched) `cg_gpu_pass.sh` + `cg_gpu_finish.py`: claims; mocks are deleted only after CPU and GPU verification.

**Verifier (`cg_verify_stats.py`):** rejects NaN and compares config_hash to frozen reference copies (production/frozen_ref). delta_dmo is no longer deleted.

**Status:** `production/cg_status.py`.

**Small batch:** job 63556275 (array 0-2, 16-cosmology manifest `cg_aux_v1_smallbatch16.txt`) is still PENDING. CPU overrun starts dropped from thousands per day (12-15..12-17) to 10/0/1 on 12-18/19/20.

**Noise units v3** (each cosmology's own 4-rotation sigma, ddof=1): `reports/baryonification/baryon_response_noise_units_v3.json`.

DESY6 moments, median/p95 of |mean_r d|/sigma:

| Cosmology | v3 (own sigma) | v2 (cosmo_172798 sigma) |
|---|---|---|
| fiducial | 0.10/0.54 | |
| cosmo_172798 | 0.52/4.90 | |
| cosmo_188195 | 0.56/3.77 | |
| cosmo_204482 | 0.02/0.11 | |
| cosmo_002971 | 0.24/1.50 | 0.46/2.62 |

Caveat: a 3-dof sigma makes the p95 heavy-tailed.

**i3PCF profiling** (job 63556338, des_g hbm80g, 1.18 GPU node-h; 16 runs x 4 rotations x 4 samples):
- Production command: 2804 s.
- CosmoGrid wrapper `production/cg_i3pcf_fast.py` (all scales in one geometry group, a layout-only key that is not hashed; `--prefetch 6 --prep-threads 4`): 1453 s.
- Outputs bit-identical: 1024/1024 arrays, config_hash equal (`reports/i3pcf_profiling/i3pcf_bench_compare.json`).
- Where the time goes:
  - GPU kernels are only ~140 s in total per mode (0.2-0.4 s per unit).
  - Input prep (band limit) takes 21 s CPU per (task, group) and was repeated per scale group.
  - Geometry loads are 181-363 s each, serialised by the node lock (min MemAvailable 96 GB with one merged load in flight, so the lock stays).
- Cost: 0.049 (production) vs 0.025 (wrapper) GPU node-h/run, i.e. 122 vs 63 node-h for 2500 runs.
- Not yet measured: 64 runs per pass should amortise the fixed ~1050 s of loads, giving about 0.01 node-h/run.

## 10. Pilot validation (interactive) and launch of the overrun campaign (2026-12-21)

**Pilot setup:** allocation 63592967 (des interactive), 2 nodes, 1:52:49, 3.76 node-h. Manifest `cg_aux_v1_smallbatch16.txt`, campaign queue `/pscratch/sd/m/mgatti/cosmogrid_aux/v1_campaign`, scripts cg_generate.sbatch / cg_measure_cpu.sbatch run under srun (CG_TAG, WALL overrides).

**Generation:**
- 16/16 runs DONE and verified by cg_verify_gen.
- Wall per run 18.6-23.1 min (median 21.3), with 2 streams per node; start-up 4.5-5 min (input load from pscratch 271-290 s with 4 concurrent readers).
- Contention factor about 1.0: cosmo_152014 took 19.6 min with 2 streams vs about 23.6 min single-stream in the earlier pilot.
- Minimum MemAvailable 148 GiB and 166-207 GiB on the two nodes (of 503 GB), so 2 streams per node stays; 3 would risk OOM.
- CFS read per run: 3.0 GB compressed_shells + 1.24 GB pkd_halos, read in 28-64 s + 12-16 s.

**Kill-and-restart test:**
- Stream ia1_s1 was killed (SIGKILL to its process group) mid-baryonification of cosmo_172798.
- The stream wrapper's `cg_queue.py release-pid` released the claim as failed attempt 1 (the reaper was not involved), the stream restarted, reclaimed the run, wiped the directory and redid it: DONE 26 min later and verified.
- Its baryon draw is identical to the v0 pilot (deterministic seed).
- The cosmo_152014 kappa_CMB b0 and mocks are bit-identical to the earlier pilot, so the staged pscratch inputs reproduce the CFS inputs.

**CPU statistics:**
- 2 nodes concurrently, 8 runs per node in one 815-s round (16 workers).
- 16/16 COMPLETE under cg_verify_stats (finite values, frozen config_hash).
- cosmo_152014 statistics are bit-identical to the earlier pilot (24/24 groups).

**Campaign concurrency, from the pilot measurements:**
- **Memory:** 2 streams per node.
- **CFS:** campaign-wide semaphore of 24 concurrent CosmoGrid readers (cg_queue.Slots). About 95 MB/s per reader and about 34 GB per node per 2-h task, so 400 concurrent nodes use about 80% of the semaphore.
- **Input loads:** 48 concurrent loads from the pscratch staging.
- **Mock backlog cap:** 2 TB of generated-but-not-measured mocks.
- **Submission cap:** at most 400 generation and 40 CPU-statistics tasks submitted, against MaxSubmitPU 5000.

**Launch:**
- Generation array 63601053 (311 tasks, m5099 overrun), submitted by the first real cg_cron.py invocation.
- scrontab `production/cg_aux_v1.scrontab` runs `cg_cron.py` every 30 min (m5099 cron QOS); log `/pscratch/sd/m/mgatti/cosmogrid_aux/v1_campaign/cron.log`.
- To pause: `touch /pscratch/sd/m/mgatti/cosmogrid_aux/v1_campaign/STOP`. To remove the cron: `scrontab -r`.

**Purge:** pscratch purges files not accessed for about 8 weeks. The first products (2026-12-21) are at risk from about 2027-02-15 unless they are read or moved; the permanent location is still pending.

## 11. Live-risk fixes after the campaign audit (follow-up 5, 2026-12-21)

The campaign was paused (array 63601053 held, STOP) and the following was fixed. Tests: `pilot/test_queue_fu5.py` on a scratch root, 32/32 pass (`/pscratch/sd/m/mgatti/cosmogrid_aux/v0_pilot/fu5_test.log`).

- **Circuit breakers:**
  - A stream exits rc 0 after 2 consecutive failed runs and never retries a run it failed itself.
  - The cron creates STOP and logs ERROR on: > 20 exhausted runs; >= 10 failed attempts in the last hour; a DONE record whose package is not 40fb658; or a DONE record whose aux code hash differs from `v1_campaign/aux_code_sha.txt` (01345d3a2bf0ec3d).
  - The campaign runs the aux scripts from the home tree, which must stay frozen during the campaign.
- **Claims:**
  - Release, DONE and failed act only if owner.json (job, host, pid) is the caller's. A run whose claim was lost is neither marked DONE nor wiped, and the GPU stage keeps its mocks.
  - The reaper re-reads owner.json and removes a claim by an atomic rename to a tombstone. With 8 concurrent reapers on 40 stale claims, each claim is released exactly once.
  - The reaper uses one user-wide squeue; any squeue error releases nothing.
  - Non-numeric owner job ids count as live for 12 h. A claim without a numeric SLURM_JOB_ID is refused.
- **STOP:**
  - Honoured by every claim path and by the cron.
  - Streams check `has-work` before the 5-min input load, which also prevents late starts that find nothing to do.
  - STOP pauses at run boundaries; scancel kills immediately.
- **CPU statistics:** a failed worker is charged only to runs whose statistics fail verification. Retries are claimed after fresh runs, in shuffled batches.
- **Watchdog:** streams waiting for a CFS or input slot touch a heartbeat (`locks/waiting`) and are not killed. A stream is given up after 3 abnormal exits.
- **Relaunch:** the held array was cancelled and the 03:00 cron cycle resubmitted generation as array 63602363 (311 tasks, m5099 overrun) from the fixed sbatch. A second cron invocation submitted nothing.
