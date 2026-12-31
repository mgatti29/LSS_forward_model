# N-body accuracy appendix: validation scripts (DES Y6 + DECADE SBI paper)

Full-sky, noiseless tomographic convergence spectra of large N-body boxes, measured with the **production** lensing
chain of `LSS_forward_model`, compared with an independent Limber theory. The theory uses
the run's own shell layout and an explicit emulator domain. There is no silent fallback.
Design notes and results live in the group knowledge store (fiber `simulations/resolution/nbody-accuracy-appendix`).

The scripts are portable: every location comes from a site configuration (`config/<site>.json`), and every numerical
setting comes from `nbval_conventions.py`. Each output records the conventions it was made with and their sha256, plus
the LSS_forward_model commit and package tree. `nbval_compare.py` refuses to combine outputs whose measurement
conventions differ.

## Files

| file | role |
|---|---|
| `nbval_conventions.py` | **all numerical settings**: NSIDE 1024, l_max 2048, z cut 3.05, `restrict` partition, nu lensing `auto` (TF → total matter, CLASS → `cb_recnu`, grid 256/256/4.0), bandpowers, theory backends, emulator boxes, P(k) grid, particle densities |
| `nbval_config.py` | site configuration loader (paths only); `$NBVAL_CONFIG`, `$NBVAL_SITE`, `NBVAL_<KEY>` overrides |
| `config/nersc.json`, `config/hypatia.example.json` | site configurations |
| `nbval_nz.py` | frozen fiducial n(z) file (export once at NERSC, checksum-checked everywhere; the n(z) are not in the repository) |
| `nbval_measure.py` | stage 1: spectra of one simulation (`gower`, `flagship`, `flamingo`) with the production chain |
| `nbval_theory.py` | independent theory: CAMB linear / HMcode-2020, EuclidEmulator2 (cold-matter boost → total matter), GokuNEmu-W (total matter); explicit k > k_max extrapolations (`const`, `hm`, `zero`); own-layout and continuous Limber; shot noise |
| `goku_worker.py` | GokuNEmu in an isolated interpreter (`goku_python`); also prints the package's parameter box |
| `nbval_compare.py` | stage 2: theory for every measurement, bandpowers, extrapolation fractions → `results<tag>/` |
| `nbval_figures.py` | stage 3: Fig. A1 (numerical accuracy) and Fig. A2 (emulator accuracy); `--provisional` watermarks partial results |
| `nbval_select.py` | emulator-domain selection of Gower Street runs (EE2 box, GokuNEmu-W box, data region) |
| `make_tasks.py`, `run_tasks.sh` | task lists and a bounded-concurrency runner (any Slurm node) |
| `goku_convention_test.py` | check that GokuNEmu emulates total matter (not cb) |

## Conventions (identical at every site)

* **Code:** the `LSS_forward_model` package of the production release eb03190. `hypatia-nu-production` adds only
  the C99 build fix, and this branch starts from it. `lfm_path` selects the checkout. Its commit, its package tree hash
  and a dirty flag (`.pyc` excluded) are written into every output.
* **Density:**
  * If `delta_1024.npy` exists, it is used as the production stored it.
  * Otherwise the density is built from `particles_<step>_4096.parquet`, or from `run.<step>.lightcone.npy` when no
    parquet exists, which is the production order. The build is the production harmonic downgrade:
    `map2alm` at l_max 2048, divided by the NSIDE-4096 pixel window, then `alm2map(1024, pixwin=True)`.
  * A missing shell below z = 3.05 is an **error**. Production would insert synthetic shells; this code never does.
* **Lensing:**
  * Shells come from `maps.build_shell_windows_and_partitions(partition_method='restrict')`.
  * The neutrino source comes from `resolve_nu_lensing(sim, 'auto')` and `maps.NeutrinoLensingSource`.
  * Convergence comes from GLASS Born `compute_lensing_fields`, then `integrate_field`.
  * The output stores C(kappa_cb), C(kappa_nu) and their cross separately, plus the Born coefficient matrix A.
* **n(z):** the frozen file `nz_nbval_v1.npz` (sha256 `5c9b3e31…d176`): the DES Y6 mean of the 20k realisations, and
  the DECADE NGC `nz_mean` of `config/samples.json`. There are no shifts.
* **Bandpowers:** 21 logarithmic bands in 30 ≤ l < 2048. l = 2048 is excluded: the production downgrade zeroes it,
  while the parquet, Flagship and FLAMINGO chains keep it.
* **Theory:**
  * C_ab = Σ_j A_aj A_bj ∫_shell χ²P dχ / (∫χ² dχ)², multiplied by pixwin(1024)² and band-limited at 2048.
  * Shot noise is Σ_j A_aj A_bj 4π/N_j, with N_j from the run's nGrid and box size (read from `control.par`).
  * The emulators are evaluated only inside their parameter boxes; outside, `DomainError` is raised.
  * The fraction of C_l coming from k > k_max and from z > 3 is reported for each run.

## Hypatia: measuring the wCDM / w0waCDM large boxes

1. **Code**
   ```
   git fetch origin && git checkout des-decade-paper
   ```
   The branch contains the full production package. Either point `lfm_path` at the existing Hypatia production
   checkout (`hypatia-nu-production`, where the nu_reconstruction extension is already built), or build it in
   this checkout.
2. **Environments**
   * `python`: the production environment (healpy, camb, glass, euclidemu2 ≥ 1.4, pandas, h5py).
   * `goku_python`: a separate venv with `pip install gokunemu==0.3.0`. Its numpy may differ from the production one,
     because it is only called as a subprocess.
3. **Config**
   ```
   cp config/hypatia.example.json config/hypatia.json
   export NBVAL_SITE=hypatia
   ```
   Fill in the paths. Copy `nz_nbval_v1.npz` and `gowerstreet_params.csv` from NERSC
   (`/global/cfs/cdirs/m5099/des_decade_run_outputs/nbody_appendix/inputs/`, labels v1 46389e9 or later) and keep
   `nz_sha256` as given.
4. **Check the installation on one run**
   ```
   python nbval_measure.py gower --sim <run> --out out/hypatia_check.npz --nproc 16
   ```
   It should take a few minutes and write the meta block shown under "Outputs" below. As a **cross-site check**,
   measure one of the wCDM CLASS runs whose particle shells exist at both sites (runsU and runsV:
   632 runs at NERSC). The two npz must agree to floating-point precision; send the file back.
5. **Select the runs** (inside the GokuNEmu-W box, stratified, deterministic)
   ```
   python nbval_select.py summary
   python nbval_select.py select --models wCDM w0waCDM --backend goku-W --region data --n 40 --out sel.json
   python make_tasks.py sel.json --nproc 16 > tasks.txt        # skips runs without density products
   ```
   Use the same arguments at both sites. `--backend ee2` gives the (few) runs also inside the EE2 box.
6. **Measure**
   ```
   sbatch --wrap "NBVAL_SITE=hypatia ./run_tasks.sh tasks.txt 8"
   ```
   Size concurrency × `--nproc` to the node. Outputs go to `<workdir>/out/hypatia_<suite>_<run>.npz`.
7. **Return**
   * The `out/*.npz` files are 2–6 MB each: spectra, A and meta, but no maps.
   * Comparison and figures (`nbval_compare.py`, `nbval_figures.py`) can run at either site. The NERSC results combine
     both sites' `out/` directories.

## Outputs

`out/<name>.npz` contains:
* `meta` (JSON): kind, sim, nu mode and resolution, density source, provenance, n(z) checksum, conventions and their
  sha, z_near/z_far/zeff of the shells;
* for each sample, `<sample>__cl_cb`, `__cl_nu`, `__cl_cbnu` (4×4×2049), `__A` (4 × shells), `__ngal`,
  `__kappa_mean`.

`results<tag>/bandpowers.npz` holds keys `<name>|<sample>|meas`, `|noise`, `|th|<backend>:<kext>` and
`|cont|<backend>:const`. `results<tag>/index.json` holds one row per run and sample, with the extrapolation fractions,
domain errors, conventions and provenance.

## TF vs CLASS neutrino treatment (`nbval_tf_growth.py`)

TF runs (transfer-function mode: z = 0 total-matter spectrum back-scaled with an all-cold growth, every particle cold)
and CLASS runs (cdm+b particles + linear neutrinos) are both compared with massive-neutrino theory normalised to the
same total-matter sigma_8(z = 0). `nbval_tf_growth.py` predicts, per run and tomographic pair, the expected TF/CLASS
C_l ratio from (i) the all-cold growth history and (ii) nonlinear clustering of neutrinos treated as cold particles
(halofit on the total vs cb linear amplitude), and writes `tf_growth/` and `results_hypgr/` (TF theory x ratio).
`nbval_cosmo_figures.py --growth` compares measured and expected TF/CLASS offsets (`nbody_cosmo_tfgrowth_<sample>`,
`cosmo_tfgrowth_<sample>_<band>.json`). The cosmological labels are never modified. The earlier sigma8_cb relabelling
test (`--relabel`) is kept only to measure the per-run response d ln C / d ln A_s.

## NERSC

```
export NBVAL_SITE=nersc            # default
./run_tasks.sh tasks.txt 8         # on an allocated node (srun --overlap ... inside an salloc)
python nbval_compare.py --tag _prov
python nbval_figures.py DESY6 --tag _prov --provisional
```
