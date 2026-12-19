# GPU environment of measure_gpu.py (directional spherical ST, i3PCF)

Tested stack (NERSC Perlmutter A100-SXM4-40GB and 80GB, CUDA 12.9, 2026-12-07):

| package | version / source | why |
|---|---|---|
| python | 3.11 | |
| numpy, scipy, healpy | 2.3.5, 1.17.1, 1.20.1 | CPU mass maps (production functions), healpy >= 1.16; numpy < 2.4 (somapy calls `np.in1d`) |
| jax | 0.10.2, `jax[cuda12]`, x64 enabled by the code | GPU arrays, jit |
| ducc0 | `cuda-sht` branch of github.com/msyriac/ducc (1e2e41e9), built with `DUCC0_USE_CUDA=1 DUCC0_CUDA_ARCH=80 DUCC0_USE_NANOBIND=1 DUCC0_XLA_INCLUDE=$(python -c "import jax.ffi; print(jax.ffi.include_dir())")` | CUDA SHTs as XLA FFI handlers (`ducc0.sht.sht_ffi_targets`) |
| pixell | `jax` branch of github.com/msyriac/pixell (08d4a4d) | JAX front end of the ducc SHTs (`curvedsky._jax_sht`) |
| somapy | github.com/meganzyf/spherical_st_des (4774821), path in `SPHERICAL_ST_REPO` | s2wav filters, per-scale geometries, quadrature weights |
| h5py | any | historical `.h5` mocks (validation only) |
| cupy-cuda12x, PixPoint 8.1.0 (+ tqdm) | tag v8.1.0 of github.com/D-Gebauer/PixPoint, installed with `--ignore-requires-python` (declares >= 3.12; compiles and runs on 3.11, its test suite: see below) | `--stats i3pcf` only (pair files of PixPoint 8.1.0 format, copied to `$I3PCF_PAIRS_DIR`, not rebuilt) |

`DUCC0_CUDA_ARCH` is the GPU compute capability without the dot (80 = A100, 90 = H100). Build recipe (pinned sources,
any cluster): `build_gpu_env.sh` in this directory (`ENV=... SRC=... CUDA_ARCH=80 bash build_gpu_env.sh`).  NERSC: the
env is `/global/cfs/cdirs/m5099/gpu_envs/st_gpu`, somapy `/global/cfs/cdirs/m5099/gpu_envs/spherical_st_des`
(4774821), site file `env_gpu_nersc.sh`. Check: `python -c "import ducc0; print(hasattr(ducc0.sht,'sht_ffi_targets'))"`
must print True, and `tests/test_measure_gpu.py` / `../scattering`-style checks (`tests/dst/validate_dst.py small
--backend jax`) must PASS on the new machine before production.

Run-time settings (`env_gpu_template.sh`):
* one persistent process per GPU (start-up and the first, compiling call cost 30-60 s; steady calls 0.8-3 s);
* `XLA_PYTHON_CLIENT_PREALLOCATE=false` and `XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async` (required). ducc's CUDA SHTs
  allocate their scratch with `cudaMallocAsync` from CUDA's default stream-ordered pool, outside XLA's allocator.
  With XLA's default BFC allocator the two pools each keep what they freed: over the four sets of a task (different
  mask geometries) the BFC pool grew to 30 GiB for 16 GiB in use and complex refine 4 ran out of memory on a 40 GB
  A100 (nvidia-smi 40.4 GB; complex refine 1 reached 37.9 GB). `platform` and `XLA_PYTHON_CLIENT_MEM_FRACTION=0.5`
  also failed. With `cuda_async` both allocate from the same pool: complex refine 4 peaks at 31.2 GB (nvidia-smi),
  same speed (test of 2026-12-07, `/pscratch/sd/m/mgatti/st_bench/alloc/`);
* `CUDA_CACHE_PATH` and `JAX_COMPILATION_CACHE_DIR` on a fast file system, not an NFS home;
* CPU: per GPU `PREFETCH` (2) worker processes x `PREP_THREADS` (8) OpenMP threads compute the mass maps of the next
  tasks with healpy while the GPU works.

Memory (A100-40GB, row-cut geometries, 4 bins, lmax 2047, six scales, five directions): production configuration
(complex, refine 4, rows + 8 deg, the four samples per task) 33.1 GB nvidia-smi peak, JAX 17.2 GiB (2026-12-08,
`/pscratch/sd/m/mgatti/st_bench/driver_pad8/`); without padding 31.3 GB. Full-sphere geometries (`cut: false`) and
refine 8 need an 80 GB GPU (JAX 22.6 / 23.6 GiB for one set).

i3PCF (A100-40GB): runs after the dST in a fresh subprocess (JAX holds its device memory until the process ends);
aperture scales in groups (`statistics.i3pcf.gpu_scale_groups`), peak 32.5 GB (NGC 50' alone), 35.2 GB for the
whole `--stats dst i3pcf` job (2026-12-08, `/pscratch/sd/m/mgatti/i3pcf_gpu/node40/`). Host memory: loading one pair
geometry needs 50-91 GB of RAM, loads on a node are serialised by a file lock and the CuPy pinned pool is freed
afterwards; peak 176 GB on a 4-GPU Perlmutter node (256 GB). Use whole nodes; with fewer GPUs per node (CESGA, 2 x
A100, `--mem=240G`) the same lock applies. PixPoint 8.1.0 test-suite collection on Python 3.11 has import errors
(not investigated); the estimator itself is validated end to end (`tests/validate_i3pcf_*.py`, CPU reference).
