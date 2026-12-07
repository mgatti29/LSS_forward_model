# CESGA FinisTerrae III: site-specific notes

## Cluster

- Ice Lake (ilk) CPU nodes: 64 cores (2×32 Xeon Platinum 8352Y), 247 GB RAM.
- Cascade Lake (clk): 48 cores, 180 GB. EPYC: 60 cores, 225 GB.
- A100 GPU nodes (standard): 64 cores, 247 GB, 2× A100 GPUs. Features: `gpu,a100`.
- A100 GPU nodes (multi-GPU): a100-65 has 8× A100 / 495 GB (feature `a100_m8`); a100-66 has 5× A100 / 495 GB (feature `a100_m5`).
- GPU access: `--gres=gpu:a100:1` (or 2) on standard partitions (short/medium/long). No special QOS needed.
- Slurm account: `cscot` (subaccount of `csic`). Partitions: short (6 h), medium (3 d), long (7 d). QoS limit: 2048 CPUs/user.
- Parent CSIC allocation: 6144 CPUs + 32 GPUs shared across all CSIC groups (heavily contested).

## Filesystem

- HOME (`/home/csic/cot/mga`): 20 GB — repositories and miniforge only.
- STORE (`$STORE`): 500 GB persistent — conda environments, staged inputs.
- LUSTRE (`$LUSTRE`): 1 TB scratch — build outputs, conda package cache, intermediate data.

## Environment

- `build_env.sh`: creates `$STORE/conda_envs/lss_py`. Run on a compute node (`srun`), not the login node.
- `env.sh`: source to activate. Sets `PYTHONNOUSERSITE=1` and thread counts from `SLURM_CPUS_PER_TASK`.
- Conda package cache goes to `$LUSTRE/conda_pkgs` (HOME is too small).

## Modules

- No MPI module needed for mock production (the driver forks, never calls MPI).
- `module load cuda/12.2.0` for GPU jobs.
- System GCC is 10.1.0; `module load gcc/12.3.0` available. The conda compilers from conda-forge are preferred.

## Mock production

- `submit_mocks.sh`: one node, one simulation at a time (164-170 GB peak). Adapt `--ntasks` and `--cpus-per-task` for lighter workloads.
- `smoke_test.sh`: single-sim, single-draw test on the short partition.
- `submit_gpu.sh`: GPU job template (1× A100, 32 CPUs).
- Forked process pools: `maps.fork_pool` with single-threaded OpenMP workers (libgomp deadlock).

## Summary-statistics measurement

Uses the production pipeline from `Projects/des_decade_run/measure/` (commit 60f83ec); no CESGA-specific
scientific code. Only numpy, scipy and healpy are needed (CPU statistics only; no GPU, CCL or CAMB).

- `measure/env.sh`: CESGA site environment for `MEASURE_ENV` (modelled on `../hypatia/measure/env.sh`).
  Set `MEASURE_ENV=$LFM/Projects/des_decade_run/cesga/measure/env.sh` when calling the generic Slurm scripts.
- Production driver: `measure/measure_mocks.py` (moments, peaks, MFs, PDFs, cumulants; 10,395 per sample,
  41,580 for the four default sets DESY6/BFD/SGC/NGC).
- Generic Slurm scripts: `measure/slurm/submit_measure.sh`, `measure/slurm/bench.sh`, `measure/slurm/make_manifest.sh`.
- Frozen reference products (`config/reference/v1/`): extrema edges and PDF normalisations, identical to LADON.
  Must be transferred from LADON (ICE-CSIC Barcelona) once prepared.
- LCDM simulations in `runsW` and `runsX` on Hypatia. File list: `/share/lustre/mgatti/mocks/lcdm_WX_files.txt`
  (802 completed simulations).

## Data transfer

- `transfer_sim.sh`: rsync one simulation's mock products from Hypatia. Excludes density shells,
  CMB maps, halo catalogues. Never deletes source files.
- SSH route to Hypatia: `ssh -J mgatti@zuserver1.star.ucl.ac.uk mgatti@hypatia-login.hpc.phys.ucl.ac.uk`
  (ProxyJump through UCL). Configured in `~/.ssh/config` as host `hypatia`.
- Preferred transfer path: `dtn.srv.cesga.es` (data transfer node, same HOME). Needs SSH key for
  outbound connections: generate a key, add public key to `zuserver1` and `hypatia-login` authorized_keys.
