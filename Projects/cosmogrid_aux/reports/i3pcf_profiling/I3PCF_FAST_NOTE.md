# i3PCF on GPU: a faster execution layout with identical outputs (cg_i3pcf_fast.py)

2026-12-20. Status: validated on one benchmark (16 runs × 4 rotations × 4 samples, bit-identical). Not yet used in production.

The CosmoGrid GPU pass (`production/cg_gpu_pass.sh`) uses this layout by default. It has not been launched.

## What the wrapper changes

`production/cg_i3pcf_fast.py` imports the frozen `measure_gpu.py` from the production worktree (`/pscratch/sd/m/mgatti/lfm_sc_lpor_batched`, des_decade_v0.4) without modifying it. It changes only the execution layout:

1. **One geometry group per sample.** It replaces `measure_gpu.i3pcf_groups` so that all four aperture scales (30, 50, 70, 110 arcmin) are loaded and measured together.
   - Production splits them because the split was sized for A100-40GB: `statistics.i3pcf.gpu_scale_groups`, default [[50,110],[70,30]], NGC [[50],[70,110],[30]].
   - The control setting `CG_I3PCF_GROUPS=prod` restores the production layout.
2. **More input-preparation parallelism.** It uses `--prefetch 6 --prep-threads 4`, which are existing measure_gpu.py options, instead of the defaults 2 × 8. On a 4-GPU Perlmutter node that is 24 threads of the 32 cores available per GPU process.

**Why outputs and config_hash are unchanged:**
- `gpu_scale_groups` is excluded from the hashed configuration: `measure_mocks.stat_config` skips it, and `i3pcf_groups` is documented as "execution layout only, not hashed".
- The prefetch settings are not part of any hash.
- The estimator measures each scale independently on the same pair geometry, with the same band-limited inputs.
- config_hash is equal **by construction**: the wrapper never modifies cfg. The equal hashes in the benchmark are therefore not independent evidence.
- **The evidence for equivalence is value bit-identity:** 1024/1024 `/values` arrays are identical (max |diff| = 0). Only `/values` were compared, not labels or meta.

## Benchmark

Job 63556338: des_g, one `gpu&hbm80g` node (4 × A100-80GB, 256 GB host), 1.18 GPU node-h in total. Input: 16 CosmoGrid pilot **runs** × 4 rotations × 4 samples (DESY6, BFD, NGC, SGC), with one sample per GPU as in production.
- The 16 runs are not 16 cosmologies. They include gravity-only twins and repeat N-body realisations of one cosmology. All costs below are per run. In the campaign one run is one cosmology.
- **Design caveat:** the two changes (merged group, and prefetch 6 × 4) were tested together, not separately, in one job with the wrapper first and the production command second. Their individual shares of the gain are not measured, and the order could bias I/O caching (the wrapper ran cold). Outputs and logs are in `/pscratch/sd/m/mgatti/cosmogrid_aux/v0_pilot/i3pcf_bench/`. The comparison is in `reports/i3pcf_profiling/i3pcf_bench_compare.json`, produced by `pilot/cg_i3pcf_compare.py`.

| | Production command | Wrapper |
|---|---|---|
| Node wall time | 2804 s | 1453 s |
| Geometry loads | 9: 78–189 s each, sum 1228 s, waits 893 s | 4: 181–363 s each, sum 1050 s, waits 1415 s |
| (task, group) units | 576 | 256 |
| GPU kernel time per unit (median) | 0.21 s | 0.43 s |
| GPU kernel time, total | 142 s | 140 s |
| CPU input preparation per unit (median) | 21.1 s | 21.3 s |
| GPU node-h per run (4 rotations) | 0.049 | 0.025 |
| Projected for 2500 runs | 122 node-h | 63 node-h |

**Where the time goes.** The GPU kernels take only about 5% of the wall time. The rest is:
- **Input preparation (CPU):** the spin-2 band limit 50 ≤ ℓ ≤ 2000 on the NSIDE-1024 maps, about 21 s per (task, sample). The production layout repeats it for every scale group: 2×, or 3× for NGC.
- **Pair-geometry loads:** 181–363 s each. They are serialised across the 4 GPUs of a node by the node file lock (`_NodeLock`) because of host memory.
  - With the production layout this is 9 loads per pass.
  - With the merged layout it is 4 loads, but each is larger.
  - GPUs whose load is queued wait.

**What the wrapper saves:** the repeated preparation (one pass instead of 2–3), and the faster preparation throughput from 6 instead of 2 prefetch workers.

**What it does not save:** the serialised loads, about 1050 s per pass whatever the number of runs. They should be amortised over more runs per pass: 32–64 instead of 16 (`N_SIMS` in cg_gpu_pass.sh). This is an estimate, not measured: with 64 runs per pass, about 0.01 GPU node-h per run.

## Memory limits

- **GPU memory with the merged group:**
  - Post-load readings (measure_gpu log): DESY6 51.5 GB, BFD 58.5 GB, SGC 39.0 GB, NGC 69.4 GB.
  - These are not peaks. The 10-s nvidia-smi monitor peaked at **77129 MiB (≈75 GiB) for NGC**, leaving only ~5 GiB of the 80 GB.
  - This needs the 80 GB A100s (`-C "gpu&hbm80g"`), and NGC is marginal even there. `cg_gpu_pass.sh` has a guard (see below). On A100-40GB nodes use `CG_I3PCF_GROUPS=prod`. The prefetch change alone still removes part of the preparation cost there, but not the repeated preparation.
- **Host memory:** the minimum node MemAvailable was 96 GiB of 256 GB.
  - It occurred while the NGC merged load was in flight and only **two** other samples held their geometries.
  - With all three others resident, expect about 75 GiB free.
  - A single merged load therefore peaks at roughly 100 GB of host memory, against 50–91 GB per production group.
  - The node lock must stay; two concurrent merged loads would risk an OOM.
  - Prefetch workers add host memory: 6 workers × a few GB each.

## Applying it to the Gower Street / Hypatia GPU campaign

The production GPU jobs run `measure_gpu.py --stats dst i3pcf` (`measure/slurm/submit_measure_gpu.sh`). The dST runs first and then re-executes the same script for the i3PCF phase. Without touching the frozen pipeline:

1. Run the dST phase unchanged (`--stats dst`).
2. Run the i3PCF phase separately through the wrapper:
   `CG_I3PCF_GROUPS=all python cg_i3pcf_fast.py <sims> --stats i3pcf --prefetch P --prep-threads T ...`
   - Use the same arguments as production.
   - The wrapper refuses `--stats dst`.
   - Its only dependency is the location of the measure directory (`MEASURE` env).
3. Choose P × T to fill the CPU cores per GPU. On CESGA FT3 (2 × A100, 32 cores per GPU) the documented production setting is P=3, T=10; for example P=4, T=8 would fit.
4. The merged group needs 80 GB GPUs. On A100-40GB keep `CG_I3PCF_GROUPS=prod` and change only P × T.
5. Because only the layout changes, existing partial outputs remain valid and restartable: the per-scale config_hash is identical, so measure_gpu.py's skip-if-measured logic still applies.

**What must be re-validated there (do not assume from this benchmark):**
- **Bit identity on that hardware and software stack**, on a few (run, rotation, sample) units against existing production outputs. Compare values and config_hash, for example with `pilot/cg_i3pcf_compare.py` adapted to the paths.
- **Peak GPU memory of the merged group on the target GPUs**, especially NGC at 69 GB.
- **Host-memory headroom per node with the lock.** This matters most on nodes with less RAM per GPU (CESGA `--mem=240G` for 2 GPUs).
- **Wall-time gain** at the campaign's runs per job. Production chunks of ~80 simulations already amortise the loads far better than 16 runs do. The remaining gain is mainly from the single preparation pass and the prefetch, so at ~80 simulations per job it **may be well below 2×**. Measure it, and measure the two changes separately.
- **The wrapper itself:** it binds to the frozen version of `measure_gpu.i3pcf_groups`. If measure_gpu.py changes (new tag), re-check that the function and its call site are unchanged before reusing it.

## GPU-memory guard in cg_gpu_pass.sh

Before the i3PCF phase, each GPU's free memory is read with nvidia-smi.
- If any GPU has less than `I3PCF_MERGED_NEED_MIB` free (default 79000 = the 77129 MiB NGC peak plus a margin), the pass falls back to the production grouping (`I3PCF_GROUPS=prod`) and logs why.
- During the phase, a 10-s nvidia-smi monitor writes per-GPU memory to `logs/gpu_mem_<tag>.txt`. The pass logs the per-GPU peak afterwards.
