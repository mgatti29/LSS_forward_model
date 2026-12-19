# LCDM CPU archive validation (2026-12-12)

Archive: the CESGA LCDM CPU production, `/global/cfs/cdirs/m5099/des_decade_run_outputs/measurements/lcdm/cpu/`. It holds
801 simulations (runsW 600 + runsX 201) in 12,816 files. runsW/run055 is excluded pending re-transfer.

* `report.json`: output of `validate_archive.py`, verdict PASS.
  * SHA-256 checksums 12,816/12,816 OK.
  * Production hashes, labels, metadata and parameters all checked; no duplicate vectors.
* `spikes.json`: **the affected list**.
  * A flag means the 3' fourth cumulant k4 of one tomographic bin exceeds 10x the median of the same simulation's 16 tasks.
  * 141 (file, field) flags in 127 files from 47 simulations; ratios up to 1e9.
  * Mostly bin 0 and DECADE NGC/SGC; each flag appears in both IA models.
* `spike_impact.json` (from `spike_impact.py`) compares every statistic family and scale of the flagged files with the
  unflagged siblings of the same simulation, using z = deviation / pooled within-simulation scatter. It also gives:
  * per-case k2/k3/k4 ratios at all scales, with compactness N_eff and scale slopes;
  * the max k4 ratio of the 16 reference (near-fiducial) simulations: none of them is flagged, and the max is 1.77.
* `spike_cosmo.txt`: flagged fraction by Omega_m and sigma_8 quartile.
* `data_vector_validation.json` (from `check_data.py`): the observed data vector (`measure_data.py`, all 20 entries)
  checked against the mock hashes and labels.
* `../../diagnose_spike_maps.py`: the pixel-level follow-up, to run where the mocks are.
  * It reproduces the production kappa maps of chosen tasks and fields.
  * It reports max |e|, the top pixels, recomputed k2-k4, and the share of the fourth moment carried by the top pixels.
  * On runsW/run050 halo_b0_r0 SGC:0 it gives k4 = 9.09e-7, the archive value, and max |e| = 1.36.

Open issue: KB `weak-lensing/open-questions/lcdm-bin0-kurtosis-spikes`.

* **Leading code-level hypothesis (not yet confirmed on the maps):**
  * The SC v2 pixel denominator D = sum_i n_i (1 + b_i delta_i) has no floor (`LSS_forward_model/lensing.py:294-297, 363-381`).
  * In empty low-z pixels, b_i delta_i < -1 gives negative shell weights, which can drive D through zero.
  * g = g_tot / D then diverges in a few pixels.
* **Supporting evidence:**
  * the k2 excess is flat with scale (white, like the shape-noise-dominated bin-0 baseline);
  * the k4 excess falls steeply with scale (slope about -4.4 between 3' and 12');
  * N_eff is about 10 in the strongest cases.
* **Discriminating check on Hypatia:**
  * In a spiked task, max |e| should be >> 1, carried by a few pixels; the unaffected siblings should stay near 1.
  * At those pixels, recompute D from the baryonified shells (`delta_b_1024_{b}.npy`) and `nuisance_b{b}_r{r}.npy`
    (bias_sc, bias_sc_slope); expect some 1 + b_i delta_i < 0.
  * Also check min(delta_b) per shell, which should be >= -1.

Nothing has been clipped or removed, and the measurement definitions and data vectors are unchanged.

Representative cases (the halo and nla files are the same draws):

| case | k4(3') ratio | k2 ratio at 3'-192' |
| --- | --- | --- |
| runsX/run575 b1_r3 SGC:0 (extreme) | 1.2e9 | about 95 |
| runsX/run407 b0_r2 SGC:0 (also DESY6:0, BFD:0 in b0_r0) | 2.3e7 | about 18 |
| runsW/run002 b0_r0 NGC:0 | 7.4e5 | 2.9 |
| runsW/run844 b0_r0 NGC:0 (moderate) | 5.1e4 | 1.55 |
| runsX/run420 b1_r3 NGC:0 (moderate) | 4.9e3 | 1.18 |
| runsW/run772 b1_r0 NGC:0 (mild) | 7.1e2 | 1.13 |
| runsW/run480 b0_r3 SGC:0 (mild) | 57 | 1.03 |

Suggested Hypatia run (spiked task, then its unaffected siblings):

```
python diagnose_spike_maps.py $MOCKS/runsX/run575 --tasks halo_b1_r3 halo_b1_r2 halo_b0_r3 halo_b1_r0 --fields SGC:0 NGC:0 --scales 3 12 48 --out run575.json
python diagnose_spike_maps.py $MOCKS/runsW/run844 --tasks halo_b0_r0 halo_b0_r1 halo_b1_r0 --fields NGC:0 --out run844.json
```
