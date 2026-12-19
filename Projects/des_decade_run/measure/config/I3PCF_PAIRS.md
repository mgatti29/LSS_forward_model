# i3PCF pair files (production geometry; frozen 2026-12-08)

The i3PCF estimator (`LSS_forward_model/i3pcf.py`, GPU engine in `summary_statistics_gpu.py`) is defined by its
pair files: they fix the patch centres, the pixel pairs and the separation binning of each sample and aperture
scale. They are part of the estimator. **Copy them; never regenerate them on another cluster.** A PixPoint 8.1.0
rebuild with the documented settings selects different patch centres than the historical DESY6/SGC/NGC files
(SGC 110': 4723 vs 3940 patches; 70': 4714 vs 4384), and no `f_mask` value reproduces them, so a rebuilt file
gives a different statistic. The settings that produced the historical files are not known.

| sample | files | origin | patches 30'/50'/70'/110' |
|---|---|---|---|
| DESY6, SGC, NGC | `<S>_r{30,50,70,110}.h5` | dgebauer's 2026-11 production run (PixPoint 8.1.0, "plan B", k = 4), `/pscratch/sd/d/dgebauer/DESY6/i3pcf/pairs/B`, copied 2026-12-08 with SHA-256 checks against the source (`i3pcf_pairs_provenance/`) | DESY6 69091/22716/5538/5457; SGC 56448/18410/4384/3940; NGC 91339/30590/7682/7693 |
| BFD | `BFD_r{30,50,70,110}.h5` | built 2026-12-08 with `make_i3pcf_pairs.py --bfd-mask` (PixPoint 8.1.0) from `BFD_light_N3_mask.npz` (union of the N >= 3 pixels, 1,511,282 pixels, sha256 6c41303395c3...; `i3pcf_pairs_provenance/BFD_pairs_meta.json`) | see meta file |

* Master copy (NERSC): `/global/cfs/cdirs/des/mgatti/i3pcf_pairs/pixpoint_8.1.0_planB/` (~254 GB).
* Checksums: `i3pcf_pairs.sha256` (`sha256sum -c` format), sizes `i3pcf_pairs.size`.
* Production since 2026-12-19 reads NGC and SGC from the C0.3 versions below (`statistics.i3pcf.pairs_cut`); DESY6
  and BFD still read these files. The historical NGC/SGC files stay unchanged here (regression, uncut footprint).
* Other clusters: transfer the 16 `.h5` files, e.g.
  `rsync -av --progress <nersc>:/global/cfs/cdirs/des/mgatti/i3pcf_pairs/pixpoint_8.1.0_planB/ <site>/i3pcf_pairs/pixpoint_8.1.0_planB/`,
  then run `slurm/verify_i3pcf_pairs.sh --full <site>/i3pcf_pairs/pixpoint_8.1.0_planB` once and set
  `I3PCF_PAIRS_DIR` in the site's env file (production needs only the 8 DESY6/BFD files of this directory, plus the
  8 fd03_v1 files below in `I3PCF_PAIRS_FD03_DIR`; `slurm/verify_i3pcf_pairs.sh` without a directory checks exactly
  the files `measure.json` opens). `submit_measure_gpu.sh` checks existence and sizes before every job that
  measures the i3PCF; a missing or unreadable file is an error, never a silent rebuild (`i3pcf.py`).
* `make_i3pcf_pairs.py` stays for new footprints only (it reproduces the BFD files; `--compare` checks against
  existing files); changing a pair file requires a new configuration and a remeasurement of every mock and the data.

## DECADE NGC/SGC on the C0.3 footprint: `fd03_v1` (2026-12-19)

The permanent DECADE footprint cut C0.3 (`../../config/decade_fd_mask.json`, `footprint_cut.py`) removes 33,289 NGC
and 43,896 SGC NSIDE-1024 pixels, all inside the pair files' footprint. The historical pair geometry stays valid on the
cut maps (removed pixels are not stored, so `i3pcf.footprint_shear` gives them weight 0 and they drop out of every
run-time sum), except for ONE build-time normalisation:

| quantity in the pair file (PixPoint 8.1.0, format 5) | mask dependence | C0.3 |
|---|---|---|
| `Q_patch_area` (per patch, float32) | = (footprint pixels in the aperture disc of radius 5 theta_Q, centre pixel excluded) x pixel area, at build time; M_a = Q_patch_area * sum(w Q g_t)/sum(w) | **replaced**: kept aperture pixels x pixel area (110': NSIDE-512 parents with at least one kept child, the w5 > 0 rule of the merged map) |
| `map_inds` (row space) | build-time footprint | unchanged: must equal the catalogue footprint (`I3PCFGPU` check); removed rows have w = 0 |
| `theta_center`, `phi_center` (patch selection, f_mask = 0.5) | build-time footprint | unchanged (fixed estimator); see the f_mask audit below |
| `tc_Q_inds`, `Q_cos`, `Q_sin`, `Q_val`, `q_offsets` | per-pixel geometry of the footprint pixels | unchanged (removed pixels: w = 0, exactly zero contribution) |
| `packed_pairs`, `packed_block_*`, `pair_offsets`, `bins`, `packed_inv_d`, `coarse_pair_offsets` | pairs between footprint pixels / cells | unchanged (w = 0) |
| `treecode/*` (cells, children, cell_ra/dec) | cells of footprint pixels; positions = binary-mask centroids of the uncut members | unchanged: the cell moments M, D, Q are weighted sums at run time (removed children w = 0, offsets measured from the fixed centroids, same second-order expansion) |
| xi_+/- normalisation, cell weights | run time (sum w w, sum w) | nothing stored |

Products (`make_i3pcf_pairs_fd03.py build`): `/global/cfs/cdirs/des/mgatti/i3pcf_pairs/pixpoint_8.1.0_planB_fd03_v1/`
`{NGC,SGC}_fd03_v1_r{30,50,70,110}.h5` (116 GB; byte copies of the historical files, source sha256 checked while
copying, with `Q_patch_area` replaced and root attributes `lfm_*` added; every other dataset and attribute identical,
checked), `SHA256SUMS`, `SIZES`, `PROVENANCE.json`, `AUDIT.json`; in git: `i3pcf_pairs_fd03_v1.sha256|size`,
`i3pcf_pairs_provenance/fd03_v1/`. Aperture area lost (mean / max over patches): NGC 1.6% / 9.6% (30'), 1.6% / 6.3%
(50'), 1.6% / 4.8% (70'), 0.57% / 2.3% (110'); SGC 2.7% / 30.7% (30'), 2.7% / 15.1% (50'), 2.7% / 12.9% (70'),
1.7% / 5.6% (110'). (`Projects/sc_noise_unified/production/i3pcf_area_c03.json` in the home clone underestimates
the 110' loss, 0.01% / 0.09%: it did not restrict the NSIDE-512 parents to footprint children.) No patch loses more
than 50% of its aperture area; all patches are kept. f_mask audit at the fixed centres (`AUDIT.json`;
`pixpoint.utils.select_patch_centers` criteria at 0.5): the historical centres all satisfy the patch-disc criterion on
the uncut footprint (masked fraction <= 0.5, max exactly 0.5) but not the filter-disc one (137/79/29/16 NGC,
172/106/18/22 SGC patches at 30/50/70/110' exceed it: the historical files predate that criterion); on the C0.3
footprint the patch-disc fraction exceeds 0.5 for NGC 383/129/26/13 and SGC 754/242/58/48 patches (30/50/70/110',
max 0.64), i.e. a rebuild on the cut footprint would drop them.

Validation (GPU job 63476402, `/pscratch/sd/m/mgatti/i3pcf_fd03_v1/`, copied to `i3pcf_pairs_provenance/fd03_v1/`):
on the C0.3 pilot data maps and the pilot mock halo b0 r0, per patch M_a(new)/M_a(old) = A_new/A_old to <= 2.2e-7
(float32 rounding; merged and tomographic M_a), xi_+/- identical; the 218-feature vector changes by |dv|/|v| = 1.8%
(NGC data), 3.4% (SGC data), 2.1% / 3.0% (mock NGC / SGC), mostly downward (mean signed -1.4% to -2.9%); the old files
reproduce the pilot outputs bit for bit, and DESY6/BFD outputs and hashes are identical under the new configuration.

Selection: `measure.json` `statistics.i3pcf.pairs_cut` = `$I3PCF_PAIRS_FD03_DIR/<S>_fd03_v1_r{theta_Q}.h5` for NGC and
SGC; it replaces `pairs` for these observables and enters only their configuration hashes (DESY6/BFD hashes are
unchanged; NGC/SGC hashes change because the file names do). Removing `pairs_cut` restores the historical
configuration and hashes exactly. Transfer: `rsync` the directory, `slurm/verify_i3pcf_pairs.sh --full --list
i3pcf_pairs_fd03_v1 <dir>`, set `I3PCF_PAIRS_FD03_DIR` in the site's GPU env file.
