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
* Other clusters: transfer the 16 `.h5` files, e.g.
  `rsync -av --progress <nersc>:/global/cfs/cdirs/des/mgatti/i3pcf_pairs/pixpoint_8.1.0_planB/ <site>/i3pcf_pairs/pixpoint_8.1.0_planB/`,
  then run `slurm/verify_i3pcf_pairs.sh --full <site>/i3pcf_pairs/pixpoint_8.1.0_planB` once and set
  `I3PCF_PAIRS_DIR` in the site's env file. `submit_measure_gpu.sh` checks existence and sizes before every job that
  measures the i3PCF; a missing or unreadable file is an error, never a silent rebuild (`i3pcf.py`).
* `make_i3pcf_pairs.py` stays for new footprints only (it reproduces the BFD files; `--compare` checks against
  existing files); changing a pair file requires a new configuration and a remeasurement of every mock and the data.
