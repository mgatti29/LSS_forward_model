# LSS_forward_model: agent instructions

- The package is survey-agnostic: sample definitions, footprints, rotations, nuisance sharing and production
  scheduling belong in the projects (`Projects/*`), not in `LSS_forward_model/`.
- Never push to this repository without the maintainer's approval.
- Forked process pools must use `maps.fork_pool` (workers run OpenMP/BLAS single-threaded): libgomp deadlocks in a
  child forked after the parent used multi-threaded OpenMP (healpy).
- Gower St style `z_values.txt` distances are h·χ_{w=-1} in Mpc/h (package-written files are Mpc). Never read the
  `cmd_*` columns directly: radial edges come from `halo_inputs.shell_radial_edges_Mpc`
  (`docs/halo_lightcone_inputs.md`). Halo catalogues without `lss_forward_model.halo_lightcone.*` parquet footer
  metadata predate the units fix.
- If a knowledge base is linked as `.felt` (felt), consult it before scientific changes and record results there;
  never push it without approval.
- Site-specific notes live with the project scripts (e.g. `Projects/des_decade_run/hypatia/CLAUDE.md`).
