# Hypatia (UCL) operational notes for the DES/DECADE run

- The login node sees `/share/lustre` through an NFS re-export that lags and drops out: installs, `git` on large
  trees, Python and heavy file work fail or crawl there. Run them on a compute node (`sbatch`/`srun`). Compute nodes
  mount Lustre natively.
- Environment: `env.sh` (conda prefix `LSS_ENV`, Python 3.11, numpy 2, GLASS 67a0af1bd; threads per worker).
- Knowledge base: the COSMO-SBI umbrella (`.felt` link, `bin/kb sync` / `bin/kb commit`); its `AGENTS.md` is the
  policy. Most fibers are `not-audited`: verify numbers against primary outputs.
- Nodes have no memory cgroup: process-tree RSS double counts copy-on-write pages of forked workers; measure node
  memory with `free` / `/proc/meminfo`.
