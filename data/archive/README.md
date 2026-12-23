# Archived run outputs

Run outputs are not tracked in this repository by default.  When a result has to
stay available for figure generation or for a published comparison, archive the
**minimum** needed here, one directory per campaign and leg:

```
data/archive/<campaign>/<leg>/
├── ax_timeseries.csv      # the per-step history used by the figure scripts
├── metrics.json           # derived landmarks (t_e,50, Y_end, peak temperatures)
├── fields_t*.npz          # only the snapshots a figure actually reads
└── MANIFEST.sha256        # sha256sum format, written by the archiving script
```

Use `scripts/experiments/archive_run_outputs.py` instead of copying by hand:

```bash
python scripts/experiments/archive_run_outputs.py \
    --source runs/park3_ax3r_2026-10-30/T736_p3 \
    --dest data/archive/park3_ax3r_2026-10-30/T736_p3 --dry-run
```

Rules:

- Never archive a whole run directory: it contains VTK dumps, checkpoints and
  logs that the figures do not read and that would dominate the repository size.
- Every archived leg records the code tree that produced it (see the tree
  anchors in the project documentation).  A re-run with a different tree is a
  different archive.
- Verify an archive with `sha256sum -c MANIFEST.sha256` before relying on it.
- Large archives belong in a data repository (e.g. Zenodo) with a DOI; keep only
  the small, figure-critical files here.
