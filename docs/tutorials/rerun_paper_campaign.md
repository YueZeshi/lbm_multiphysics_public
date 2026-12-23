# Re-running the paper campaign

Recipe for regenerating the six-temperature wood-sphere campaign that the paper
reports.  It is written to be run on any machine with the code checkout.

## 1. Use the latest code

Run on the current `develop`.  The paper's numbers were produced from tree
`36414b1d` (2026-10-30), but the solver has changed since and later commits fix
defects in the older kernels, so the current head is the version to trust.
A run on the current head is therefore a *new* result: compare it with the
paper values in section 4 and update the paper when they differ.

```bash
git clone <repository> lbm_multiphysics
cd lbm_multiphysics
git switch develop
git pull
git log -1 --format='%h %ad %s' --date=short   # record the tree you ran
```

The old tree is still reachable with `git checkout 36414b1d`; use it only to
explain a difference, not as the default.

## 2. Environment

```bash
make setup          # uv sync + dependency check (Python 3.12)
```

A GPU is used automatically when Taichi finds one; otherwise the CPU backend
runs the same cases much more slowly.

## 3. Run the six legs

Run **from the repository root**: the case files write to a relative
`output_dir` (`runs/park3_ax3r_2026-10-30/T<temp>_p3`), so a different working
directory silently scatters the output somewhere else.

```bash
for T in 633 688 736 783 831 879; do
    .venv/bin/lbm -c configs/park3_ax3r_2026-10-30/T${T}_p3.yaml
done
```

Windows PowerShell:

```powershell
foreach ($T in 633,688,736,783,831,879) {
    .\.venv\Scripts\lbm.cmd -c "configs\park3_ax3r_2026-10-30\T${T}_p3.yaml"
}
```

Each leg is a long run (hours on CPU, minutes on GPU).  Expected record length
per leg: 633 K 1200 s, 688 K 900 s, 736 K 650 s, 783 K 600 s, 831 K 500 s,
879 K 450 s.

## 4. Comparison baseline (paper, Table 3)

With the latest code some deviation from these is expected.  Record it rather
than forcing a match:

| T_wall (K) | 633 | 688 | 736 | 783 | 831 | 879 |
|---|---|---|---|---|---|---|
| `t_e,10` (s) | 348 | 213 | 147 | 106 | 78 | 59 |
| `t_e,50` (s) | 754.2 | 393.9 | 265.9 | 193.8 | 146.9 | 114.5 |
| `Y_end` (-) | 0.372 | 0.246 | 0.226 | 0.211 | 0.198 | 0.187 |

A deviation of a few per cent is a kernel change; a factor is a different case.

## 5. Archive the minimal outputs

Do not commit whole run directories.  Use the archiver in this repository:

```bash
python scripts/experiments/archive_run_outputs.py \
    --source runs/park3_ax3r_2026-10-30/T736_p3 \
    --dest data/archive/park3_ax3r_2026-10-30/T736_p3 --dry-run
```

Then drop `--dry-run` once the file list and size look right.  The script writes
`MANIFEST.sha256` next to the archived files.  Note the tree commit from
section 1 in the archive directory name or a small `README`, so an archive is
never confused with one produced by another tree.

## 6. Regenerate the figures

With the archived outputs in place:

```bash
LBM_REPO=<path to this checkout> python scripts/experiments/paper_figures/make_figures.py
```
