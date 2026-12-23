## Same-packing CUDA run and portable 1,070-disk geometry

The fresh 1,070-disk case uses flow length 10 mm × cross-channel height 40 mm, with a 3 mm bed, 200 µm disks, `dx=50 µm`, `dt=50 µs`, 1 mm/s inlet, 700 K inlet/walls, porosity 0.35 inside the particle envelope, skeletal density 600 kg/m³, Darcy coefficient 1e8 m⁻², heat-transfer coefficient 500 W/m²K, and the registered three-step reaction network. It is an exploratory, not calibrated, model. Species and field sums below are solver units, not physical yields.

The exact ordered RSA centers and packing metadata (seed 20261206, 1,070 disks, realized projected area fraction 0.3001342981554534, minimum surface gap 8.1905247e-8 m) are embedded in `configs/packed_disks_2d_40x10mm_bed3mm_200um_u1mms_20261204.json` and stored separately in `configs/packed_disks_2d_40x10mm_bed3mm_200um_u1mms_20261204_packing.json`. The latter round-trips through `random_disk_rsa.py --packing-json` with the same ordered centers. The manifest is custom runner metadata, **not** a production `lbm -c` config. No production YAML for this exact 10×40 mm / 1,070-disk case exists. The runnable solver file is `scripts/experiments/run_2d_packed_disk_bed.py`; run it from the repository root with the tracked packing JSON and a new empty output directory:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TI_CPU_MULTI_THREAD=0 \\
  .venv/bin/python scripts/experiments/run_2d_packed_disk_bed.py \\
  --arch cuda \\
  --packing-json configs/packed_disks_2d_40x10mm_bed3mm_200um_u1mms_20261204_packing.json \\
  --out runs/<new-empty-directory> --steps 50000
```

The exact initial CUDA handoff was verified from step 200,000 (10.0 s). Two restart canaries then advanced to steps 201,000 and 201,200 with finite fields, restored chemistry counters, and solid closure. Serial, paired-checkpoint segments subsequently crossed step 1,000,000 = 50.0 s and continued. The latest recorded history/checkpoint at this report edit is step 1,824,542 = 91.2271 s; re-read the run folder for newer progress.

At the 50.0 s milestone the solver saved a full field snapshot and the postprocessor produced an 8-panel horizontal strip, equal mm axes (disks remain circular), thermal/species/velocity history, numeric report and cumulative GIF. The GIF is deliberately filtered to exact 50 s frames; it currently contains the 50 s frame only, so it is a single-frame GIF until the next milestone is added. Intermediate watchdog stop-point plots are retained separately and excluded from the milestone animation.

## Shared-workstation safety and scope

This machine is shared. Before each short segment the guarded controller checks `nvidia-smi`, recovery status and the thermal/resource preflight; while running it polls for an external GPU compute PID, a recovery request or temperature ≥75°C and sets a safe stop marker. One segment therefore runs at a time, with 2.5 s simulation-time maximum and a short operator wall-clock window. Preserve these idle-only checks when continuing.

At 160,000 cells a checkpoint has about 62.7 MB logical array payload. A 20 µm grid is only an estimate (6.25× the cells, about 392 MB payload before Taichi/runtime overhead) and has not been run. Do not infer physical mass yields from solver-unit field sums, and do not interpret finite state as completed pyrolysis.
