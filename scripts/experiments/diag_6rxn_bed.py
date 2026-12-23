"""扫六反应腿全部快照：床区 wood 是否反应、TS 何时变 NaN。"""
import os, re, numpy as np

RUN = "qz350_bed_ramp20_6rxn"
DIR = os.path.join("runs", RUN)
V_REF, V_SCALE = 300.0, 1000.0

files = sorted(f for f in os.listdir(DIR) if re.match(r"^full_snap_(\d+)\.npz$", f))
print(f"{'t[s]':>8s}{'wood床均':>10s}{'TS床max':>10s}{'TS床nan':>9s}{'TS全域nan':>11s}{'char床均':>10s}{'inter床max':>11s}")
for fn in files:
    d = np.load(os.path.join(DIR, fn))
    s = np.asarray(d["solid"], float)
    sp = {k[3:]: np.asarray(d[k], float) for k in d.files if k.startswith("sp_")}
    TS = V_REF + np.asarray(d["TS"], float) * V_SCALE
    t = float(d["t_phys"])
    bed = (s>0)&(s<1)&(sp['wood']>1)
    wood_mean = sp['wood'][bed].mean() if bed.any() else float('nan')
    ts_bed = TS[bed]
    print(f"{t:8.1f}{wood_mean:10.2f}{np.nanmax(ts_bed):10.1f}"
          f"{int(np.isnan(ts_bed).sum()):9d}{int(np.isnan(TS).sum()):11d}"
          f"{sp['char'][bed].mean() if bed.any() else 0:10.4g}"
          f"{sp['intermediate'][bed].max() if bed.any() else 0:11.4g}")
