"""扫六反应腿全部快照：tar/char 全局 max 与 TS NaN 数随时间的出现顺序。"""
import os, re, numpy as np

RUN = "qz350_bed_ramp20_6rxn"
DIR = os.path.join("runs", RUN)
V_REF, V_SCALE = 300.0, 1000.0
files = sorted(f for f in os.listdir(DIR) if re.match(r"^full_snap_(\d+)\.npz$", f))
print(f"{'t[s]':>8s}{'tar gloMax':>12s}{'char gloMax':>13s}{'TS NaN':>9s}{'TS NaN%':>8s}")
prev_nan = 0
for fn in files:
    d = np.load(os.path.join(DIR, fn))
    s = np.asarray(d["solid"], float)
    sp = {k[3:]: np.asarray(d[k], float) for k in d.files if k.startswith("sp_")}
    TS = V_REF + np.asarray(d["TS"], float) * V_SCALE
    t = float(d["t_phys"])
    tar_mx = np.nanmax(sp["tar"]) if np.any(np.isfinite(sp["tar"])) else float('nan')
    char_mx = np.nanmax(sp["char"]) if np.any(np.isfinite(sp["char"])) else float('nan')
    nan = int(np.isnan(TS).sum())
    print(f"{t:8.1f}{tar_mx:12.4g}{char_mx:13.4g}{nan:9d}{100*nan/TS.size:7.1f}%")
