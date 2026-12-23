import os
import numpy as np

OLD = os.path.join(os.environ.get("TEMP", "."), "old_steepcone_final.npz")
cases = (
    ("old  (steep 26.565 deg, z=310-350)", OLD),
    ("new  (long  7.782 deg, z=200-350)",
     "runs/qz350_full/full_snap_final.npz"),
)
for tag, p in cases:
    d = np.load(p)
    TF = 300.0 + d["TF"] * 1000.0
    TS = 300.0 + d["TS"] * 1000.0
    print(f"\n{tag}   t={float(d['t_phys']):.0f}s")
    print(f"  TF[{TF.min():.0f},{TF.max():.0f}] TS[{TS.min():.0f},{TS.max():.0f}] "
          f"|v|max={d['vmag'].max():.4f}")
    for n in ("wood", "char", "tar", "syngas", "intermediate"):
        a = d[f"sp_{n}"]
        print(f"  {n:12s} max={a.max():9.4g}  sum={a.sum():.6g}")
