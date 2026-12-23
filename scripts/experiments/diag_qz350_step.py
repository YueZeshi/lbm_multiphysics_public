"""Per-step diagnostic: find when/where TF_S/TS_S first goes NaN and dump the
cone-cell state + capacity flags just before.  Temperature-only run.
"""
import logging
import numpy as np
from LBM.config import load_config
from LBM.run.runner import SimulationRunner

CFG = "configs/ax_qz350_full_physics.yaml"
logging.disable(logging.CRITICAL)
cfg = load_config(CFG)
cfg["module"]["radiation"] = False
cfg["module"]["chemistry"] = False
cfg["basic"]["pyroMassSource"] = False
cfg["basic"]["pyroMassSourceEnthalpy"] = False
cfg["basic"]["arch"] = "cpu"
runner = SimulationRunner(cfg, logging.getLogger("d"))
runner.mode = "verify"
runner.restart_path = None
runner._load_all()
lb = runner.lb
runner._load_initial()
lb.init_simulation()

print("flags: capvol=", getattr(lb, "_fluid_capacity_volumetric", "?"),
      " capvol_keeps_eps=", getattr(lb, "_capvol_diffusivity_keeps_eps", "?"),
      " TF_diff_model=", getattr(lb, "TF_diff_model", "?"),
      " TS_diff_model=", getattr(lb, "TS_diff_model", "?"),
      " tf_diff=", getattr(lb, "TF_thermal_diff", "?"),
      " ts_diff=", getattr(lb, "TS_thermal_diff", "?"))

solid = np.asarray(lb.solid.to_numpy())
ii, jj = np.where(solid >= 0.999)
# a cone cell around z=330mm (j = z/DX): pick the one closest to z=330
j_t = int(330e-3 / 5e-4)
k = np.argmin(np.abs(jj - j_t))
ci, cj = int(ii[k]), int(jj[k])
print(f"cone probe cell i={ci} j={cj}  z={(cj+.5)*0.5:.1f}mm r={(ci+.5)*0.5:.1f}mm")

def val(name):
    f = getattr(lb, name, None)
    if f is None:
        return None
    return float(np.asarray(f.to_numpy())[ci, cj])

for k in range(1, 11):
    lb.step()
    tf = np.asarray(lb.TF_S.to_numpy())
    ts = np.asarray(lb.TS_S.to_numpy())
    ntf, nts = int((~np.isfinite(tf)).sum()), int((~np.isfinite(ts)).sum())
    print(f"step {k}: nanTF={ntf} nanTS={nts} | "
          f"max|TF_S|={np.nanmax(np.abs(tf)):.3g} max|TS_S|={np.nanmax(np.abs(ts)):.3g} | "
          f"cone TF_S={tf[ci,cj]:.4g} TS_S={ts[ci,cj]:.4g} | "
          f"solid={solid[ci,cj]:.3f} rhos={val('rhos'):.4g}")
