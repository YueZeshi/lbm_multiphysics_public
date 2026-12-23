"""Which field goes non-finite FIRST, and at what step?

Decisive split between two hypotheses for the throat NaN:
  H1 hydrodynamics  -- gas leaks INTO the cone (porosity 0.2, darcy 1e8) and is
                       squeezed; v/rho diverge first, TF/TS follow.
  H2 thermal        -- the gas-side diffusivity book k/(cp*rho*(1-solid)) or the
                       LTNE exchange overshoots on the thin diagonal cone, TS
                       diverges while v stays bounded.

Prints a per-CHK trace of max|v|, max|rho|, max|TF|, max|TS| and the location of
each peak, then on the first non-finite check reports WHICH arrays are bad.

Env: LBM_QZ_NOCONE=1 to drop the cone (control run).
"""
import logging
import os
import numpy as np
from LBM.config import load_config
from LBM.run.runner import SimulationRunner

CFG = os.environ.get("LBM_QZ_CFG", "configs/ax_qz350_full_physics.yaml")
DX = 5e-4
MAXSTEPS = int(os.environ.get("LBM_QZ_STEPS", "4000"))
CHK = 50

logging.disable(logging.CRITICAL)
cfg = load_config(CFG)
cfg["basic"]["arch"] = "cpu"
cfg["module"]["chemistry"] = False
cfg["module"]["radiation"] = False
cfg["basic"]["pyroMassSource"] = False
cfg["basic"]["pyroMassSourceEnthalpy"] = False
if os.environ.get("LBM_QZ_CONE_PORO") is not None:
    p = float(os.environ["LBM_QZ_CONE_PORO"])
    cfg["initialCondition"]["solid"]["cone"]["porosity"] = p
    print(f"[CONE_PORO] {p}")
if os.environ.get("LBM_QZ_NOCONE"):
    cfg["geometry"].pop("outlet_cone", None)
    cfg["initialCondition"]["solid"].pop("cone", None)
    print("[NOCONE]")

runner = SimulationRunner(cfg, logging.getLogger("d"))
runner.mode = "verify"; runner.restart_path = None
runner._load_all(); lb = runner.lb
runner._load_initial(); lb.init_simulation()

solid = np.asarray(lb.solid.to_numpy())
nr, nz = solid.shape

print(f"[flags] TF_diff_model={lb.TF_diff_model}  TF_thermal_diff={lb.TF_thermal_diff:.3e}")
print(f"[flags] _fluid_capacity_volumetric={lb._fluid_capacity_volumetric}  "
      f"_capvol_diffusivity_keeps_eps={lb._capvol_diffusivity_keeps_eps}  "
      f"solid max={solid.max():.3f}")


def vmag(v):
    if v.shape == (3, nz, nr) or v.shape == (2, nz, nr):
        return np.sqrt(v[0].T ** 2 + v[1].T ** 2)
    if v.shape == (nz, nr, 3) or v.shape == (nz, nr, 2):
        return np.sqrt(v[..., 0] ** 2 + v[..., 1] ** 2)
    if v.shape == (nr, nz, 3) or v.shape == (nr, nz, 2):
        return np.sqrt(v[..., 0] ** 2 + v[..., 1] ** 2)
    if v.shape == (3, nr, nz) or v.shape == (2, nr, nz):
        return np.sqrt(v[0] ** 2 + v[1] ** 2)
    raise ValueError(f"v shape {v.shape} nr={nr} nz={nz}")


def peak(a, name):
    if not np.isfinite(a).any():
        return f"{name}=ALLNaN"
    b = np.where(np.isfinite(a), np.abs(a), -1.0)
    k = np.unravel_index(np.argmax(b), a.shape)
    return (f"{name}={b[k]:.4g}@z{(k[1]+.5)*DX*1e3:.0f}r{(k[0]+.5)*DX*1e3:.0f}"
            f"(s{solid[k]:.2f})")


first_bad = None
for k in range(1, MAXSTEPS + 1):
    lb.step()
    if k % CHK:
        continue
    v = vmag(np.asarray(lb.v.to_numpy()))
    rho = np.asarray(lb.rho.to_numpy())
    tf = np.asarray(lb.TF_S.to_numpy())
    ts = np.asarray(lb.TS_S.to_numpy())
    bads = {n: not np.isfinite(a).all()
            for n, a in (("v", v), ("rho", rho), ("TF", tf), ("TS", ts))}
    print(f"step {k:5d} " + " ".join(
        peak(a, n) for n, a in (("|v|", v), ("rho", rho), ("TF", tf), ("TS", ts))))
    if any(bads.values()):
        first_bad = (k, bads)
        print(f"\n*** first non-finite at step {k}: "
              + ", ".join(n for n, b in bads.items() if b))
        for n, a in (("v", v), ("rho", rho), ("TF", tf), ("TS", ts)):
            if bads[n]:
                ii, jj = np.nonzero(~np.isfinite(a))
                print(f"    {n}: {len(ii)} cells  z[{jj.min()*DX*1e3:.1f},"
                      f"{jj.max()*DX*1e3:.1f}] r[{ii.min()*DX*1e3:.1f},"
                      f"{ii.max()*DX*1e3:.1f}]  solid@bad mean={solid[~np.isfinite(a)].mean():.3f}")
        break

print("\nDONE", first_bad)
