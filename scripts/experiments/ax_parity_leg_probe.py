"""Host-side probe of the ax parity legs: which effective values does each leg RUN with?

Usage:
    .venv/Scripts/python.exe scripts/experiments/ax_parity_leg_probe.py <cfg.yaml> [cfg2.yaml ...]

Why this exists (AGENTS R70 / R64): a config key can be present and still not reach
the kernel.  This probe builds each leg through the SAME production path the
runner uses (`SimulationRunner._load_all()`, as
`scripts/experiments/ax_campaign_effective_lane_probe.py` does) and prints the
host-side truth the kernel consumes:

  * fluid capacity model (CONSTANT / POLYNOMIAL / NASA7) and cp(T) evaluated with
    the kernel's own formula (`src/LBM/LBM_ax/_collision.py::fluid_capacity_model`:
    Horner a0..a4 times R), so the cp change is a reading, not a claim;
  * fluid thermal diffusivity model (DERIVED / CONSTANT) and the alpha ratio
    alpha_new/alpha_base = cp_base/cp_new that a cp change implies (k and rho
    are untouched in that leg);
  * solid thermal diffusivity model (DERIVED / CONSTANT) plus the derived
    alpha_s = k_m/(rho_m*cp_m) per solid phase, with the matrix density
    rho_m = rhos/solid (see `src/LBM/LBM_ax/_step_sources.py:679-708`);
  * the species diffusivities actually stored by the loader (`lb.sp__D`) and the
    per-species viscosity records (`lb._sp_visco`);
  * the Darcy coefficient stored in the field (`lb.coefDarcy`) and the implied
    beta = eps*nu_lu*coefDarcy (the drag-lane number the kernel uses).

The probe prints the raw quantities it reads, so every line can be refuted.
"""
import logging
import pathlib
import sys

import yaml

import LBM
from LBM.run.runner import SimulationRunner
from LBM.util.constant import R

# R08: the Windows console is GBK; never raise on an unencodable character.
sys.stdout.reconfigure(errors="replace")

# The three temperatures this family is read at.
PROBE_T = (305.0, 736.0, 2300.0)


class Quiet(logging.Logger):
    """Collect warnings instead of printing them (the runner logs a lot)."""

    def __init__(self, n):
        super().__init__(n)
        self.records = []

    def handle(self, record):
        if record.levelno >= logging.WARNING:
            self.records.append(record.getMessage().strip().splitlines()[0])


def _horner5(row, t):
    """The kernel's NASA-7 evaluation: ((a4*T+a3)*T+a2)*T+a1)*T+a0 (a0..a4)."""
    return (((row[4] * t + row[3]) * t + row[2]) * t + row[1]) * t + row[0]


def _name(model):
    return getattr(model, "name", str(model))


def probe(path: pathlib.Path) -> None:
    print("=" * 78)
    print(f"PROBE {path.as_posix()}")
    print("=" * 78)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg.setdefault("basic", {})["arch"] = "cpu"  # probe on the CPU, keep the GPU free
    log = Quiet("probe")
    log.setLevel(logging.WARNING)
    r = SimulationRunner(cfg, log)
    r.mode = "production"  # SimulationRunner.__init__ does NOT set this
    r._load_all()
    r._load_initial()  # the Darcy coefficient and the solid are set here, not in _load_all
    lb = r.lb

    # --- fluid heat capacity -------------------------------------------------
    cm = getattr(lb, "TF_capacity_model", None)
    print(f"  fluid capacity model = {_name(cm)}")
    print(f"  TF_capacity (constant slot) = {getattr(lb, 'TF_capacity', None)}")
    nasa = getattr(lb, "TF_NASA_coef", None)
    trange = getattr(lb, "TF_Trange", None)
    print(f"  TF_NASA_coef = {nasa}")
    print(f"  TF_Trange    = {trange}")
    cp_base = 1000.0
    for t in PROBE_T:
        if nasa and nasa[0] and any(nasa[0]):
            row = nasa[0] if t < trange[1] else nasa[1]
            cp = _horner5(row, t) * R
            print(f"    cp({t:7.1f} K) = {cp:10.3f} J/(kg K)   "
                  f"(kernel formula Horner(a0..a4) * R={R})   ratio vs 1000 = {cp / cp_base:.5f}")
        else:
            print(f"    cp({t:7.1f} K) = {cp_base:10.3f} J/(kg K)   (constant slot)")

    # --- fluid thermal diffusivity -------------------------------------------
    print(f"  fluid diff model = {_name(getattr(lb, 'TF_diff_model', None))}  "
          f"TF_thermal_diff = {getattr(lb, 'TF_thermal_diff', None)}")
    cond_model = _name(getattr(lb, "TF_cond_model", None))
    poly = getattr(lb, "TF_cond_poly", None)
    print(f"  fluid conductivity model = {cond_model}  poly = {poly}  "
          f"k_const = {getattr(lb, 'TF_conductivity', None)}")
    if poly and any(poly):
        for t in PROBE_T:
            k = (((poly[4] * t + poly[3]) * t + poly[2]) * t + poly[1]) * t + poly[0]
            print(f"    kappa_eff({t:7.1f} K) = {k:.6f} W/(m K)")

    # --- solid thermal diffusivity -------------------------------------------
    print(f"  solid diff model = {_name(getattr(lb, 'TS_diff_model', None))}  "
          f"TS_thermal_diff = {getattr(lb, 'TS_thermal_diff', None)}")
    print(f"  solid conductivity model = {_name(getattr(lb, 'TS_cond_model', None))}  "
          f"solidK table (only when thermalPropertiesSolid.solidK is declared): "
          f"k_wood = {getattr(lb, 'TS_k_wood', None)}  "
          f"k_inter = {getattr(lb, 'TS_k_inter', None)}  "
          f"k_char = {getattr(lb, 'TS_k_char', None)}")

    # --- species diffusivity / viscosity records ------------------------------
    sp = list(getattr(lb, "species", []) or [])
    sp_names = [getattr(s, "name", None) or getattr(s, "specie", None) or str(s) for s in sp]
    ds = list(getattr(lb, "sp__D", []) or [])
    vis = list(getattr(lb, "_sp_visco", []) or [])
    print(f"  species = {sp_names}")
    print(f"  sp__D (resolved physical diffusivity, m2/s) = "
          f"{ {n: d for n, d in zip(sp_names, ds)} }")
    print(f"  _sp_visco (kind, As, Ts, Tref) = "
          f"{ {n: v for n, v in zip(sp_names, vis)} }")

    # --- Darcy ----------------------------------------------------------------
    coef = lb.coefDarcy.to_numpy()
    print(f"  coefDarcy: max = {coef.max():.6g}  nonzero cells = {int((coef > 0).sum())}")
    rho = cfg.get("initialCondition", {}).get("solid", {}).get("particle", {})
    eps = float(rho.get("porosity", 0.0) or 0.0)
    solid_frac = 1.0 - eps
    nu_lu_ref = getattr(lb, "_sutherland_nu_range", None)
    nus = nu_lu_ref() if nu_lu_ref else ()
    if nus:
        for label, nu_lu in (("nu_lu@Trange-low", nus[0]), ("nu_lu@Trange-high", nus[1])):
            beta = eps * nu_lu * coef.max()
            print(f"    beta = eps*nu_lu*coefDarcy = {eps}*{nu_lu:.6f}*{coef.max():.6g} = {beta:.1f}"
                  f"   ({label})")
    rhos = float(rho.get("rho", 0.0) or 0.0)
    if solid_frac > 0.0 and rhos > 0.0:
        rho_m = rhos / solid_frac
        print(f"  solid: rhos(apparent) = {rhos}  solid fraction = {solid_frac:.3f}  "
              f"rho_m(matrix) = {rho_m:.3f} kg/m3")
        for phase, k, cp in (("wood", 0.25, 2400.0), ("intermediate", 0.2, 1500.0),
                             ("char", 0.2, 1500.0)):
            print(f"    derived alpha_s({phase:11s}) = k/(rho_m*cp) = {k}/({rho_m:.1f}*{cp}) "
                  f"= {k / (rho_m * cp):.6e} m2/s")

    for w in log.records:
        print(f"  WARN: {w}")
    print()


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    print(f"[probe] LBM from {LBM.__file__}", flush=True)
    for arg in sys.argv[1:]:
        probe(pathlib.Path(arg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
