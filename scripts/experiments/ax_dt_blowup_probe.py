"""ax_dt_blowup_probe.py -- localise a deterministic density blow-up as a function of DT.

WHY THIS EXISTS.  AGENTS (six-temperature campaign) records that `DT = 1e-3` at `DX = 1e-3`
on the h300 macro-TGA family dies at step ~200 with `rho_max = 9.782e24`, **bit-identically at
688 K and 879 K**, with TF non-finite and TS finite, while `DT = 1.5e-3` is clean -- so the
usable boundary was measured to lie in (1e-3, 1.5e-3] and the cause was never attributed.
`9.8e24 ~ EPS^-2` with `EPS = 1e-12` is the signature of a division by an EPS-clamped
quantity whose result is consumed by the same division once more, i.e. the "guard" IS the
mechanism.  This probe is the instrument that turns that into a line number.

WHAT IT REPORTS, per sampled step
---------------------------------
`rho_min / rho_max / |v|max / TF band / TS band`, and at the first step where anything is
non-finite OR `rho_max` exceeds `--bail` it dumps a *local* picture instead of just a value:
the argmax cell, the cell's `solid`/`coefDarcy`, the last finite frame's value there (to show
whether it jumped in one step = algebraic, or grew = unstable), and the per-field NaN order.
That distinction is the whole judgement: a one-step jump to 1e24 is a divide, a smooth ramp is
a stability loss, and the two have different fixes (a floor vs a scheme).

Usage (one process per arm; PYTHONPATH names the tree, and the first line prints it):

    PYTHONPATH=src python scripts/experiments/ax_dt_blowup_probe.py --config <cfg.yaml> --dt 1e-3
    PYTHONPATH=src python scripts/experiments/ax_dt_blowup_probe.py --config <cfg.yaml> --dt 1.5e-3 --steps 400

ASCII output only (this repository's console is GBK; see `_gbk_print_scan.py`).
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]

import LBM
from LBM.run.runner import SimulationRunner, _species_mass_totals


def field_stats(lb):
    """Everything the blow-up can show up in first, read as host numpy."""
    out = {}
    out["rho"] = np.asarray(lb.rho.to_numpy(), dtype=np.float64)
    out["v"] = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    for name in ("TF_S", "TS_S"):
        f = getattr(lb, name, None)
        if f is not None:
            out[name] = np.asarray(f.to_numpy(), dtype=np.float64)
    return out


def describe(lb, prev_argmax, bail):
    """A local picture at the first bad step: which field, which cell, jump or ramp."""
    st = field_stats(lb)
    lines = []
    bad = {k: (~np.isfinite(v)).sum() for k, v in st.items()}
    lines.append(f"    non-finite counts: {bad}")
    rho = np.where(np.isfinite(st["rho"]), st["rho"], -np.inf)
    i = int(np.unravel_index(np.argmax(rho), rho.shape)[0])
    j = int(np.unravel_index(np.argmax(rho), rho.shape)[1])
    lines.append(f"    rho argmax at (i,j) = ({i},{j})  rho_max = {float(np.nanmax(rho)):.6e}")
    for key in ("solid", "coefDarcy"):
        f = getattr(lb, key, None)
        if f is not None:
            a = np.asarray(f.to_numpy(), dtype=np.float64)
            lines.append(f"    {key}[i,j] = {a[i, j]:.4e}  (grid max {a.max():.4e})")
    lines.append(f"    r_field[i] = {float(np.asarray(lb.r_field.to_numpy())[i]):.4e}")
    sp = np.asarray(lb.drho.to_numpy(), dtype=np.float64) if hasattr(lb, "drho") else None
    if sp is not None:
        lines.append(f"    drho[i,j] = {sp[i, j]:.4e}  max|drho| = {np.abs(sp).max():.4e}")
    v = st["v"]
    lines.append(f"    |v| at argmax = {float(np.hypot(v[i, j, 0], v[i, j, 1])):.5f} LU")
    if prev_argmax is not None:
        pi, pj, prho = prev_argmax
        lines.append(f"    last finite frame: argmax was ({pi},{pj}) with rho = {prho:.6e}"
                     "  -> " + ("JUMP in one step (algebraic/divide)" if prho < 1e6
                                 else "growing (unstable mode)"))
    return lines, (i, j, float(np.nanmax(rho)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dt", type=float, default=None, help="override timeControl.DT")
    ap.add_argument("--dx", type=float, default=None, help="override the geometry/grid DX")
    ap.add_argument("--viscosity", type=float, default=None,
                    help="override flowProperties.viscosity.value (m2/s). Single-knob arm: "
                         "changing nu at fixed DT separates 'the omega clamp binds' from "
                         "'the time step itself is too small'.")
    ap.add_argument("--omega-cap", type=float, default=None,
                    help="patch OMEGA_BGK_MAX for this process only. Discriminates the clamp "
                         "hypothesis directly: if the blow-up is the clamp, raising it must "
                         "clean the same arm with nothing else changed.")
    ap.add_argument("--corner", action="store_true",
                    help="per-step trace of the cells that the localisation named as the birth "
                         "site: the axis row at the inlet corner ((0,0) and (0,1)), the wall "
                         "corner, and the pre-limiter |u_z| there. Prints jump-vs-ramp, which "
                         "is the difference between a divide and an unstable mode.")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--every", type=int, default=20)
    ap.add_argument("--bail", type=float, default=1e6,
                    help="rho_max above this counts as the failure being reproduced")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    log = logging.getLogger("dt_probe")
    log.addHandler(logging.StreamHandler(sys.stdout))
    log.setLevel(logging.WARNING)

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.dt is not None:
        cfg.setdefault("timeControl", {})["DT"] = args.dt
    if args.dx is not None:
        cfg.setdefault("timeControl", {})["DX"] = args.dx
    cfg.setdefault("basic", {})["arch"] = "cpu"
    # no VTK, no checkpoint: this probe is a judgement instrument, not a leg
    cfg.setdefault("outputControl", {})["vtk"] = {"clear": False, "interval": 1e9}
    cfg["outputControl"]["checkpoint"] = {"enabled": False}

    dt = float(cfg["timeControl"]["DT"])
    dx = float(cfg["timeControl"].get("DX", cfg["timeControl"].get("dx", 1e-3)))
    if args.viscosity is not None:
        vp = cfg.setdefault("flowProperties", {}).setdefault("viscosity", {})
        if isinstance(vp, dict):
            vp["value"] = args.viscosity
        else:
            cfg["flowProperties"]["viscosity"] = args.viscosity
    if args.omega_cap is not None:
        # OMEGA_BGK_MAX is a Python-level constant that the kernels read at TRACE time, so
        # patching every module that imported it before the first step() genuinely changes the
        # compiled clamp (and the offline cache keys on the traced source, not on this global --
        # which is exactly why the run also disables it below).
        from LBM.LBM_ax import _collision as _ac
        from LBM.LBM_ax import _flow as _af
        for mod in (_af, _ac):
            if hasattr(mod, "OMEGA_BGK_MAX"):
                mod.OMEGA_BGK_MAX = float(args.omega_cap)

    # The prediction under test, stated BEFORE the run (AGENTS A15/A17 discipline):
    #   nu_lu = nu_phys * dt / dx^2 ;  omega = 1/(3*nu_lu + 0.5) ;  clamp binds iff omega > cap
    # With nu_phys = 1.5e-5, dx = 1e-3 the clamp binds for dt < 1.2346e-3 -- which is the
    # interior of the interval AGENTS measured as "usable boundary (1e-3, 1.5e-3]".
    nu_phys = cfg.get("flowProperties", {}).get("viscosity")
    nu_phys = nu_phys.get("value") if isinstance(nu_phys, dict) else nu_phys
    nu_lu = float(nu_phys) * dt / dx ** 2 if nu_phys else float("nan")
    omega = 1.0 / (3.0 * nu_lu + 0.5)
    cap = float(args.omega_cap) if args.omega_cap else 1.8
    print(f"[probe] tag={args.tag}  LBM from {LBM.__file__}")
    print(f"[probe] DT={dt:g} DX={dx:g} dt/dx^2={dt / dx ** 2:.3e} steps={args.steps} "
          f"bail={args.bail:.1e}")
    print(f"[probe] nu_phys={nu_phys} -> nu_lu={nu_lu:.6f}  omega=1/(3nu+0.5)={omega:.5f} "
          f"cap={cap}  CLAMP BINDS = {omega > cap}")

    runner = SimulationRunner(cfg, log)
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    lb.init_simulation()
    if getattr(lb, "chemistry", False):
        lb.mass0_groups = _species_mass_totals(lb)

    prev = None
    bad_step = None
    for n in range(args.steps):
        runner._apply_ramps(lb)
        lb.step()
        if n % args.every and n != args.steps - 1:
            # still check every step for the failure, cheaply: one field read
            st = field_stats(lb)
            if not np.isfinite(st["rho"]).all() or np.nanmax(st["rho"]) > args.bail:
                bad_step = n
                break
            continue
        st = field_stats(lb)
        rho, v = st["rho"], st["v"]
        tf = st.get("TF_S")
        ts = st.get("TS_S")
        finite = np.isfinite(rho).all() and np.isfinite(v).all()
        umax = float(np.abs(v).max())

        def band(S, field):
            """Normalised S -> physical K through the solver's OWN map (never a typed 250/2050:
            the declared Trange is per-config and `Trange` is a map, not a clamp)."""
            if S is None:
                return ""
            ref = float(getattr(lb, f"{field}_v_ref"))
            scale = float(getattr(lb, f"{field}_v_scale"))
            return f"{field} [{ref + scale * float(np.nanmin(S)):.1f}," \
                   f"{ref + scale * float(np.nanmax(S)):.1f}] "

        print(f"  step {n:5d}: rho [{np.nanmin(rho):.4e},{np.nanmax(rho):.4e}] "
              f"|v|max={umax:.5f} "
              + band(tf, "TF") + band(ts, "TS")
              + ("" if finite else " NON-FINITE"))
        if args.corner:
            # The growth LAW is the diagnosis: a factor ~1/r = 2000 per step is a units/
            # half-step mismatch at the axis x inlet corner, a factor ~1e16 in ONE step is a
            # divide by an EPS-clamped denominator, and a smooth ramp is an unstable mode.
            # `Gsum/r` is printed next to rho so the two stages of the same readout are
            # separable without touching a production kernel.
            G = np.asarray(lb.G_buffer.to_numpy(), dtype=np.float64)
            gsum = G.sum(axis=2) if G.ndim == 3 else np.zeros_like(rho)
            ax_in = (0, 0)
            print(f"          corner rho(0,0)={rho[ax_in]:.4e} rho(0,1)={rho[0, 1]:.4e} "
                  f"rho(wall,0)={rho[-1, 0]:.4e} | Gsum(0,0)/r0={gsum[ax_in] / float(np.asarray(lb.r_field.to_numpy())[0]):.4e}"
                  f" | uz_raw(0,0)={np.asarray(lb.v_raw.to_numpy())[0, 0, 1]:.5f}"
                  f" uz(0,0)={v[0, 0, 1]:.5f} bc_v={lb.bc_v[2]}")
        sys.stdout.flush()
        if not finite or np.nanmax(rho) > args.bail:
            bad_step = n
            break
        prev_argmax = np.unravel_index(np.argmax(rho), rho.shape)
        prev = (int(prev_argmax[0]), int(prev_argmax[1]), float(rho[prev_argmax]))

    if bad_step is None:
        print(f"[probe] tag={args.tag} CLEAN through {args.steps} steps "
              f"(rho_max stayed under {args.bail:.1e})")
        return 0
    print(f"[probe] tag={args.tag} FAILED at step {bad_step} (t = {bad_step * dt:.3f} s)")
    lines, _ = describe(lb, prev, args.bail)
    for ln in lines:
        print(ln)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
