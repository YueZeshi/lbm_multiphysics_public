"""probe_inline_nee.py — AA read-side inlined NEE vs post-kernel NEE vs AB.

Experiment for feat/aa-inline-nee: does moving the wall NEE reconstruction
into the AA even substep (fresh non-equilibrium) eliminate the documented
single-buffer half-step delay (0.3-0.7% Poiseuille u_max, Couette drift)?

Usage (one config per process — Taichi JIT relocation crash if shared):
    python scripts/probe_inline_nee.py --case pois  --mode ab|aa|aa-inline
    python scripts/probe_inline_nee.py --case couette --mode ab|aa|aa-inline
"""
import argparse

import numpy as np
import taichi as ti


def _make(case: str, mode: str, no_skip_post: bool = False):
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, default_fp=ti.f64,
            log_level=ti.ERROR, offline_cache=False)
    from LBM.LBM2D import LBM2DSolver
    from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL
    sm = {"ab": STREAMING_MODEL.AB, "aa": STREAMING_MODEL.AA}[mode if mode != "aa-inline" else "aa"]
    return LBM2DSolver, sm, mode, BC_FLOW, COLLISION_MODEL, no_skip_post


def _apply_mode(s, mode, no_skip_post):
    if mode == "aa-inline":
        s._aa_inline_nee[None] = 1
        s._aa_inline_nee_post[None] = 1 if no_skip_post else 0


def run_poiseuille(mode: str, no_skip_post: bool = False, nu: float = 3e-5, steps: int = 5000):
    """x-periodic + y-wall, uniform body force → parabolic profile."""
    LBM2DSolver, sm, mode, BC_FLOW, COLLISION_MODEL, no_skip_post = _make("pois", mode, no_skip_post)
    NX, NY, DX, DT = 40, 20, 2e-4, 5e-5
    NU, FX, STEPS = nu, 1e-4, steps
    s = LBM2DSolver(NX * DX, NY * DX, 1, DX, DT, "probe_inline_pois",
                    False, False, False, False,
                    streaming_model=sm, collision_model=COLLISION_MODEL.BGK)
    s.set_BC(0, BC_FLOW.periodic); s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.wall); s.set_BC(3, BC_FLOW.wall)
    s.set_viscosity(NU)
    s.ext_f[None] = ti.Vector([FX, 0.0, 0.0])
    _apply_mode(s, mode, no_skip_post)
    s.init_simulation()
    rho0 = float(s.rho.to_numpy().mean())
    for _ in range(STEPS):
        s.step()
    v = s.v.to_numpy()[..., 0, :]
    ux = v[:, :, 0]
    prof = ux[ux.shape[0] // 2, :]
    u_max = float(np.max(np.abs(prof)))
    p_norm = prof / u_max
    y = np.linspace(-1, 1, NY)
    ana = 1 - y ** 2
    ss_res = np.sum((p_norm - ana) ** 2)
    ss_tot = np.sum((ana - ana.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    rho1 = float(s.rho.to_numpy().mean())
    print(f"[poiseuille/{mode}] u_max={u_max:.6f}  R2={r2:.6f}  "
          f"rho_drift={(rho1 - rho0) / rho0 * 100:+.4f}%")


def run_couette(mode: str, no_skip_post: bool = False):
    """x-periodic, bottom wall stationary, top inlet lid U → linear profile."""
    LBM2DSolver, sm, mode, BC_FLOW, COLLISION_MODEL, no_skip_post = _make("couette", mode, no_skip_post)
    NX, NY, DX, DT = 20, 20, 2e-4, 5e-5
    NU, U_LID, STEPS = 3e-5, 0.05, 20000
    s = LBM2DSolver(NX * DX, NY * DX, 1, DX, DT, "probe_inline_cou",
                    False, False, False, False,
                    streaming_model=sm, collision_model=COLLISION_MODEL.BGK)
    s.set_BC(0, BC_FLOW.periodic); s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.wall)      # bottom: stationary
    s.set_BC(3, BC_FLOW.inlet)     # top: moving lid
    s.set_viscosity(NU)
    s.set_v_BC_value(3, [U_LID, 0.0, 0.0])
    _apply_mode(s, mode, no_skip_post)
    s.init_simulation()
    rho0 = float(s.rho.to_numpy().mean())
    for _ in range(STEPS):
        s.step()
    v = s.v.to_numpy()[..., 0, :]
    ux = v[:, :, 0]
    prof = ux[ux.shape[0] // 2, :]
    u_max = float(np.max(np.abs(prof)))
    p_norm = prof / u_max
    y = np.linspace(0, 1, NY)
    ana = y  # u/U = y/H
    ss_res = np.sum((p_norm - ana) ** 2)
    ss_tot = np.sum((ana - ana.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    rho1 = float(s.rho.to_numpy().mean())
    print(f"[couette/{mode}] u_max={u_max:.6f}  R2={r2:.6f}  "
          f"rho_drift={(rho1 - rho0) / rho0 * 100:+.4f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=["pois", "couette"], required=True)
    ap.add_argument("--mode", choices=["ab", "aa", "aa-inline"], required=True)
    ap.add_argument("--no-skip-post", action="store_true",
                    help="aa-inline: keep the post-kernel even NEE running "
                         "(isolate inline-write correctness from skip-post)")
    ap.add_argument("--nu", type=float, default=3e-5, help="viscosity (pois)")
    ap.add_argument("--steps", type=int, default=0, help="override steps")
    a = ap.parse_args()
    if a.case == "pois":
        run_poiseuille(a.mode, a.no_skip_post, a.nu, a.steps or 5000)
    else:
        run_couette(a.mode, a.no_skip_post)
