"""Does an ax scalar actually LEAVE through a directed open-outlet face?

Context ( §19.7):
in production the ax688 macro-TGA legs keep ~0.79 m0 of pyrolysis gas inside the
domain at t=870 s while the sampler's macro face flux claims ~3 m0 already left.
Either the sampler's口径 is wrong or the outflow is not realised.  This probe
settles it in a fixture where the truth is analytic: one PASSIVE tracer species,
no reactions, no temperature, steady through-flow.  A uniform tracer in a duct
with an open outlet must flush out on the residence time L/<u>; if the inventory
stays flat, the "free outflow" path in `_ab_scalar_stream` delivers nothing.

Three numbers are recorded every sample so they can be compared without
reinterpretation:

  I(t)        domain inventory,  I = Σ_ij φ·2π r_i  (== 2π·Σ_q Σ H_q exactly)
  claim(t)    ∫ Σ_i φ u_z 2π r_i dz-face  — the sampler's macro face-flux口径
  aniso       outlet column's per-slot H_q / (w_q·r·φ)  — 1.0 everywhere means
              the column carries NO drift (the drift was erased at that face)

Usage
-----
    PYTHONPATH=<repo>/src python scripts/probe/ax_scalar_tracer_flush_probe.py
    ... ax_scalar_tracer_flush_probe.py --steps 8000 --u-in 0.02 --nz 41
"""
from __future__ import annotations

import argparse

import numpy as np
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

TRACER = "T"


def _init(arch: str):
    try:
        ti.init(arch=getattr(ti, arch), default_fp=ti.f32,
                advanced_optimization=False, offline_cache=True)
    except Exception:
        ti.init(arch=getattr(ti, arch), default_fp=ti.f32,
                advanced_optimization=False)


def build(nr, nz, nu, u_in, flow_out, mode, d_lu,
          inlet_c=None):
    """Directed-duct ax solver with one passive transported tracer."""
    out_face = {"outlet": BC_FLOW.outlet,
                "outlet_pressure": BC_FLOW.outlet_pressure,
                "wall": BC_FLOW.wall}[flow_out]
    s = LBM2DAxialSolver(Lx=float(nr), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
                         isChemical=True, streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 0
    s.set_viscosity(nu)
    s.set_specie(TRACER, False, 28.0)
    s.set_inert_specie(TRACER)
    s.set_specie_diff(TRACER, d_lu)                       # concentration form
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.inlet, out_face]
    s.set_BCs(s.bc)
    s.set_v_BC_value(2, [0.0, u_in, 0.0])
    s.set_rho_BC_value(2, 1.0)
    s.set_rho_BC_value(3, 1.0)
    for face in range(4):
        s.set_specie_BC(TRACER, face, BC.zeroGradient)    # production setting
    if inlet_c is not None:
        # Clean carrier: the inlet prescribes the tracer value, so the only way
        # the initial uniform blob can leave is by being CARRIED out.
        s.set_specie_BC(TRACER, 2, BC.fixedValue)
        s.set_specie_BC_value(TRACER, 2, float(inlet_c))
    # 透明开口面闭合现在是标准路径（2026-11-15 折入）：这个探针曾经的
    # `--open-z-scalar` A/B 已经不存在了，所以标志删除而不是留成 no-op。
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.flow.init_flow_strict()
    s.set_time_lattice(1.0)
    blob = np.ones((s.nr, s.nz))
    s.init_specie(TRACER, blob)
    # `set_scalar_stream_mode(mode)` used to be called here.  The scalar
    # stream-mode zoo was removed: the per-link exchange closure (former
    # mode 20) is now the only behaviour and the setter raises
    # ValueError("unsupported AX scalar stream mode: ...").  Left in, this
    # probe died at build() on every call — it was silently broken on HEAD
    # and nobody noticed, because it is a `python`-run script with no pytest
    # coverage (same family as the __main__-only ax tests).  `mode` is kept in
    # the signature for call-site compatibility and is now ignored.
    s.init_simulation()
    return s


def read(s):
    """Inventory + claimed face fluxes + outlet-column anisotropy."""
    r = s.r_field.to_numpy()                       # (nr,)
    H = np.stack([s.sp_g_comp[0][q].to_numpy() for q in range(5)])   # (5,nr,nz)
    phi = H.sum(axis=0) / r[:, None]               # authoritative macro
    w5 = s.w5.to_numpy()
    uz = s.v_raw.to_numpy()[:, :, 1]
    I = float(2.0 * np.pi * H.sum())
    # sampler口径: flux = Σ_i c_i (n̂·u) 2π r_i dx  (dz = dx = 1)
    claim_out = float((2.0 * np.pi * r * phi[:, -1] * uz[:, -1]).sum())
    claim_in = float((2.0 * np.pi * r * phi[:, 0] * uz[:, 0]).sum())
    # per-slot anisotropy of three axial columns (isotropic equilibrium == 1.0)
    # H[:, q, col]: populations are STORED on the volumetric H = r·g scale, so
    # the isotropic reference is w5[q]·r·phi (r broadcast along q).
    iso = {}
    for lbl, col in (("inlet", 0), ("mid", H.shape[2] // 2), ("outlet", -1)):
        den = w5[:, None] * (r[:, None] * phi)[:, col][None, :]
        iso[lbl] = H[:, :, col] / (den + 1e-300)
    uz_mean_out = float((2.0 * np.pi * r * uz[:, -1]).sum()
                        / (2.0 * np.pi * r).sum())
    # ── outlet-column budget (the two terms that must cancel) ──
    # A: mass leaving this step = the +z population of the last column that
    #    streams out of range and is dropped (post-collision; start-of-step
    #    value is the pre-collision proxy, and its collision sum is below).
    drop_proxy = float(2.0 * np.pi * H[2, :, -1].sum())
    # B: mass the next collision CREATES at that column because its equilibrium
    #    is built from the mirrored S, not from the cell's own recovered phi.
    #    dSum = omega * r * (S_mirror - phi_own) per cell.
    sp_S_out = s.sp_S[0].to_numpy()[:, -1]
    tau = 3.0 * float(s.sp__D[0]) * s.dt / s.dx ** 2 + 0.5
    omega = 1.0 / max(tau, 1e-12)
    create = float(2.0 * np.pi * omega * (r * (sp_S_out - phi[:, -1])).sum())
    # per-column means at the faces and one interior neighbour of each — the
    # only way to tell "the BC imports too much" from "the flow is divergent".
    prof = {lbl: (float(phi[:, col].mean()), float(uz[:, col].mean()))
            for lbl, col in (("c0", 0), ("c1", 1), ("cn2", -2), ("cn1", -1))}
    # per-column inventory (2π-weighted) — differencing these between samples
    # localises WHERE mass is created/destroyed (an interior column at steady
    # state can only change by the flux its neighbours hand it).
    colM = 2.0 * np.pi * (r[:, None] * phi).sum(axis=0)
    # C: the REALISED net outflux through the outer face = what the +z slot
    #    carries out minus what the rebuilt −z slot imports.  Compare with
    #    claim_out / claim_up: the difference is the arriving population's
    #    non-equilibrium (density-gradient) content, (phi_nb - phi_own)/6.
    enters = float(2.0 * np.pi * H[4, :, -1].sum())
    claim_up = float((2.0 * np.pi * r * phi[:, -2] * uz[:, -2]).sum())
    return (I, claim_out, claim_in, iso, uz_mean_out,
            dict(drop_H2=drop_proxy, collide_create=create,
                 enters_H4=enters, net_pops=drop_proxy - enters,
                 claim_up=claim_up,
                 phi_out=float(phi[:, -1].mean()), phi_mid=float(phi[:, H.shape[2] // 2].mean()),
                 S_out=float(sp_S_out.mean()), prof=prof, colM=colM))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="cpu")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--every", type=int, default=500)
    ap.add_argument("--nr", type=int, default=13)
    ap.add_argument("--nz", type=int, default=41)
    ap.add_argument("--nu", type=float, default=0.03)
    ap.add_argument("--u-in", type=float, default=0.02)
    ap.add_argument("--flow-out", default="outlet", choices=["outlet", "outlet_pressure", "wall"])
    ap.add_argument("--mode", type=int, default=20)
    ap.add_argument("--d-lu", type=float, default=0.01)
    ap.add_argument("--inlet-c", type=float, default=None,
                    help="fixedValue tracer concentration at the inlet (clean"
                         " carrier = 0.0); default keeps production zeroGradient")
    ap.add_argument("--print-every", type=int, default=None,
                    help="print only every N-th read (reads still happen every"
                         " --every steps, so --every 1 --print-every 200 gives an"
                         " exact per-step integral of the face fluxes)")
    a = ap.parse_args()
    a.print_every = a.print_every or a.every

    _init(a.arch)
    s = build(a.nr, a.nz, a.nu, a.u_in, a.flow_out, a.mode, a.d_lu,
              inlet_c=a.inlet_c)
    I0, *_ = read(s)
    print(f"# ax passive-tracer flush: nr={a.nr} nz={a.nz} nu={a.nu}"
          f" u_in={a.u_in} flow[3]={a.flow_out} mode={a.mode} d_lu={a.d_lu}"
          f" inlet_c={a.inlet_c}")
    print(f"# I0 = {I0:.6e}  (tracer = uniform phi=1 over {a.nr}x{a.nz} cells)")
    print(f"# expected flush (carrier-clean inlet): tau_res ~ nz/<uz>"
          f" = {a.nz / max(a.u_in, 1e-30):.0f} steps")
    hdr = (f"{'step':>6} {'I/I0':>8} {'dI/dt_meas':>12} {'claim_out':>12}"
           f" {'claim_in':>12} {'ratio':>8} {'<uz>_out':>10}"
           f"  aniso(q=2 +z) inlet/mid/outlet"
           f"  drop_H2  collide_create  phi_out/phi_mid  S_out")
    print(hdr)
    prev_I, prev_t, prev_colM = I0, 0.0, None
    cum_out = cum_in = cum_pops = cum_up = 0.0
    for k in range(1, a.steps + 1):
        s.step()
        if k % a.every:
            continue
        I, claim_out, claim_in, iso, uz_mean, bud = read(s)
        dt = k - prev_t
        cum_out += claim_out * dt
        cum_in += claim_in * dt
        cum_pops += bud["net_pops"] * dt
        cum_up += bud["claim_up"] * dt
        drain = -(I - prev_I) / dt                 # mass per step leaving
        ratio = drain / claim_out if abs(claim_out) > 1e-30 else float("nan")
        if k % a.print_every == 0:
            print(f"{k:6d} {I/I0:8.4f} {drain:12.4e} {claim_out:12.4e}"
                  f" {claim_in:12.4e} {ratio:8.3f}"
                  f" {uz_mean:10.4e}  "
                  f"{iso['inlet'][2].mean():6.3f}/{iso['mid'][2].mean():6.3f}"
                  f"/{iso['outlet'][2].mean():6.3f}"
                  f"  {bud['drop_H2']:10.3e} {bud['collide_create']:11.3e}"
                  f"  {bud['phi_out']:.5f}/{bud['phi_mid']:.5f}  {bud['S_out']:.5f}")
            p = bud["prof"]
            print(f"        phi/u by column: c0 {p['c0'][0]:.4f}/{p['c0'][1]:.2e}"
                  f"  c1 {p['c1'][0]:.4f}/{p['c1'][1]:.2e}"
                  f"  cn-2 {p['cn2'][0]:.4f}/{p['cn2'][1]:.2e}"
                  f"  cn-1 {p['cn1'][0]:.4f}/{p['cn1'][1]:.2e}")
            # dM_j/dt at selected columns: a source-free interior can only change by
            # what its neighbours hand it, so a NEGATIVE spike at cn-1 = the outlet
            # face destroys mass, a POSITIVE one at c0/c1 = the inlet face creates it.
            colM = bud["colM"]
            if prev_colM is not None:
                rate = (colM - prev_colM) / dt
                nz = colM.size
                pick = [0, 1, 2, nz // 4, nz // 2, nz - 3, nz - 2, nz - 1]
                print("        dM/dt " + " ".join(
                    f"c{j:+d} {rate[j]:+.3f}" for j in pick))
            prev_colM = colM
        prev_I, prev_t = I, k
    loss = I0 - prev_I
    net = cum_out - cum_in
    print(f"# CUMULATIVE  loss={loss:.6e}  ∫claim_out={cum_out:.6e}"
          f"  ∫claim_in={cum_in:.6e}  net_claim={net:.6e}"
          f"  loss/net_claim={loss / net if abs(net) > 1e-30 else float('nan'):.4f}")
    pops = cum_pops - cum_in
    print(f"#   ∫net_pops(out face)={cum_pops:.6e}"
          f"  loss/(∫net_pops-∫claim_in)={loss / pops if abs(pops) > 1e-30 else float('nan'):.4f}"
          f"  ∫claim_up={cum_up:.6e}  loss/(∫claim_up-∫claim_in)="
          f"{loss / (cum_up - cum_in) if abs(cum_up - cum_in) > 1e-30 else float('nan'):.4f}")


if __name__ == "__main__":
    main()
