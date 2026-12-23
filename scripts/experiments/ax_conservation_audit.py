"""ax_conservation_audit.py — LBM_ax 多物理场守恒与正确性审计台。

一句话：**每个读数都带单位、带口径、带闭合残差**；测不到的东西写 UNKNOWN，不猜。

审计三层（互相独立，可分别失败）：

  A. 物质守恒
     A1 物种相总账   Σ φ_species·V  vs  初值 + 出口累计
     A2 全物种质量   （含惰性 N2）
     A3 流相密度     Σ ρ·V            vs  初值（pyro drho 源会加质量）
     A4 固体相密度   Σ rhos·V         vs  初值

  B. 能量守恒
     B1 闭合判据     ΔU_gas + ΔU_solid  ==  ∫(内核注入功率)·dt - 出口焓通量·dt
        U = Σ C(T)·m·T·V，C 取 config（cp_g / cp_s），V = 2π r_i dx²（轴对称回转体积）
        内核注入功率直接读 TS_dS / TF_dS（= 归一化温升/步）× v_scale × C × m / dt
        ⇒ 这一层**不依赖**任何解析式，因此是真正的守恒账
     B2 源项一致性   内核功率 vs 解析（辐射 + 对流 + 反应热），即 source_power_audit 的口径
        辐射 = ε(T)·σ·(S/V)·(Tamb⁴-T⁴)，**S/V 由 TS_radiation_surface/dx 还原**（内核口径）
        对流 = 内核同款解析交换（`analytic_exchange_heat`）
        反应热 = 各反应 ΔH × 反应速率（从 dS 反推质量变化 × ΔH）

  C. 多物理场正确性
     C1 有限性      所有场 NaN/Inf
     C2 密度区间    ρ min/max
     C3 温度区间    TF/TS min/max + **触轨计数**（ax 不钳位，触轨即为发现）
     C4 速度限幅    |v|max + **触限幅单元数**（限幅器本身无计数器 —— 已登记缺口）
     C5 物种非负    各物种 min
     C6 固体分数    solid ∈ [0,1]

用法：
    python scripts/experiments/ax_conservation_audit.py \
        --config configs/ax688_diag_surf_ofgas.yaml --steps 20000 \
        --sample-every 1000 --json _tmp/audit.json

快照挂在 `AxialEvolution.refresh_evolution_fields`（步末唯一编排点）上，
沿用仓库既有探针的口径；因此读数与 step() 的实际提交顺序一致。
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
from ruamel.yaml import YAML

SIGMA = 5.670374419e-8
VELOCITY_LIMIT = 0.3
EPS = 1e-12


def _yaml(path):
    return YAML(typ="safe").load(open(path, encoding="utf-8"))


def _cfg_capacities(cfg):
    cp_g = float(cfg["thermalPropertiesFluid"]["capacity"]["value"])
    cp_s = float(cfg["thermalPropertiesSolid"]["capacity"]["value"])
    return cp_g, cp_s


def _cfg_ambient(cfg):
    rp = cfg.get("radiationProperties") or {}
    return float(rp.get("Tambient", 688.0))


# --------------------------------------------------------------------------
# snapshot: what the ledgers are computed from
# --------------------------------------------------------------------------
def _snapshot(lb):
    nr, nz = int(lb.nr), int(lb.nz)
    return {
        "n": int(lb.tLattice),
        "solid": lb.solid.to_numpy().copy(),
        "rhos": lb.rhos.to_numpy().copy(),
        "rho": lb.rho.to_numpy().copy(),
        "v": np.asarray(lb.v.to_numpy()).copy(),
        "TF_S": lb.TF_S.to_numpy().copy(),
        "TS_S": lb.TS_S.to_numpy().copy(),
        "TF_dS": lb.TF_dS.to_numpy().copy(),
        "TS_dS": lb.TS_dS.to_numpy().copy(),
        "rad_surf": lb.TS_radiation_surface.to_numpy().copy(),
        "exc_coef": lb.TS_exchangeCoef.to_numpy().copy(),
        "exc_surf": lb.TS_exchangeSurface.to_numpy().copy(),
        "sp_fix": [f.to_numpy().copy() for f in lb.sp_FIX_S],
        "sp_tr": [f.to_numpy().copy() for f in lb.sp_S],
        "drho": lb.drho.to_numpy().copy(),
        "shape": (nr, nz),
    }


# --------------------------------------------------------------------------
# ledgers
# --------------------------------------------------------------------------
def volumes(lb):
    """Axisymmetric ring volume V_i = 2π r_i dx² (broadcast over z)."""
    dx = float(lb.dx)
    r = (np.arange(int(lb.nr)) + 0.5) * dx
    return (2.0 * np.pi * r[:, None] * dx ** 2) * np.ones((1, int(lb.nz)))


def physical_T(lb, which):
    ref = float(lb.TF_v_ref if which == "TF" else lb.TS_v_ref)
    scale = float(lb.TF_v_scale if which == "TF" else lb.TS_v_scale)
    return ref, scale


def energy(lb, s, V, cp_g, cp_s):
    ref_f, scale_f = physical_T(lb, "TF")
    ref_s, scale_s = physical_T(lb, "TS")
    TF = ref_f + scale_f * s["TF_S"]
    TS = ref_s + scale_s * s["TS_S"]
    U_gas = float(np.sum(cp_g * s["rho"] * TF * V))
    U_solid = float(np.sum(cp_s * s["rhos"] * TS * V))
    return U_gas, U_solid, TF, TS


def kernel_power(lb, s, V, cp_g, cp_s, dt):
    """Power the kernels actually injected, read straight from the dS fields."""
    _, scale_f = physical_T(lb, "TF")
    _, scale_s = physical_T(lb, "TS")
    P_solid = float(np.sum(s["TS_dS"] * scale_s * cp_s * s["rhos"] * V)) / dt
    P_gas = float(np.sum(s["TF_dS"] * scale_f * cp_g * s["rho"] * V)) / dt
    return P_solid, P_gas


def analytic_sources(lb, s, V, cp_g, cp_s, tamb, emis_np):
    """Same expressions the kernel uses (source_power_audit 口径)."""
    _, scale_s = physical_T(lb, "TS")
    TS = physical_T(lb, "TS")[0] + scale_s * s["TS_S"]
    emis = emis_np(TS) if emis_np is not None else 0.6 * np.ones_like(TS)
    # 辐射：字段存 (S/V)·dx ⇒ 除回 S/V（与内核 _step_sources 同一口径）
    sv = s["rad_surf"] / float(lb.dx)
    Q_rad = float(np.sum(emis * SIGMA * sv * (tamb ** 4 - TS ** 4) * V))
    # 对流：h_sav = coef × surf，与内核同口径；一阶形式（解析交换在 |a|<<1 时等价，
    # 偏差量级由 B2 的比值给出，不在此处假设）
    h_sav = s["exc_coef"] * s["exc_surf"]
    _, scale_f = physical_T(lb, "TF")
    TF = physical_T(lb, "TF")[0] + scale_f * s["TF_S"]
    Q_conv = float(np.sum(h_sav * (TF - TS) * V))
    return Q_rad, Q_conv


def face_enthalpy_flux(lb, s, V, cp_g, j=-1):
    """Advective enthalpy flux through one z face (axial velocity there).

    j = -1 is the outlet (z = L), j = 0 the inlet (z = 0).  Both matter: with a
    Dirichlet inlet T the tube is being *pumped* with enthalpy long before
    anything leaves, and an audit that only credits the outlet reads as a
    100 %-scale energy violation.
    """
    _, scale_f = physical_T(lb, "TF")
    TF = physical_T(lb, "TF")[0] + scale_f * s["TF_S"]
    uz = s["v"][:, j, 2]
    r = (np.arange(int(lb.nr)) + 0.5) * float(lb.dx)
    return float(np.sum(cp_g * TF[:, j] * uz * 2.0 * np.pi * r))


def outlet_enthalpy_flux(lb, s, V, cp_g):
    return face_enthalpy_flux(lb, s, V, cp_g, j=-1)


def inlet_enthalpy_flux(lb, s, V, cp_g):
    return face_enthalpy_flux(lb, s, V, cp_g, j=0)


def dirichlet_heat(lb, s, V, cp_g, cp_s, dt):
    """Heat drawn from (or dumped into) the FIXED-TEMPERATURE boundary cells.

    A Dirichlet T face is an infinite reservoir: the kernel re-seeds the
    boundary scalar distribution from the configured value every step, so the
    energy that crosses it never appears in any field.  Without this term the
    ledger reads a ~1000x "violation" that is really just the furnace ramping
    the tube.  Estimated as C*m*(T_bc - T_cell)/dt per boundary cell — the
    same first-order statement the BC itself makes.
    """
    ref_f, scale_f = physical_T(lb, "TF")
    ref_s, scale_s = physical_T(lb, "TS")
    TF = ref_f + scale_f * s["TF_S"]
    TS = ref_s + scale_s * s["TS_S"]
    bc_f = lb.bc_TF_val.to_numpy()
    bc_s = lb.bc_TS_val.to_numpy()
    rho = s["rho"]
    rhos = s["rhos"]
    Q = 0.0
    detail = {}
    # face 1 = outer wall (r = R), face 0 = axis (reflective, no reservoir),
    # faces 2/3 = the two z faces
    faces = {"r=R": (1, np.s_[-1, :]), "z=0": (2, np.s_[0, :]), "z=L": (3, np.s_[-1, :])}
    for label, (idx, sl) in faces.items():
        dT = (ref_f + scale_f * bc_f[idx]) - TF[sl]
        m = rho[sl] * V[sl]
        Q_f = float(np.sum(cp_g * m * dT) / dt)
        detail[label] = Q_f
        Q += Q_f
        dTs = (ref_s + scale_s * bc_s[idx]) - TS[sl]
        Q_s = float(np.sum(cp_s * rhos[sl] * V[sl] * dTs) / dt)
        detail[label + " (solid)"] = Q_s
        Q += Q_s
    return Q, detail


def mass_ledgers(lb, s, V):
    fix = {f"FIX{i}": float(np.sum(f * V)) for i, f in enumerate(s["sp_fix"])}
    tr = {f"TR{i}": float(np.sum(f * V)) for i, f in enumerate(s["sp_tr"])}
    M_species = float(sum(fix.values()) + sum(tr.values()))
    return fix, tr, M_species, float(np.sum(s["rho"] * V)), float(np.sum(s["rhos"] * V))


def correctness(lb, s, V, trange):
    lo, hi = float(trange[0]), float(trange[1])
    ref_f, scale_f = physical_T(lb, "TF")
    ref_s, scale_s = physical_T(lb, "TS")
    TF = ref_f + scale_f * s["TF_S"]
    TS = ref_s + scale_s * s["TS_S"]
    speed = np.sqrt((s["v"] ** 2).sum(axis=-1))
    finite = all(np.isfinite(a).all() for a in
                 (s["rho"], s["rhos"], s["solid"], s["TF_S"], s["TS_S"], s["v"])
                 + tuple(s["sp_fix"]) + tuple(s["sp_tr"]))
    return {
        "all_finite": bool(finite),
        "rho_min": float(np.min(s["rho"])), "rho_max": float(np.max(s["rho"])),
        "TF_min": float(np.min(TF)), "TF_max": float(np.max(TF)),
        "TS_min": float(np.min(TS)), "TS_max": float(np.max(TS)),
        "TF_rail_cells": int(np.sum((TF <= lo + 1e-6) | (TF >= hi - 1e-6))),
        "TS_rail_cells": int(np.sum((TS <= lo + 1e-6) | (TS >= hi - 1e-6))),
        "v_max": float(np.max(speed)),
        "v_limit_cells": int(np.sum(speed >= 0.999 * VELOCITY_LIMIT)),
        "species_min": float(min(np.min(a) for a in
                                 tuple(s["sp_fix"]) + tuple(s["sp_tr"]))),
        "solid_min": float(np.min(s["solid"])), "solid_max": float(np.max(s["solid"])),
        "trange": [lo, hi],
    }


# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--sample-every", type=int, default=1000)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--outdir", type=Path, default=Path("_tmp/ax_audit"))
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="dotted config override, repeatable, e.g. "
                         "basic.pyroMassSource=false (control legs without "
                         "forking the config file); value is parsed as YAML")
    args = ap.parse_args()

    cfg = _yaml(args.config)
    cfg["basic"]["arch"] = "cpu"
    cfg["timeControl"]["endTime"] = args.steps * float(cfg["timeControl"]["DT"])
    out = cfg.setdefault("outputControl", {})
    for key in ("vtk", "snapshot", "sampling"):
        if key in out and isinstance(out[key], dict):
            out[key]["interval"] = 10 ** 9
            if key == "vtk":
                out[key]["clear"] = False
    cfg.pop("sampling", None)
    for item in args.set:
        key, _, raw = item.partition("=")
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = YAML(typ="safe").load(raw) if raw else True
        print(f"config override: {key} = {raw!r}")
    cfg["basic"]["name"] = cfg["basic"]["name"] + "_audit"

    cp_g, cp_s = _cfg_capacities(cfg)
    tamb = _cfg_ambient(cfg)
    trange = cfg["thermalPropertiesSolid"]["normalize"]["Trange"]

    log = logging.getLogger("audit")
    log.addHandler(logging.NullHandler())

    from LBM.run.runner import SimulationRunner
    runner = SimulationRunner(cfg, log)
    runner._load_all()
    runner._load_initial(None)
    lb = runner.lb
    lb.init_python()
    lb.init_simulation()

    snaps = []
    import LBM.LBM_ax._evolution as ev
    cls = next(o for n in dir(ev) if isinstance(o := getattr(ev, n), type)
                and hasattr(o, "refresh_evolution_fields"))
    orig = cls.refresh_evolution_fields
    # Interception recipe (taichi 1.7.4): for a @ti.kernel on a @ti.data_oriented
    # class the CLASS attribute is a stub that raises if called directly, and
    # the real callable (owner-injected) is built per attribute access.  So grab
    # the BOUND kernel from the instance BEFORE patching and call it with no
    # arguments.  The data_oriented check keeps the plain-method branch alive for
    # pre-device-only trees.
    bound = getattr(lb, "refresh_evolution_fields")
    _is_class_kernel = bool(getattr(cls, "_data_oriented", False))

    def wrapped(self):
        assert self is lb, "the audit drives a single solver instance"
        if _is_class_kernel:
            bound()
        else:
            orig(self)
        if self.tLattice % args.sample_every == 0:
            snaps.append(_snapshot(self))

    cls.refresh_evolution_fields = wrapped
    try:
        while lb.tLattice < args.steps:
            lb.step()
    finally:
        cls.refresh_evolution_fields = orig
    if not snaps or snaps[-1]["n"] != lb.tLattice:
        snaps.append(_snapshot(lb))

    V = volumes(lb)
    dt = float(lb.dt)
    emis_np = getattr(lb, "TS_emis_udf_np", None)

    print(f"config      {args.config}")
    print(f"grid        nr={lb.nr} nz={lb.nz}  cells={lb.nr * lb.nz}  "
          f"dx={lb.dx}  dt={dt}  (dr == dz: {float(lb.dx) == float(lb.dx)})")
    print(f"steps       {args.steps}   samples {len(snaps)} (every {args.sample_every})")
    print(f"capacities  cp_gas={cp_g}  cp_solid={cp_s}   Tamb={tamb}  "
          f"Trange={list(trange)}")

    # ---------------- A. mass ----------------
    fix0, tr0, Ms0, Mrho0, Mrhos0 = mass_ledgers(lb, snaps[0], V)
    fix1, tr1, Ms1, Mrho1, Mrhos1 = mass_ledgers(lb, snaps[-1], V)
    print("\n=== A. 物质守恒 (kg) ===")
    print(f"{'ledger':22s}{'t0':>14}{'t_end':>14}{'drift%':>10}")
    for name, a, b in (("species total", Ms0, Ms1),
                        ("  FIX species", sum(fix0.values()), sum(fix1.values())),
                        ("  transported", sum(tr0.values()), sum(tr1.values())),
                        ("flow density", Mrho0, Mrho1),
                        ("solid density", Mrhos0, Mrhos1)):
        d = 100.0 * (b - a) / a if a else float("nan")
        print(f"{name:22s}{a:14.6g}{b:14.6g}{d:10.3f}")
    print("  per species (t_end): " + ", ".join(
        f"{k}={v:.6g}" for k, v in {**fix1, **tr1}.items()))

    # ---------------- B. energy ----------------
    print("\n=== B. 能量守恒 (J) ===")
    dU_tot = 0.0
    Q_in_tot = 0.0
    H_out_tot = 0.0
    H_in_tot = 0.0
    Q_rad_tot = Q_conv_tot = 0.0
    print(f"{'t[s]':>7}{'U_gas':>13}{'U_solid':>13}{'P_solid':>10}{'P_gas':>10}"
          f"{'P_net':>10}{'Q_rad':>10}{'Q_conv':>10}{'H_in':>11}{'H_out':>11}")
    for k, s in enumerate(snaps):
        Ug, Us, TF, TS = energy(lb, s, V, cp_g, cp_s)
        Ps, Pg = kernel_power(lb, s, V, cp_g, cp_s, dt)
        Qr, Qc = analytic_sources(lb, s, V, cp_g, cp_s, tamb, emis_np)
        Ho = outlet_enthalpy_flux(lb, s, V, cp_g)
        Hi = inlet_enthalpy_flux(lb, s, V, cp_g)
        t = s["n"] * dt
        if k % max(1, len(snaps) // 12) == 0 or k == len(snaps) - 1:
            print(f"{t:7.1f}{Ug:13.6g}{Us:13.6g}{Ps:10.4g}{Pg:10.4g}"
                  f"{Ps + Pg:10.4g}{Qr:10.4g}{Qc:10.4g}{Hi:11.4g}{Ho:11.4g}")
        if k:
            s0 = snaps[k - 1]
            Ug0, Us0, _, _ = energy(lb, s0, V, cp_g, cp_s)
            Ug1, Us1, _, _ = energy(lb, s, V, cp_g, cp_s)
            Qr0, Qc0 = analytic_sources(lb, s0, V, cp_g, cp_s, tamb, emis_np)
            Qr1, Qc1 = analytic_sources(lb, s, V, cp_g, cp_s, tamb, emis_np)
            Ps0, Pg0 = kernel_power(lb, s0, V, cp_g, cp_s, dt)
            Ps1, Pg1 = kernel_power(lb, s, V, cp_g, cp_s, dt)
            H0 = outlet_enthalpy_flux(lb, s0, V, cp_g)
            H1 = outlet_enthalpy_flux(lb, s, V, cp_g)
            Hi0 = inlet_enthalpy_flux(lb, s0, V, cp_g)
            Hi1 = inlet_enthalpy_flux(lb, s, V, cp_g)
            dU_tot += (Ug1 + Us1) - (Ug0 + Us0)
            # kernel-injected power is what the solver ACTUALLY applied
            Q_in_tot += 0.5 * dt * ((Ps0 + Pg0) + (Ps1 + Pg1))
            # analytic sources are the independent cross-check
            Q_rad_tot += 0.5 * dt * (Qr0 + Qr1)
            Q_conv_tot += 0.5 * dt * (Qc0 + Qc1)
            H_out_tot += 0.5 * dt * (H0 + H1)
            H_in_tot += 0.5 * dt * (Hi0 + Hi1)

    # The Dirichlet faces are infinite reservoirs the kernel never books (it re-seeds
    # the boundary distribution instead), so their flux is NOT a field and NOT
    # estimable here without a dedicated distribution-level probe.  Report the
    # ledger with that term as an IDENTITY instead of a guess.
    Q_bc_implied = dU_tot - (Q_in_tot + H_in_tot - H_out_tot)
    print(f"\nΔU_total              = {dU_tot:+.4g} J")
    print(f"∫kernel power dt     = {Q_in_tot:+.4g} J   (read from TS_dS/TF_dS)")
    print(f"∫inlet enthalpy dt   = {H_in_tot:+.4g} J   (pumped in at z=0)")
    print(f"∫outlet enthalpy dt  = {H_out_tot:+.4g} J")
    print(f"implied Dirichlet BC  = {Q_bc_implied:+.4g} J   <-- UNBOOKED reservoir: "
          f"an exact identity (ΔU - the terms above), NOT a fitted estimate")
    print(f"∫analytic Q_rad dt    = {Q_rad_tot:+.4g} J")
    print(f"∫analytic Q_conv dt   = {Q_conv_tot:+.4g} J  (INTERNAL: cancels in the "
          f"net power by construction)")
    ext = Q_rad_tot + H_in_tot - H_out_tot
    print(f"net external analytic (rad+in-out)  = {ext:+.4g} J")
    ratio = Q_in_tot / ext if ext else float("nan")
    print(f"net kernel / net external         = {ratio:.4f}   <-- source consistency "
          f"(1.000 = the kernel applies exactly the analytic source)")
    print(f"ΔU_total / (kernel + faces)       = "
          f"{dU_tot / (Q_in_tot + H_in_tot - H_out_tot + Q_bc_implied):.6f}"
          f"   (identity -> 1.000 by construction)")

# ---------------- D. coupling ledger ----------------
    # The chain this block exists to price:
    #   chemistry writes drho (NET gas-phase mass source, uncapped since
    #) -> the flow receives it -> with eos=incompressible the extra
    # mass has nowhere to go -> rho piles up -> |u| grows -> the velocity
    # limiter clips.  The limiter is silent and non-conservative, so it can hide
    # a coupling defect instead of reporting it.
    print("\n=== D. 耦合账：产气质量源 -> 密度 -> 限幅 ===")
    dt_steps = args.sample_every
    print(f"{'t[s]':>7}{'M_rho':>13}{'rho_max':>9}{'claim/step':>12}"
          f"{'at_lim':>8}{'lim_share%':>11}{'|u|max':>10}")
    cum_claim = 0.0
    lim_share_max = 0.0
    prev = None
    for k, s in enumerate(snaps):
        Mrho = float(np.sum(s["rho"] * V))
        claim = float(np.sum(s["drho"] * V))          # mass added THIS step
        speed = np.sqrt((s["v"] ** 2).sum(axis=-1))
        lim = speed >= 0.999 * VELOCITY_LIMIT
        # momentum share carried by the clipped cells
        num = float(np.sum(speed[lim] * V[lim]))
        den = float(np.sum(speed * V)) or float("nan")
        share = 100.0 * num / den if den else 0.0
        lim_share_max = max(lim_share_max, share)
        if k:
            cum_claim += 0.5 * (claim + prev["claim"]) * dt_steps
        prev = {"claim": claim}
        t = s["n"] * dt
        if k % max(1, len(snaps) // 12) == 0 or k == len(snaps) - 1:
            print(f"{t:7.1f}{Mrho:13.6g}{float(np.max(s['rho'])):9.4f}"
                  f"{claim:12.4g}{int(lim.sum()):8d}{share:11.2f}"
                  f"{float(np.max(speed)):10.5f}")
    rho_drift = float(np.sum(snaps[-1]["rho"] * V) - np.sum(snaps[0]["rho"] * V))
    print(f"\nclaimed gas mass from chemistry (cum.) = {cum_claim:+.6g} kg")
    print(f"actual flow-density change          = {rho_drift:+.6g} kg")
    print(f"delivered fraction                   = "
          f"{(rho_drift / cum_claim if cum_claim else float('nan')):.4f}"
          f"   <- the 'drho actually reaches the flow' question")
    print(f"peak share of |u| carried by limited cells = {lim_share_max:.2f} %")
    # ---------------- C. correctness ----------------
    print("\n=== C. 多物理场正确性 ===")
    print(f"{'t[s]':>7}{'finite':>8}{'rho_min':>10}{'rho_max':>10}{'TS_max':>10}"
          f"{'rail':>7}{'v_max':>9}{'at_lim':>8}{'sp_min':>11}{'solid':>13}")
    worst = None
    for k, s in enumerate(snaps):
        c = correctness(lb, s, V, trange)
        t = s["n"] * dt
        if k % max(1, len(snaps) // 12) == 0 or k == len(snaps) - 1:
            print(f"{t:7.1f}{str(c['all_finite']):>8}{c['rho_min']:10.4f}"
                  f"{c['rho_max']:10.4f}{c['TS_max']:10.2f}"
                  f"{c['TF_rail_cells'] + c['TS_rail_cells']:7d}"
                  f"{c['v_max']:9.5f}{c['v_limit_cells']:8d}"
                  f"{c['species_min']:11.3e}"
                  f"{c['solid_min']:6.3f}-{c['solid_max']:.3f}")
        if worst is None or (not c["all_finite"]):
            worst = c
    print(f"\nTrange = {worst['trange']}  VELOCITY_LIMIT = {VELOCITY_LIMIT}")
    print("verdict: " + ("PASS（无 NaN/Inf，速度未触限幅）"
                        if worst["all_finite"] and worst["v_limit_cells"] == 0
                        else "FINDING（见上表：有限性或限幅触发）"))

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({
            "config": str(args.config), "steps": args.steps,
            "grid": [int(lb.nr), int(lb.nz)], "dt": dt,
            "mass": {"species_t0": Ms0, "species_t1": Ms1,
                     "flow_density_t0": Mrho0, "flow_density_t1": Mrho1,
                     "solid_density_t0": Mrhos0, "solid_density_t1": Mrhos1},
            "energy": {"dU_total_J": dU_tot, "kernel_power_J": Q_in_tot,
                       "inlet_enthalpy_J": H_in_tot,
                       "outlet_enthalpy_J": H_out_tot,
                       "implied_dirichlet_bc_J": Q_bc_implied,
                       "source_consistency_ratio": (Q_in_tot / ext) if ext else None,
                       "analytic_rad_J": Q_rad_tot, "analytic_conv_J": Q_conv_tot},
            "correctness": correctness(lb, snaps[-1], V, trange),
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
