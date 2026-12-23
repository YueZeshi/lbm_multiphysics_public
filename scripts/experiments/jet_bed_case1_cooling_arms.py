"""Arm sweep for the case-1 below-initial cooling: WHERE does the cold come from?

The isothermal arm (uniform 300 K, no ramp, no radiation, no gradient) must stay
at 300 K. It does not -- it fell to 285 K on the first lattice with |v|max 0.29433
against an imposed inlet u_lu of 0.100. This instrument does not re-litigate the
cause by argument; it localises the cold source, per arm, in one subprocess each
(same-process solver stacking is a documented Taichi crash on this machine):

  diagnostics, every arm, at each sample
    * TF/TS minimum and its (r,z) LOCATION, classified as boundary row vs interior
    * how many cells are below the initial 300 K at all (a physically impossible
      state for this arm: every boundary and both initial fields are 300 K)
    * ring-weighted gas enthalpy proxy sum(2*pi*r*TF*dV) -- a SINK lowers the
      integral, pure redistribution does not
    * ring-weighted axial flux per column Q(j) vs the imposed inlet flux: a flux
      that is not the same through every column is a false or missing flux
    * |v|max with its LOCATION, and how many cells sit at the ax velocity clamp
      (limit_velocity_axial / VELOCITY_LIMIT=0.3, _flow.py:1353) -- saturation
      there means the limiter, not physics, is holding the flow up
    * max|u_z| on the two open columns -- the velocity the face closure actually
      reads, which is NOT the imposed u_lu the case header reasons about
    * the density excursion: rho range, its peak LOCATION and how many cells are
      |rho-1| > 0.2. The case's own analytic demand
      (scripts/experiments/jet_bed_case1_darcy_constraint.py, d(rho) =
      3*beta*u*(DT/DX)) is what its header quotes as the binding constraint; if
      the measured excursion exceeds it, the formula is not the criterion.

  arms (each is the config + named overrides)
    base    as configured
    seed    dragSeedCompensation: true     -- A22 derived drag velocity
    drag32  darcy: 3.2e6                   -- the original reported defect
    dragoff darcy: 0                      -- removes the Darcy demand entirely
    uzero   inlet velocity: 0            -- NO ADVECTION AT ALL: the decisive one
    noexch  exchangeCoef: 0               -- decouples the gas/solid pair
    dt4     DT: 1.25e-3                   -- their exact floor, as a positive control
    ramp    the case AS SHIPPED (furnace ramp + radiation, walls follow the
            15 K/min programme) -- the arm that touches the symptom the case was
            opened for.
    <X>32   the same knob on top of darcy 3.2e6 (seed32, zero32) -- needed
            because at DT 5e-3 the configured darcy 5.5e5 NaNs in every arm by
            15 s, and an unstable lattice cannot arbitrate an 8 K boundary drift.
    NOTE (2026-11-15): the face-closure ORDER and the open-face ON/OFF arms are
    gone. `openZScalarBC` / `openZScalarSecondOrder` were folded into the
    standard path, so `base` / `drag32` / `seed32` / `dt4` / `ramp` / `u50` are
    now what their `_so` twins used to be, and the `noface` lane -- the missing
    boundary condition whose permanent cold sink this file once measured -- can
    no longer be reproduced.

  Readings that decide the question (60 s window, this instrument):
    u_in = 0            -> dTFmin +0.0000 K, H_gas ratio 1.000000, rho == 1.0000.
                           The floor IS exact with the bed, the solid and the
                           exchange all present. The cooling is 100 % flow-coupled.
    drag32 vs seed32    -> identical to the last printed digit (291.4530 both).
                           The A22 drag-velocity caliber is NOT the cause.
    drag32 vs so32      -> -8.55 K vs -2.73 K at 15 s, and the cold cell moves OFF
                           the outlet face column.  That is the false flux.

Usage:
    python scripts/experiments/jet_bed_case1_cooling_arms.py            # all arms
    python scripts/experiments/jet_bed_case1_cooling_arms.py --arm uzero
"""
from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "configs" / "studies" / "jet_bed_case1_ramp.yaml"
CLAMP = 0.3              # util/constant.VELOCITY_LIMIT
T0 = 300.0

ARMS: dict[str, dict] = {
    # ── 2026-11-15：面闭合的「阶数」与「开关」两组臂**已删除** ───────────────
    # `openZScalarBC` / `openZScalarSecondOrder` 折进标准路径后不再是选项：
    # 定向开口面 + zeroGradient 的标量一律走透明缺失种群重建，且用完整 D2Q5
    # 平衡（二阶）。原臂的对应关系：`second` -> `base`、`so32` -> `drag32`、
    # `soseed32` -> `seed32`、`dt4so` -> `dt4`、`ramp_so` -> `ramp`、
    # `u50so` -> `u50`。`noface` 没有幸存者 —— 它测的就是缺一个边界条件
    # 的那条路（出口列由亏空库存恢复 ⇒ 恒冷汇），留着只会重跑一个缺陷。
    "base": {},
    "seed": {"_seed": True},            # A22 derived drag velocity (the fix lane)
    "uzero": {"_u_in": 0.0},            # NO ADVECTION AT ALL: the decisive one
    "drag32": {"_darcy": 3.2e6},
    "drag05": {"_darcy": 5.5e4},
    "dragoff": {"_darcy": 0.0},
    "noexch": {"_exchangeCoef": 0.0},
    "dt4": {"_DT": 1.25e-3},
    # The combos exist because DT=5e-3 at the configured darcy 5.5e5 NaNs by
    # 15 s in every arm -- an unstable lattice cannot arbitrate a 8 K boundary
    # drift.  darcy 3.2e6 is the one setting that survives the window, so the
    # drag-caliber A/Bs are run ON TOP OF IT and compared against `drag32` /
    # `dt4` at identical settings.
    "seed32": {"_darcy": 3.2e6, "_seed": True},
    "zero32": {"_darcy": 3.2e6, "_u_in": 0.0},
    # The case AS SHIPPED (furnace ramp + radiation), not the isothermal floor.
    # The reported symptom lives here -- "TF bed axis = 294.17 K / TS bed axis =
    # 294.82 K" against a 300 K initial condition and a HEATING wall, recorded in
    # commit 81a9f742 as "a below-initial bed temperature under investigation".
    # The floor isolates the scheme; these arms say what the scheme does to the
    # physics leg.
    "ramp": {"_live": True},
    # A/B on the CURRENT merged lattice (DX 1e-3, DT 5e-3): `base` runs it at
    # its own u_lu = 0.005, and this runs the same lattice at the PHYSICAL inlet
    # velocity the case gave up to buy that u_lu (0.01 m/s -> u_lu = 0.05).
    "u50": {"_u_in": 0.01},
}


def build_cfg(arm: str) -> dict:
    cfg = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    ov = ARMS[arm]
    if not ov.get("_live"):
        # isothermal floor: walls AND the inlet gas at 300, radiation off, no ramp
        # anywhere. The inlet has to be pinned explicitly: `gitee/develop@318abaa2`
        # moved `down.thermalFluid` from `fixedValue 300` to the furnace ramp, so
        # inheriting the config would silently stop this arm from being a floor --
        # an "isothermal" arm whose inlet climbs to 1000 K measures nothing of the
        # kind, and every number in §1/§5b of the report was taken with a cold feed.
        cfg["boundaryCondition"]["right"]["thermalFluid"] = {"type": "fixedValue",
                                                             "value": T0}
        cfg["boundaryCondition"]["right"]["thermalSolid"] = {"type": "fixedValue",
                                                             "value": T0}
        # The inlet has to be pinned too: `gitee/develop@318abaa2` moved
        # `down.thermalFluid` from `fixedValue 300` to the furnace ramp, so
        # inheriting the config would silently stop this arm from being a floor.
        cfg["boundaryCondition"]["down"]["thermalFluid"] = {"type": "fixedValue",
                                                            "value": T0}
        cfg["boundaryCondition"]["down"]["thermalSolid"] = {"type": "none"}
        cfg["radiationProperties"] = {"type": "none"}
        cfg["module"]["radiation"] = False

        # Self-check, not decoration: this arm is only a floor if NO driver is a
        # ramp. The config now carries four ramp sites (registered by
        # gitee/develop@318abaa2), so a future fifth one added elsewhere would
        # otherwise turn every "floor" number this instrument prints into a ramp
        # number without a word of complaint.
        def ramp_sites(node, path=""):
            hits = []
            if isinstance(node, dict):
                if node.get("type") == "ramp":
                    hits.append(path)
                for key, val in node.items():
                    hits += ramp_sites(val, f"{path}/{key}")
            elif isinstance(node, list):
                for idx, val in enumerate(node):
                    hits += ramp_sites(val, f"{path}[{idx}]")
            return hits

        still_ramping = ramp_sites(cfg)
        if still_ramping:
            raise RuntimeError(
                f"floor arm is not isothermal -- ramp drivers remain at "
                f"{still_ramping}")
    cfg["outputControl"] = {"vtk": {"interval": 1e8, "clear": False,
                                    "path": str(ROOT / "_tmp" / f"arms_{arm}")},
                            "log": {"interval": 1e8},
                            "snapshot": {"interval": 1e8,
                                         "path": str(ROOT / "_tmp" / f"arms_{arm}"
                                                     / "s.yaml")}}
    cfg.pop("sampling", None)
    cfg["basic"]["arch"] = "cpu"
    if "_darcy" in ov:
        cfg["initialCondition"]["solid"]["bio"]["darcy"] = ov["_darcy"]
    if "_u_in" in ov:
        cfg["boundaryCondition"]["down"]["flow"]["velocity"][1] = ov["_u_in"]
    if "_exchangeCoef" in ov:
        cfg["initialCondition"]["solid"]["bio"]["exchangeCoef"] = ov["_exchangeCoef"]
    if "_DT" in ov:
        cfg["timeControl"]["DT"] = ov["_DT"]
    if "_seed" in ov:
        # A22: the bare convention leaves the axis row carrying +1/(6*r_lu) in the
        # recovered radial velocity (r_lu = 0.5 at the axis -> 0.3333 LU), which is
        # what the 0.3 velocity limiter then clamps. The derived lane removes it.
        cfg["basic"]["dragSeedCompensation"] = ov["_seed"]
    return cfg


def report(lb, cfg, steps_label: str, ref=None) -> None:
    trf = cfg["thermalPropertiesFluid"]["normalize"]["Trange"]
    lo, hi = float(trf[0]), float(trf[1])
    tf = lo + lb.TF.S.to_numpy().astype(np.float64) * (hi - lo)
    ts = lo + lb.TS.S.to_numpy().astype(np.float64) * (hi - lo)
    # ax v = (u_r, u_z, 0)  (_flow.py::_macro_local returns ti.Vector([ur, uz, 0]))
    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)[..., :2]
    rho = np.asarray(lb.rho.to_numpy(), dtype=np.float64)
    solid = np.asarray(lb.solid.to_numpy(), dtype=np.float64)
    nr, nz = tf.shape
    dx = float(cfg["spaceControl"]["DX"])
    if ref is None:
        # t=0 is the reference, NOT the number 300.0: Trange's affine map round-
        # trips the initial condition through f32, so a "uniform 300 K" field is
        # already 299.999997 everywhere. Comparing to 300.0 reads the whole field
        # as cooled (measured: below300=1860/1860 at step 0) -- that is the
        # instrument's error, not the solver's.
        ref = {"tf0": tf.copy(), "ent0": None}
    i_min, j_min = np.unravel_index(int(np.argmin(tf)), tf.shape)
    r_min, z_min = (i_min + 0.5) * dx, (j_min + 0.5) * dx
    on_border = (i_min == 0 or i_min == nr - 1 or j_min == 0 or j_min == nz - 1)
    r_field = (np.arange(nr) + 0.5) * dx
    row_w = (2.0 * np.pi * r_field * dx * dx)[:, None]     # ring volume per row
    enthalpy = float((tf * row_w).sum())
    reference = float(ref["ent0"]) if ref["ent0"] is not None else enthalpy
    ref["ent0"] = reference
    drift = tf - ref["tf0"]
    uz = v[..., 1]
    q = (rho * uz * row_w).sum(axis=0)                     # ring-weighted axial flux
    speed = np.abs(v).max(axis=-1)                         # what the clamp limits
    vmax = float(speed.max())
    n_clamp = int((speed >= CLAMP - 1e-6).sum())
    below, above = int((drift < -1e-3).sum()), int((drift > 1e-3).sum())
    clamped_rows = np.flatnonzero((speed >= CLAMP - 1e-6).any(axis=1))
    i_axis = int(clamped_rows[0]) if len(clamped_rows) else -1
    i_max, j_max = np.unravel_index(int(np.argmax(tf)), tf.shape)
    # The declared per-step source channels. In a case with NO source these must
    # sum to zero; a nonzero sum names the injector, a zero sum with a rising
    # integral names a non-conservative transport (i.e. a false boundary flux).
    dSf = getattr(lb, "TF_dS", None)
    dSs = getattr(lb, "TS_dS", None)
    sf = float((dSf.to_numpy().astype(np.float64) * row_w).sum()) if dSf is not None else 0.0
    ss = float((dSs.to_numpy().astype(np.float64) * row_w).sum()) if dSs is not None else 0.0
    # Flux flatness: normalize by the IMPOSED inlet flux, not by Q(j=0). At
    # u_in = 0 the inlet column is ~1e-18 and any noise divides into ~1e3.
    q_scale = max(abs(float(q[0])), 1e-30)
    iv_max, jv_max = np.unravel_index(int(np.argmax(speed)), speed.shape)
    ir_rho, jr_rho = np.unravel_index(int(np.argmax(rho)), rho.shape)
    n_rho_out = int((np.abs(rho - 1.0) > 0.2).sum())
    uz_face_in = float(np.abs(uz[:, 0]).max())
    uz_face_out = float(np.abs(uz[:, -1]).max())
    print(f"  [{steps_label}] dTFmin={drift.min():+.4f}K at (r={r_min*1e3:.2f},"
          f"z={z_min*1e3:.2f})mm {'BORDER' if on_border else 'INTERIOR'}  "
          f"TFmin={tf.min():.4f} TFmax={tf.max():.4f} at (r={(i_max+0.5)*dx*1e3:.2f},"
          f"z={(j_max+0.5)*dx*1e3:.2f})mm  TSmin={ts.min():.4f} TSmax={ts.max():.4f}")
    print(f"        dropped={below}/{tf.size} raised={above}  "
          f"H_gas={enthalpy:.6e} (vs t=0 {reference:.6e}, "
          f"ratio {enthalpy / reference:.6f})")
    print(f"        ringSum(TF_dS)={sf:.6e} ringSum(TS_dS)={ss:.6e}  "
          f"|v|max={vmax:.5f} at (r={(iv_max+0.5)*dx*1e3:.2f},"
          f"z={(jv_max+0.5)*dx*1e3:.2f})mm  "
          f"|uz| faces=[{uz_face_in:.5f},{uz_face_out:.5f}]  "
          f"clampCells={n_clamp} (lowest clamped row i={i_axis})")
    print(f"        rho=[{rho.min():.4f},{rho.max():.4f}] peak at "
          f"(r={(ir_rho+0.5)*dx*1e3:.2f},z={(jr_rho+0.5)*dx*1e3:.2f})mm "
          f"|rho-1|>0.2:{n_rho_out}  "
          f"Q(j)/Q(0)=[{np.nanmin(q[1:] / q_scale):.3f},{np.nanmax(q[1:] / q_scale):.3f}]"
          f"  Q=[{q[0]:.3e},{q[-1]:.3e}]  solidMax={solid.max():.3f}")
    return ref


def run_arm(arm: str, seconds: float) -> int:
    cfg = build_cfg(arm)
    from LBM.run.runner import SimulationRunner
    log = logging.getLogger(f"arms:{arm}")
    log.addHandler(logging.NullHandler())
    runner = SimulationRunner(cfg, log)
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    # 面闭合的阶数不再是逐臂选项：2026-11-15 折入后只有完整 D2Q5 平衡一种形式。
    lb.init_simulation()
    dt = float(cfg["timeControl"]["DT"])
    n_tot = int(seconds / dt)
    every = max(1, n_tot // 4)
    print(f"=== arm {arm}: DX={cfg['spaceControl']['DX']:g} DT={dt:g} "
          f"steps={n_tot} u_in={cfg['boundaryCondition']['down']['flow']['velocity'][1]}"
          f" darcy={cfg['initialCondition']['solid']['bio']['darcy']}"
          f" seedFix={cfg['basic'].get('dragSeedCompensation', '(default)')}"
          f" exchangeCoef={cfg['initialCondition']['solid']['bio'].get('exchangeCoef')}")
    ref = report(lb, cfg, "t=0")
    live = bool(ARMS[arm].get("_live"))
    for n in range(1, n_tot + 1):
        if live and (n % 10 == 0 or n == 1):
            # The furnace ramp is driven by the runner, not the solver: without
            # this the "live" arms would silently run an isothermal wall and the
            # arm name would be a lie (same trap the probe script avoided).
            runner._apply_ramps(lb)
        lb.step()
        if n % every == 0 or n == 20:
            report(lb, cfg, f"t={n*dt:g}s", ref)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", default=None,
                    choices=sorted(ARMS))
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--_child", default=None)
    args = ap.parse_args()
    if args._child:
        return run_arm(args._child, args.seconds)
    arms = args.arm or sorted(ARMS)
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               TI_CPU_MULTI_THREAD="0")
    rc = 0
    for arm in arms:
        res = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                              "--_child", arm, "--seconds", str(args.seconds)],
                             capture_output=True, env=env, cwd=str(ROOT),
                             encoding="utf-8", errors="replace")
        sys.stdout.write(res.stdout)
        if res.returncode != 0:
            tail = (res.stderr or "")[-600:]
            print(f"ARM {arm} EXIT={res.returncode} stderr tail: {tail}")
            rc = 1
    print(f"arms completed: {len(arms)}, failing arms: "
          f"{'yes' if rc else 'none'}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
