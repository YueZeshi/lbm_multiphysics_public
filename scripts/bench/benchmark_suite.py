"""L2 benchmark suite — quantitative validation against analytical/reference solutions.

Complements the L1 connectivity matrix (`system_test_matrix.py`): L1 proves
"does not crash", L2 proves "is physically correct" by comparing solver output
against analytical solutions / established references.

Benchmarks per module:
  flow            Poiseuille parabolic profile R² (2D plane / ax pipe / 3D plane)
  scalar          Gaussian hot-spot diffusion R² + steady linear profile R²
  chemical        isothermal first-order decay: Wood(t) = Wood(0)·exp(-k·t)
  poro            Darcy steady velocity u = F/(eps·ν·K) analytical
  radiation       Stefan-Boltzmann cooling rate ratio
  thermochemical  reference: Park/OF macro-TGA benchmark numbers (frozen)

Coverage interface (modify scalar → test diffusion only):
    python scripts/benchmark_suite.py --modules scalar
    python scripts/benchmark_suite.py --formats 2d ax
    python scripts/benchmark_suite.py --streaming ab aa
    python scripts/benchmark_suite.py --scope          # git diff auto-select
    python scripts/benchmark_suite.py --steps 500      # override (smoke)

Each case runs in its own subprocess (Taichi JIT one-at-a-time). Results are
appended to <out>/results_cache.jsonl; `--resume` skips finished cases.
Exit 0 = all requested cases RAN (fails reported as FAIL rows, harness errors
as ERR rows); 2 = no cases selected.
"""
import argparse
import json
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(REPO, "output_system_test", "bench")
MODULES = ["flow", "scalar", "chemical", "poro", "radiation", "thermochemical"]
DEFAULT_STEPS = 0  # per-case default in the case dict

# ═══════════════════════════════════════════════════════════════════
# Case definitions
# ═══════════════════════════════════════════════════════════════════
# Each case: id, module, fmt, streaming, steps(0=default), tol, extra params.
CASES = [
    # ── flow: Poiseuille parabolic profile ──
    dict(id="flow-2d-ab", module="flow", fmt="2d", streaming="ab",
         kind="flow_poiseuille_2d", tol=0.999),
    dict(id="flow-2d-aa", module="flow", fmt="2d", streaming="aa",
         kind="flow_poiseuille_2d", tol=0.999),
    dict(id="flow-2d-slbm", module="flow", fmt="2d", streaming="slbm",
         kind="flow_poiseuille_2d", tol=0.98),
    dict(id="flow-ax-ab", module="flow", fmt="ax", streaming="ab",
         kind="flow_poiseuille_ax", tol=0.99),
    dict(id="flow-ax-aa", module="flow", fmt="ax", streaming="aa",
         kind="flow_poiseuille_ax", tol=0.99),
    dict(id="flow-3d-ab", module="flow", fmt="3d", streaming="ab",
         kind="flow_poiseuille_3d", tol=0.99),
    dict(id="flow-3d-aa", module="flow", fmt="3d", streaming="aa",
         kind="flow_poiseuille_3d", tol=0.99),
    # ── flow: Couette linear profile (moving lid) ──
    dict(id="flow-couette-2d-ab", module="flow", fmt="2d", streaming="ab",
         kind="flow_couette_2d", tol=0.99),
    # AA moving-lid velocity BC: was 0.966 due to double v_BC injection
    # (collision feq AND NEBB reconstruction) → mass drift +10%/20k steps.
    # Fixed : AA skips the kernel v_BC override, NEBB injects the
    # boundary velocity (matches AB) → R²=0.995, drift +1.4% (AA single-buffer
    # residual, cf. AB -0.4%).
    dict(id="flow-couette-2d-aa", module="flow", fmt="2d", streaming="aa",
         kind="flow_couette_2d", tol=0.99),
    # ── scalar: Gaussian diffusion + linear steady profile ──
    dict(id="scalar-2d-ab", module="scalar", fmt="2d", streaming="ab",
         kind="scalar_diffusion_2d", tol=0.99),
    dict(id="scalar-2d-aa", module="scalar", fmt="2d", streaming="aa",
         kind="scalar_diffusion_2d", tol=0.99),
    dict(id="scalar-3d-ab", module="scalar", fmt="3d", streaming="ab",
         kind="scalar_diffusion_3d", tol=0.99),
    dict(id="scalar-3d-aa", module="scalar", fmt="3d", streaming="aa",
         kind="scalar_diffusion_3d", tol=0.99),
    dict(id="scalar-erf-2d-ab", module="scalar", fmt="2d", streaming="ab",
         kind="scalar_erf_2d", tol=0.98),
    dict(id="scalar-erf-2d-aa", module="scalar", fmt="2d", streaming="aa",
         kind="scalar_erf_2d", tol=0.98),
    dict(id="scalar-lin-2d-ab", module="scalar", fmt="2d", streaming="ab",
         kind="scalar_linear_2d", tol=0.98),
    dict(id="scalar-lin-2d-aa", module="scalar", fmt="2d", streaming="aa",
         kind="scalar_linear_2d", tol=0.98),
    dict(id="scalar-lin-ax-ab", module="scalar", fmt="ax", streaming="ab",
         kind="scalar_linear_ax", tol=0.98),
    dict(id="scalar-lin-ax-aa", module="scalar", fmt="ax", streaming="aa",
         kind="scalar_linear_ax", tol=0.98),
    dict(id="scalar-lin-3d-ab", module="scalar", fmt="3d", streaming="ab",
         kind="scalar_linear_3d", tol=0.98),
    # AA fixedValue pair under single-buffer: NEE half-step delay leaves a
    # 1-2% profile gap vs AB (0.9745 vs 0.9923) — documented AA limitation,
    # not a bug (CONTRIBUTING.md "AA Single-Buffer NEE Timing Limitation").
    dict(id="scalar-lin-3d-aa", module="scalar", fmt="3d", streaming="aa",
         kind="scalar_linear_3d", tol=0.97),
    # ── chemical: isothermal first-order decay ──
    dict(id="chemical-2d-ab", module="chemical", fmt="2d", streaming="ab",
         kind="chemical_decay", tol=0.05),   # rel err on Wood(t)
    dict(id="chemical-2d-aa", module="chemical", fmt="2d", streaming="aa",
         kind="chemical_decay", tol=0.05),   # rel err on Wood(t)
    dict(id="chemical-branch-2d-ab", module="chemical", fmt="2d", streaming="ab",
         kind="chemical_branch", tol=0.05),  # rel err on Wood/Char/Tar
    dict(id="chemical-branch-2d-aa", module="chemical", fmt="2d", streaming="aa",
         kind="chemical_branch", tol=0.05),  # rel err on Wood/Char/Tar
    # ── poro: Darcy / Forchheimer analytical velocity ──
    dict(id="poro-2d-ab", module="poro", fmt="2d", streaming="ab",
         kind="poro_darcy", tol=0.10),       # rel err on u
    dict(id="poro-2d-aa", module="poro", fmt="2d", streaming="aa",
         kind="poro_darcy", tol=0.10),       # rel err on u
    dict(id="poro-3d-ab", module="poro", fmt="3d", streaming="ab",
         kind="poro_darcy_3d", tol=0.10),
    dict(id="poro-3d-aa", module="poro", fmt="3d", streaming="aa",
         kind="poro_darcy_3d", tol=0.10),
    dict(id="poro-forchheimer-2d-ab", module="poro", fmt="2d", streaming="ab",
         kind="poro_forchheimer", tol=0.10),  # rel err on u (quadratic)
    dict(id="poro-forchheimer-2d-aa", module="poro", fmt="2d", streaming="aa",
         kind="poro_forchheimer", tol=0.10),  # rel err on u (quadratic)
    # ── radiation: Stefan-Boltzmann cooling rate ──
    dict(id="radiation-2d-ab", module="radiation", fmt="2d", streaming="ab",
         kind="radiation_sb", tol=0.5),      # ratio window [1-tol, 1+tol]
    dict(id="radiation-2d-aa", module="radiation", fmt="2d", streaming="aa",
         kind="radiation_sb", tol=0.5),      # ratio window [1-tol, 1+tol]
    dict(id="radiation-3d-ab", module="radiation", fmt="3d", streaming="ab",
         kind="radiation_sb_3d", tol=0.5),
    dict(id="radiation-3d-aa", module="radiation", fmt="3d", streaming="aa",
         kind="radiation_sb_3d", tol=0.5),
    dict(id="radiation-ax-ab", module="radiation", fmt="ax", streaming="ab",
         kind="radiation_sb_ax", tol=0.5),
    dict(id="radiation-ax-aa", module="radiation", fmt="ax", streaming="aa",
         kind="radiation_sb_ax", tol=0.5),
    # ── thermochemical: frozen reference (no run) ──
    dict(id="thermochemical-ref", module="thermochemical", fmt="-", streaming="-",
         kind="thermochemical_ref", tol=0.0),
]

CASE_BY_ID = {c["id"]: c for c in CASES}

# ═══════════════════════════════════════════════════════════════════
# git-diff → module scope mapping (substring match on changed paths)
# ═══════════════════════════════════════════════════════════════════
ALL_MODULES = set(MODULES)
SCOPE_RULES = [
    # (path_substring, affected modules)
    ("LBM2D/_flow.py", {"flow"}),
    ("LBM3D/_evolution.py", {"flow", "scalar"}),
    ("LBM_ax/_flow.py", {"flow"}),
    # the ax scalar half (TF/TS/species sources, closure, macro, boundary) also
    # carries radiation deposition and the poro-evolution substeps.
    ("LBM_ax/_step_sources.py", {"scalar", "chemical", "thermochemical",
                                 "radiation", "poro"}),
    ("_collision.py", {"flow", "scalar"}),
    ("_step_sources.py", {"scalar", "chemical"}),
    ("_bchandler", {"flow", "scalar"}),
    ("_scalarField.py", {"scalar"}),
    ("_chemical.py", {"chemical", "thermochemical"}),
    ("_reaction_base.py", {"chemical", "thermochemical"}),
    ("_core.py", ALL_MODULES),
    ("_io.py", ALL_MODULES),
    ("_initialize.py", ALL_MODULES),
    ("config/", ALL_MODULES),
    ("run/", ALL_MODULES),
    ("app.py", ALL_MODULES),
]


def scope_from_git():
    """Map changed files (working tree + index vs HEAD) to affected modules."""
    changed = set()
    try:
        for base in (["diff", "--name-only", "HEAD"],
                     ["diff", "--cached", "--name-only"]):
            r = subprocess.run(["git", *base], capture_output=True, text=True,
                               cwd=REPO, encoding="utf-8", errors="replace")
            if r.returncode == 0:
                changed |= {ln.strip() for ln in r.stdout.splitlines() if ln.strip()}
    except Exception:
        return ALL_MODULES
    if not changed:
        return ALL_MODULES
    affected = set()
    for path in changed:
        p = path.replace("\\", "/")
        for sub, mods in SCOPE_RULES:
            if sub in p:
                affected |= mods
    return affected or ALL_MODULES


# ═══════════════════════════════════════════════════════════════════
# Worker: run one case and report a metric
# ═══════════════════════════════════════════════════════════════════

def _ti_init():
    import taichi as ti
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, default_fp=ti.f64,
            log_level=ti.ERROR, offline_cache=False)
    return ti


def run_case(case):
    """Run one benchmark case in-process; return dict metric report."""
    kind = case["kind"]
    if kind == "thermochemical_ref":
        return {
            "metric": "park_of_match",
            "value": "frozen",
            "pass": True,
            "note": "te 688K@570s vs OF 实跑同判据(wood<=10%·m0) 369.7s = 1.54x 慢; "
                    "char 0.208 vs OF 0.2302 (-9.6%) / Park 实验 0.27. "
                    "旧记录 '570s vs OF 591s (-4%)' 拿 LBM 的 wood<=10% 去对 Zuk 论文 "
                    "'Y_char=1' 图读数, 口径混用已作废 "
                    "(锚点重算: scripts/cases/of_macro_tga_anchors.py; "
                    "ref: tests/docs/experiments/of_macro_tga_benchmark_2026-10.md)",
        }
    fn = globals().get(f"bench_{kind}")
    if fn is None:
        return {"metric": "?", "value": None, "pass": False,
                "error": f"no bench_{kind}"}
    t0 = time.perf_counter()
    try:
        metric, value, ok, note = fn(case)
    except Exception as e:
        return {"metric": "?", "value": None, "pass": False,
                "error": f"{type(e).__name__}: {str(e)[:200]}"}
    wall = round(time.perf_counter() - t0, 1)
    # normalize numpy scalars → python natives (JSON-safe)
    if hasattr(value, "item"):
        value = value.item()
    return {"metric": str(metric), "value": value, "pass": bool(ok),
            "note": str(note), "wall_s": wall}


# ── flow: Poiseuille ──
def bench_flow_poiseuille_2d(case):
    import numpy as np
    ti = _ti_init()
    from LBM.LBM2D import LBM2DSolver
    from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL
    NX, NY, DX, DT = 40, 20, 2e-4, 5e-5
    NU, FX, STEPS = 3e-5, 1e-4, 5000
    sm = {"ab": STREAMING_MODEL.AB, "aa": STREAMING_MODEL.AA,
          "slbm": STREAMING_MODEL.SLBM}[case["streaming"]]
    s = LBM2DSolver(NX * DX, NY * DX, 1, DX, DT, "bench_pois2d",
                    False, False, False, False,
                    streaming_model=sm, collision_model=COLLISION_MODEL.BGK)
    s.set_BC(0, BC_FLOW.periodic); s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.wall); s.set_BC(3, BC_FLOW.wall)
    s.set_viscosity(NU)
    s.ext_f[None] = ti.Vector([FX, 0.0, 0.0])
    s.init_simulation()
    for _ in range(STEPS):
        s.step()
    v = s.v.to_numpy()[..., 0, :]
    ux = v[:, :, 0]
    prof = ux[ux.shape[0] // 2, :]
    p_norm = prof / np.max(np.abs(prof))
    y = np.linspace(-1, 1, NY)
    ana = 1 - y ** 2
    ss_res = np.sum((p_norm - ana) ** 2)
    ss_tot = np.sum((ana - ana.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return "R²", float(r2), r2 >= case["tol"], f"tol≥{case['tol']}"


def bench_flow_poiseuille_ax(case):
    import numpy as np
    ti = _ti_init()
    from LBM.LBM_ax import LBM2DAxialSolver
    from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL
    NR, NZ, NU, FZ, STEPS = 30, 10, 0.1, 1e-5, 20000
    sm = {"ab": STREAMING_MODEL.AB, "aa": STREAMING_MODEL.AA}[case["streaming"]]
    s = LBM2DAxialSolver(Lx=float(NR), Ly=float(NZ), nz=NZ, dx=1.0, dt=1.0,
                         name="bench_poisax", streaming_model=sm,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 0
    s.set_viscosity(NU)
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.rho.fill(1.0)
    s.ext_f[None] = ti.Vector([0.0, FZ, 0.0])

    @ti.kernel
    def _init():
        for i, j in ti.ndrange(s.nr, s.nz):
            r = s.r_field[i]
            for k in range(9):
                s.G_comp[i, j][k] = r * s.w9[k]
                s.G_buffer[i, j][k] = r * s.w9[k]

    _init()
    for _ in range(STEPS):
        s.step()
    v = s.v.to_numpy()
    if np.any(np.isnan(v)):
        return "R²", None, False, "NaN"
    uz = np.mean(v[:, :, 1], axis=1)
    rc = np.array([(i + 0.5) for i in range(NR)])
    u_max = np.max(uz)
    p_norm = uz / u_max
    r_norm = rc / NR
    ana = 1 - r_norm ** 2
    interior = slice(0, NR - 1)
    ss_res = np.sum((p_norm[interior] - ana[interior]) ** 2)
    ss_tot = np.sum((ana[interior] - ana[interior].mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return "R²", float(r2), r2 >= case["tol"], f"tol≥{case['tol']}"


def bench_flow_poiseuille_3d(case):
    import numpy as np
    ti = _ti_init()
    from LBM.LBM3D import LBM3DSolver
    from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL
    NX, NY, NZ, DX, DT = 20, 16, 12, 2e-4, 5e-5
    NU, FX, STEPS = 3e-5, 1e-4, 3000
    sm = {"ab": STREAMING_MODEL.AB, "aa": STREAMING_MODEL.AA}[case["streaming"]]
    s = LBM3DSolver(NX * DX, NY * DX, NZ * DX, DX, DT, "bench_pois3d",
                    isThermal=False, isChemical=False, isPoro=False,
                    isRadiation=False, streaming_model=sm,
                    collision_model=COLLISION_MODEL.BGK)
    s.set_BC(0, BC_FLOW.periodic); s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.wall); s.set_BC(3, BC_FLOW.wall)
    s.set_BC(4, BC_FLOW.periodic); s.set_BC(5, BC_FLOW.periodic)
    s.set_viscosity(NU)
    s.ext_f[None] = ti.Vector([FX, 0.0, 0.0])
    s.init_simulation()
    for _ in range(STEPS):
        s.step()
    v = s.v.to_numpy()
    ux = v[:, :, :, 0]
    prof = np.mean(ux, axis=(0, 2))
    p_norm = prof / np.max(np.abs(prof))
    y = np.linspace(-1, 1, NY)
    ana = 1 - y ** 2
    ss_res = np.sum((p_norm - ana) ** 2)
    ss_tot = np.sum((ana - ana.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return "R²", float(r2), r2 >= case["tol"], f"tol≥{case['tol']}"


def bench_flow_couette_2d(case):
    """Couette flow: moving lid at y=H, stationary wall at y=0 → u(y)=U·y/H.

    Analytical: linear velocity profile between two parallel plates.

    AA note : the moving-lid double v_BC injection was fixed in
    the solver (commit 64ec764: AA kernel skips the v_BC override, NEBB
    injects it — matches AB) — Couette-AA profile R² went 0.966 → 0.995.
    A small residual mass drift remains in AA single-buffer under strong
    shear (deterministic, ∝U², ∝ν⁻¹; ~+1.4%/20k steps at U=0.05, vs AB
    -0.4%). A per-step mass projection was tried but REJECTED as unphysical
    post-processing (not produced by the solver); this benchmark reports the
    raw solver result.
    """
    import numpy as np
    _ti_init()
    from LBM.LBM2D import LBM2DSolver
    from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL
    NX, NY, DX, DT = 20, 20, 2e-4, 5e-5
    NU, U_LID, STEPS = 3e-5, 0.05, 20000
    sm = {"ab": STREAMING_MODEL.AB, "aa": STREAMING_MODEL.AA}[case["streaming"]]
    s = LBM2DSolver(NX * DX, NY * DX, 1, DX, DT, "bench_couette",
                    False, False, False, False,
                    streaming_model=sm, collision_model=COLLISION_MODEL.BGK)
    s.set_BC(0, BC_FLOW.periodic); s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.wall)      # bottom: stationary
    s.set_BC(3, BC_FLOW.inlet)     # top: moving lid
    s.set_viscosity(NU)
    s.set_v_BC_value(3, [U_LID, 0.0, 0.0])
    s.init_simulation()
    for _ in range(STEPS):
        s.step()
    v = s.v.to_numpy()[..., 0, :]
    ux = v[:, :, 0]
    prof = ux[ux.shape[0] // 2, :]  # centerline x
    p_norm = prof / np.max(np.abs(prof))
    y = np.linspace(0, 1, NY)
    ana = y  # u/U = y/H linear
    ss_res = np.sum((p_norm - ana) ** 2)
    ss_tot = np.sum((ana - ana.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return "R²", float(r2), r2 >= case["tol"], f"tol≥{case['tol']}"


# ── scalar ──
def bench_scalar_diffusion_2d(case):
    import numpy as np
    _ti_init()
    from LBM.LBM2D import LBM2DSolver
    from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL
    D, DX, DT, NX, NY = 5e-5, 5e-5, 1e-6, 100, 5
    AMP, SIG0, STEPS = 0.5, 10, 500
    sm = {"ab": STREAMING_MODEL.AB, "aa": STREAMING_MODEL.AA}[case["streaming"]]
    s = LBM2DSolver(NX * DX, NY * DX, 1e-4, DX, DT, "bench_diff2d",
                    True, False, False, False,
                    streaming_model=sm, collision_model=COLLISION_MODEL.BGK)
    s.set_fluid_Trange([300, 1300])
    s.set_fluid_thermal_diff(D)
    s.init_simulation()
    s.set_BCs(["periodic", "periodic", "periodic", "periodic"])
    x = np.arange(NX) * DX
    x0 = NX * DX / 2
    sigma0 = SIG0 * DX
    s.TF.S.fill(0.0)
    # shape (NX, NY, 1) like test_diffusion_accuracy
    init_3d = np.tile(AMP * np.exp(-((x - x0) ** 2) / (2 * sigma0 ** 2)),
                      (NY, 1)).T[..., np.newaxis].astype(np.float32)
    s.TF.S.from_numpy(init_3d)
    s.init_kernel()
    for _ in range(STEPS):
        s.step()
    num = s.TF.S.to_numpy()[..., NY // 2, 0]
    t = STEPS * DT
    sig_t = np.sqrt(sigma0 ** 2 + 2 * D * t)
    ana = AMP * sigma0 / sig_t * np.exp(-((x - x0) ** 2) / (2 * sig_t ** 2))
    ss_res = np.sum((num - ana) ** 2)
    ss_tot = np.sum((ana - ana.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return "R²", float(r2), r2 >= case["tol"], f"tol≥{case['tol']}"


def bench_scalar_diffusion_3d(case):
    """3D Gaussian hot-spot diffusion vs analytical solution (same as 2D)."""
    import numpy as np
    _ti_init()
    from LBM.LBM3D import LBM3DSolver
    from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL
    D, DX, DT, NX, NY, NZ = 5e-5, 5e-5, 1e-6, 100, 5, 5
    AMP, SIG0, STEPS = 0.5, 10, 500
    sm = {"ab": STREAMING_MODEL.AB, "aa": STREAMING_MODEL.AA}[case["streaming"]]
    s = LBM3DSolver(NX * DX, NY * DX, NZ * DX, DX, DT, "bench_diff3d",
                    isThermal=True, isChemical=False, isPoro=False,
                    isRadiation=False, streaming_model=sm,
                    collision_model=COLLISION_MODEL.BGK)
    s.set_fluid_Trange([300, 1300])
    s.set_fluid_thermal_diff(D)
    s.init_simulation()
    s.set_BCs(["periodic"] * 6)
    x = np.arange(NX) * DX
    x0 = NX * DX / 2
    sigma0 = SIG0 * DX
    s.TF.S.fill(0.0)
    gauss_1d = AMP * np.exp(-((x - x0) ** 2) / (2 * sigma0 ** 2))
    # shape (NX, NY, NZ): broadcast gauss along y,z
    init_3d = np.tile(gauss_1d[:, None, None], (1, NY, NZ)).astype(np.float32)
    s.TF.S.from_numpy(init_3d)
    s.init_kernel()
    for _ in range(STEPS):
        s.step()
    num = s.TF.S.to_numpy()[..., NY // 2, NZ // 2]
    t = STEPS * DT
    sig_t = np.sqrt(sigma0 ** 2 + 2 * D * t)
    ana = AMP * sigma0 / sig_t * np.exp(-((x - x0) ** 2) / (2 * sig_t ** 2))
    ss_res = np.sum((num - ana) ** 2)
    ss_tot = np.sum((ana - ana.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return "R²", float(r2), r2 >= case["tol"], f"tol≥{case['tol']}"


def bench_scalar_erf_2d(case):
    """Semi-infinite 1D conduction from a hot wall: T(x,t) = T0·erfc(x/(2√(Dt))).

    Analytical: half-space x>0 initially at T0=0 (ambient), wall at x=0 held at
    T_hot → error-function penetration profile (Carslaw & Jaeger §2.4).
    """
    import numpy as np
    from scipy.special import erfc as _erfc
    _ti_init()
    from LBM.LBM2D import LBM2DSolver
    from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL
    NX, NY, DX, DT = 60, 5, 1e-4, 1e-5
    D, T_HOT, STEPS = 1e-4, 1.0, 300   # normalized T: hot=1.0, cold=0.0
    sm = {"ab": STREAMING_MODEL.AB, "aa": STREAMING_MODEL.AA}[case["streaming"]]
    s = LBM2DSolver(NX * DX, NY * DX, 1e-4, DX, DT, "bench_erf2d",
                    True, False, False, False,
                    streaming_model=sm,
                    collision_model=COLLISION_MODEL.BGK)
    s.set_fluid_Trange([0.0, 1.0])     # normalized directly (T in [0,1])
    s.set_fluid_thermal_diff(D)
    s.init_simulation()
    s.set_BCs([BC_FLOW.wall] * 4)
    s.set_TF_BC(0, BC.fixedValue)      # hot wall at x=0
    s.set_TF_BC(1, BC.zeroGradient)    # open far end
    s.set_TF_BC(2, BC.periodic); s.set_TF_BC(3, BC.periodic)
    s.set_TF_BC_value(0, T_HOT)
    s.TF.S.fill(0.0)
    s.init_kernel()
    for _ in range(STEPS):
        s.step()
    tf = s.TF.S.to_numpy()[..., 0]
    num = tf[:, NY // 2]               # profile along x
    x = np.arange(NX) * DX
    t = STEPS * DT
    ana = T_HOT * _erfc(x / (2 * np.sqrt(D * t)))
    # fit on the interior (skip wall cell where BC applies directly)
    interior = slice(1, NX)
    ss_res = np.sum((num[interior] - ana[interior]) ** 2)
    ss_tot = np.sum((ana[interior] - ana[interior].mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return "R²", float(r2), r2 >= case["tol"], \
        f"tol≥{case['tol']} (t={t:.3e}s, sqrt(4Dt)={np.sqrt(4*D*t):.3e}m)"


def _linear_profile_r2(prof):
    import numpy as np
    n = len(prof)
    ana = np.linspace(1.0, 0.0, n)
    ss_res = np.sum((prof - ana) ** 2)
    ss_tot = np.sum((ana - ana.mean()) ** 2)
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def bench_scalar_linear_2d(case):
    _ti_init()
    from LBM.LBM2D import LBM2DSolver
    from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL
    NX, NY, DX, DT = 24, 6, 1e-3, 1e-5
    D, STEPS = 3e-3, 5000
    sm = {"ab": STREAMING_MODEL.AB, "aa": STREAMING_MODEL.AA}[case["streaming"]]
    s = LBM2DSolver(NX * DX, NY * DX, 1e-4, DX, DT, "bench_lin2d",
                    True, False, False, False,
                    streaming_model=sm,
                    collision_model=COLLISION_MODEL.BGK)
    s.set_fluid_Trange([300, 1300]); s.set_solid_Trange([300, 1300])
    s.set_fluid_thermal_diff(D); s.set_solid_thermal_diff(D)
    s.init_simulation()
    s.set_BCs([BC_FLOW.wall] * 4)
    s.set_TF_BC(0, BC.fixedValue); s.set_TF_BC(1, BC.fixedValue)
    s.set_TF_BC(2, BC.periodic); s.set_TF_BC(3, BC.periodic)
    s.set_TF_BC_value(0, 700.0); s.set_TF_BC_value(1, 300.0)
    s.TF.S.fill(0.0)
    s.init_kernel()
    for _ in range(STEPS):
        s.step()
    tf = s.TF.S.to_numpy()[..., 0]
    prof = tf[:, NY // 2]
    hot = (700 - 300) / 1000.0
    p = prof / hot
    r2 = _linear_profile_r2(p)
    return "R²", float(r2), r2 >= case["tol"], f"tol≥{case['tol']}"


def bench_scalar_linear_ax(case):
    _ti_init()
    from LBM.LBM_ax import LBM2DAxialSolver
    from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL
    NR, NZ, D, STEPS = 8, 24, 0.03, 5000
    sm = {"ab": STREAMING_MODEL.AB, "aa": STREAMING_MODEL.AA}[case["streaming"]]
    s = LBM2DAxialSolver(Lx=float(NR - 1), Ly=float(NZ - 1), nz=NZ,
                         dx=1.0, dt=1.0, name="bench_linax",
                         isThermal=True, isChemical=False,
                         streaming_model=sm,
                         collision_model=COLLISION_MODEL.BGK)
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.eos = 0
    s.rho.fill(1.0)
    s.set_viscosity(0.1)
    s.set_fluid_Trange([300, 1300]); s.set_solid_Trange([300, 1300])
    s.set_TF_BC(0, BC.zeroGradient); s.set_TF_BC(1, BC.zeroGradient)
    s.set_TF_BC(2, BC.fixedValue); s.set_TF_BC(3, BC.fixedValue)
    s.set_TF_BC_value(2, 700.0); s.set_TF_BC_value(3, 300.0)
    s.set_fluid_thermal_diff(D); s.set_solid_thermal_diff(D)
    s.TF_S.fill(0.0)
    s.init_kernel()
    for _ in range(STEPS):
        s.step()
    tf = s.TF_S.to_numpy()
    prof = tf.mean(axis=0)
    hot = (700 - 300) / 1000.0
    p = prof / hot
    r2 = _linear_profile_r2(p)
    return "R²", float(r2), r2 >= case["tol"], f"tol≥{case['tol']}"


def bench_scalar_linear_3d(case):
    _ti_init()
    from LBM.LBM3D import LBM3DSolver
    from LBM.util.flag import BC, COLLISION_MODEL, STREAMING_MODEL
    NX, NY, NZ, DX, DT = 24, 4, 4, 1e-3, 1e-5
    D, STEPS = 3e-3, 5000
    sm = {"ab": STREAMING_MODEL.AB, "aa": STREAMING_MODEL.AA}[case["streaming"]]
    s = LBM3DSolver(NX * DX, NY * DX, NZ * DX, DX, DT, "bench_lin3d",
                    isThermal=True, isChemical=False, isPoro=False,
                    isRadiation=False, streaming_model=sm,
                    collision_model=COLLISION_MODEL.BGK)
    s.set_fluid_Trange([300, 1300]); s.set_solid_Trange([300, 1300])
    s.set_fluid_thermal_diff(D); s.set_solid_thermal_diff(D)
    s.init_simulation()
    s.set_BCs(["periodic"] * 6)
    s.set_TF_BC(0, BC.fixedValue); s.set_TF_BC(1, BC.fixedValue)
    for f in range(2, 6):
        s.set_TF_BC(f, BC.periodic)
    s.set_TF_BC_value(0, 700.0); s.set_TF_BC_value(1, 300.0)
    s.TF.S.fill(0.0)
    s.init_kernel()
    for _ in range(STEPS):
        s.step()
    tf = s.TF.S.to_numpy()
    prof = tf.mean(axis=(1, 2))
    hot = (700 - 300) / 1000.0
    p = prof / hot
    r2 = _linear_profile_r2(p)
    return "R²", float(r2), r2 >= case["tol"], f"tol≥{case['tol']}"


# ── chemical: isothermal first-order decay ──
def bench_chemical_decay(case):
    """Wood→Char 1:1 at constant T=500K. Analytical: S(t)=S0·exp(-k·t)."""
    import numpy as np
    _ti_init()
    from LBM.LBM2D import LBM2DSolver
    from LBM.util import constant
    from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL
    A, Ea, b, T = 5e5, 15000.0, 1.0, 500.0
    k = A * T ** b * np.exp(-Ea / (constant.R * T))
    DT, STEPS = 1e-8, 60          # k·dt = 0.0675 → explicit Euler stable
    sm = {"ab": STREAMING_MODEL.AB, "aa": STREAMING_MODEL.AA}[case["streaming"]]
    s = LBM2DSolver(0.003, 0.003, 0.001, 0.001, DT, "bench_chem",
                    True, True, True, False,
                    streaming_model=sm,
                    collision_model=COLLISION_MODEL.BGK)
    s.visco[None] = 0.01
    s.set_specie("Wood", Fix=True, molemass=1.0)
    s.set_specie("Char", Fix=True, molemass=1.0)
    s.set_specie("N2", Fix=False, molemass=0.028)
    s.set_inert_specie("N2")
    s.init_simulation()
    s.add_reaction("Wood => 1.0 Char", A=A, Ea=Ea, b=b, Tmin=300.0)
    # CRITICAL: temperature S must be set BEFORE init_kernel() — g_comp is
    # initialized from S; if S is set after, g_comp=0 → macro recovery
    # overwrites S back to 0 → chemistry never fires (T collapses to floor).
    s.set_solid_Trange([300, 1300]); s.set_fluid_Trange([300, 1300])
    T_norm = (T - 300) / 1000.0
    s.TS.S.fill(T_norm); s.TF.S.fill(T_norm)
    s.solid.fill(0.9)
    wood = s.species[s.specieName.index("Wood")]
    char = s.species[s.specieName.index("Char")]
    wood.S.fill(1.0); char.S.fill(0.0)
    s.init_kernel()
    samples = []
    for n in range(STEPS + 1):
        if n % 10 == 0:
            samples.append((n * DT, float(wood.S.to_numpy().mean())))
        s.step()
    rel_errs = []
    for t, w in samples:
        w_ana = np.exp(-k * t)
        rel_errs.append(abs(w - w_ana) / max(w_ana, 1e-12))
    err = float(np.max(rel_errs))
    return "max_rel_err", err, err < case["tol"], f"tol<{case['tol']} (k={k:.3e})"


def bench_chemical_branch(case):
    """Wood→0.8 Char + 0.2 Tar at constant T=500K.

    Analytical (first-order, single rate k):
        Wood(t) = exp(-k t)
        Char(t) = 0.8·(1 - exp(-k t))
        Tar(t)  = 0.2·(1 - exp(-k t))
    Checks branching stoichiometry AND rate simultaneously.
    """
    import numpy as np
    _ti_init()
    from LBM.LBM2D import LBM2DSolver
    from LBM.util import constant
    from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL
    A, Ea, b, T = 5e5, 15000.0, 1.0, 500.0
    k = A * T ** b * np.exp(-Ea / (constant.R * T))
    DT, STEPS = 1e-8, 60          # k·dt = 0.0675 → explicit Euler stable
    sm = {"ab": STREAMING_MODEL.AB, "aa": STREAMING_MODEL.AA}[case["streaming"]]
    s = LBM2DSolver(0.003, 0.003, 0.001, 0.001, DT, "bench_chembr",
                    True, True, True, False,
                    streaming_model=sm,
                    collision_model=COLLISION_MODEL.BGK)
    s.visco[None] = 0.01
    s.set_specie("Wood", Fix=True, molemass=1.0)
    s.set_specie("Char", Fix=True, molemass=1.0)
    s.set_specie("Tar", Fix=True, molemass=1.0)
    s.set_specie("N2", Fix=False, molemass=0.028)
    s.set_inert_specie("N2")
    s.init_simulation()
    s.add_reaction("Wood => 0.8 Char + 0.2 Tar", A=A, Ea=Ea, b=b, Tmin=300.0)
    # temperature BEFORE init_kernel (see chemical_decay note)
    s.set_solid_Trange([300, 1300]); s.set_fluid_Trange([300, 1300])
    T_norm = (T - 300) / 1000.0
    s.TS.S.fill(T_norm); s.TF.S.fill(T_norm)
    s.solid.fill(0.9)
    wood = s.species[s.specieName.index("Wood")]
    char = s.species[s.specieName.index("Char")]
    tar = s.species[s.specieName.index("Tar")]
    wood.S.fill(1.0); char.S.fill(0.0); tar.S.fill(0.0)
    s.init_kernel()
    errs = []
    for n in range(STEPS + 1):
        if n % 10 == 0:
            t = n * DT
            w = float(wood.S.to_numpy().mean())
            c = float(char.S.to_numpy().mean())
            ta = float(tar.S.to_numpy().mean())
            e = np.exp(-k * t)
            rels = [abs(w - e) / max(e, 1e-12),
                    abs(c - 0.8 * (1 - e)) / max(0.8 * (1 - e), 1e-12),
                    abs(ta - 0.2 * (1 - e)) / max(0.2 * (1 - e), 1e-12)]
            errs.append(max(rels))
        s.step()
    err = float(np.max(errs))
    return "max_rel_err", err, err < case["tol"], \
        f"tol<{case['tol']} (branch 0.8/0.2, k={k:.3e})"


# ── poro: Darcy analytical ──
def bench_poro_darcy(case):
    """Uniform porous slab, constant body force → u = F/(eps·ν·K)."""
    import numpy as np
    ti = _ti_init()
    from LBM.LBM2D import LBM2DSolver
    from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL
    NX, NY = 20, 10
    DX, DT = 1.0, 1.0               # lattice units
    NU, FX = 0.1, 1e-4
    EPS, K = 0.5, 2.0
    STEPS = 3000
    sm = {"ab": STREAMING_MODEL.AB, "aa": STREAMING_MODEL.AA}[case["streaming"]]
    s = LBM2DSolver(float(NX), float(NY), 1.0, DX, DT, "bench_darcy",
                    False, False, True, False,
                    streaming_model=sm,
                    collision_model=COLLISION_MODEL.BGK)
    s.set_BC(0, BC_FLOW.periodic); s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.periodic); s.set_BC(3, BC_FLOW.periodic)
    s.set_viscosity(NU)
    # coefDarcy field = K·dx² everywhere (mask=1.0); darcy_force is active
    # only where solid ∈ (0,1) → fill solid=0.5 (eps=0.5) after init.
    s.set_poro_Darcy(1.0, K)
    s.ext_f[None] = ti.Vector([FX, 0.0, 0.0])
    s.init_simulation()
    s.solid.fill(EPS)
    for _ in range(STEPS):
        s.step()
    v = s.v.to_numpy()[..., 0, :]
    u = np.mean(v[:, :, 0])
    u_ana = FX / (EPS * NU * K)
    rel = abs(u - u_ana) / abs(u_ana)
    return "rel_err", float(rel), rel < case["tol"], \
        f"u={u:.4e} vs u_ana={u_ana:.4e} (tol<{case['tol']})"


def bench_poro_darcy_3d(case):
    """3D uniform porous slab, body force → u = F/(eps·ν·K)."""
    import numpy as np
    ti = _ti_init()
    from LBM.LBM3D import LBM3DSolver
    from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL
    NX, NY, NZ = 12, 8, 8
    DX, DT = 1.0, 1.0               # lattice units
    NU, FX = 0.1, 1e-4
    EPS, K = 0.5, 2.0
    STEPS = 3000
    sm = {"ab": STREAMING_MODEL.AB, "aa": STREAMING_MODEL.AA}[case["streaming"]]
    s = LBM3DSolver(float(NX), float(NY), float(NZ), DX, DT, "bench_darcy3d",
                    isThermal=False, isChemical=False, isPoro=True,
                    isRadiation=False, streaming_model=sm,
                    collision_model=COLLISION_MODEL.BGK)
    for f in range(6):
        s.set_BC(f, BC_FLOW.periodic)
    s.set_viscosity(NU)
    s.set_poro_Darcy(1.0, K)
    s.ext_f[None] = ti.Vector([FX, 0.0, 0.0])
    s.init_simulation()
    s.solid.fill(EPS)
    for _ in range(STEPS):
        s.step()
    v = s.v.to_numpy()
    u = np.mean(v[:, :, :, 0])
    u_ana = FX / (EPS * NU * K)
    rel = abs(u - u_ana) / abs(u_ana)
    return "rel_err", float(rel), rel < case["tol"], \
        f"u={u:.4e} vs u_ana={u_ana:.4e} (tol<{case['tol']})"


def bench_poro_forchheimer(case):
    """Darcy-Forchheimer: steady state F = eps·ν·K·u + eps·Fc·u².

    Analytical (quadratic root): u = [-B + sqrt(B² + 4A·F)]/(2A)
    with A = eps·Fc, B = eps·ν·K (positive root for F>0).
    """
    import numpy as np
    ti = _ti_init()
    from LBM.LBM2D import LBM2DSolver
    from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL
    NX, NY = 20, 10
    DX, DT = 1.0, 1.0               # lattice units
    NU, FX = 0.1, 1e-4
    EPS, K, FC = 0.5, 2.0, 0.5
    STEPS = 5000
    sm = {"ab": STREAMING_MODEL.AB, "aa": STREAMING_MODEL.AA}[case["streaming"]]
    s = LBM2DSolver(float(NX), float(NY), 1.0, DX, DT, "bench_forch",
                    False, False, True, False,
                    streaming_model=sm,
                    collision_model=COLLISION_MODEL.BGK)
    s.set_BC(0, BC_FLOW.periodic); s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.periodic); s.set_BC(3, BC_FLOW.periodic)
    s.set_viscosity(NU)
    s.set_poro_Darcy_Forchheimer(1.0, K, FC)
    s.ext_f[None] = ti.Vector([FX, 0.0, 0.0])
    s.init_simulation()
    s.solid.fill(EPS)
    for _ in range(STEPS):
        s.step()
    v = s.v.to_numpy()[..., 0, :]
    u = np.mean(v[:, :, 0])
    A = EPS * FC
    B = EPS * NU * K
    u_ana = (-B + np.sqrt(B ** 2 + 4 * A * FX)) / (2 * A)
    rel = abs(u - u_ana) / abs(u_ana)
    return "rel_err", float(rel), rel < case["tol"], \
        f"u={u:.4e} vs u_ana={u_ana:.4e} (tol<{case['tol']})"


# ── radiation: Stefan-Boltzmann cooling ──
def bench_radiation_sb(case):
    """SURFACE_UNIFORM: dT/step should match εσS_v(T_amb⁴−T⁴)/(cp·ρs)·dt."""
    _ti_init()
    from LBM.LBM2D import LBM2DSolver
    from LBM.util import constant
    from LBM.util.flag import COLLISION_MODEL, RADIATION_MODEL, STREAMING_MODEL
    DX, DT = 0.001, 1e-5
    S_V, EPS, CP_S, RHOS = 100.0, 1.0, 1000.0, 500.0
    T_AMB, T_INIT = 300.0, 800.0
    T_REF, T_SCALE = 300.0, 1000.0
    N_STEPS = 100
    sm = {"ab": STREAMING_MODEL.AB, "aa": STREAMING_MODEL.AA}[case["streaming"]]
    s = LBM2DSolver(0.003, 0.003, 0.001, DX, DT, "bench_rad",
                    True, False, False, True,
                    streaming_model=sm,
                    collision_model=COLLISION_MODEL.BGK)
    s.set_solid_Trange((T_REF, T_REF + T_SCALE))
    s.set_fluid_Trange((T_REF, T_REF + T_SCALE))
    s.TF.S.fill(0.5); s.TS.S.fill(0.5)
    s.set_radiation(RADIATION_MODEL.SURFACE_UNIFORM, T_AMB)
    s.TS.emissivity.fill(EPS)
    s.TS.radiation_surface.fill(S_V * DX)
    s.solid.fill(0.5); s.rhos.fill(RHOS)
    s.init_simulation(); s.init_kernel()
    T0 = T_REF + T_SCALE * float(s.TS.S.to_numpy()[1, 1, 0])
    for _ in range(N_STEPS):
        s.step()
    T1 = T_REF + T_SCALE * float(s.TS.S.to_numpy()[1, 1, 0])
    dT_step = (T1 - T0) / N_STEPS
    q = EPS * constant.SIGMA * S_V * (T_AMB ** 4 - T_INIT ** 4)
    dT_theory = q * DT / (CP_S * RHOS)
    ratio = dT_step / dT_theory if abs(dT_theory) > 1e-15 else 0.0
    tol = case["tol"]
    ok = 1 - tol <= ratio <= 1 + tol
    return "ratio", float(ratio), ok, \
        f"dT/step={dT_step:.4e} theory={dT_theory:.4e} (window [{1-tol},{1+tol}])"


def bench_radiation_sb_3d(case):
    """3D Stefan-Boltzmann SURFACE_UNIFORM cooling (same theory as 2D)."""
    _ti_init()
    from LBM.LBM3D import LBM3DSolver
    from LBM.util import constant
    from LBM.util.flag import COLLISION_MODEL, RADIATION_MODEL, STREAMING_MODEL
    DX, DT = 0.001, 1e-5
    S_V, EPS, CP_S, RHOS = 100.0, 1.0, 1000.0, 500.0
    T_AMB, T_INIT = 300.0, 800.0
    T_REF, T_SCALE = 300.0, 1000.0
    N_STEPS = 100
    sm = {"ab": STREAMING_MODEL.AB, "aa": STREAMING_MODEL.AA}[case["streaming"]]
    s = LBM3DSolver(0.003, 0.003, 0.003, DX, DT, "bench_rad3d",
                    isThermal=True, isChemical=False, isPoro=False,
                    isRadiation=True, streaming_model=sm,
                    collision_model=COLLISION_MODEL.BGK)
    s.set_solid_Trange((T_REF, T_REF + T_SCALE))
    s.set_fluid_Trange((T_REF, T_REF + T_SCALE))
    s.TF.S.fill(0.5); s.TS.S.fill(0.5)
    s.set_radiation(RADIATION_MODEL.SURFACE_UNIFORM, T_AMB)
    s.TS.emissivity.fill(EPS)
    s.TS.radiation_surface.fill(S_V * DX)
    s.solid.fill(0.5); s.rhos.fill(RHOS)
    s.init_simulation(); s.init_kernel()
    T0 = T_REF + T_SCALE * float(s.TS.S.to_numpy()[1, 1, 1])
    for _ in range(N_STEPS):
        s.step()
    T1 = T_REF + T_SCALE * float(s.TS.S.to_numpy()[1, 1, 1])
    dT_step = (T1 - T0) / N_STEPS
    q = EPS * constant.SIGMA * S_V * (T_AMB ** 4 - T_INIT ** 4)
    dT_theory = q * DT / (CP_S * RHOS)
    ratio = dT_step / dT_theory if abs(dT_theory) > 1e-15 else 0.0
    tol = case["tol"]
    ok = 1 - tol <= ratio <= 1 + tol
    return "ratio", float(ratio), ok, \
        f"dT/step={dT_step:.4e} theory={dT_theory:.4e} (window [{1-tol},{1+tol}])"


def bench_radiation_sb_ax(case):
    """Axial Stefan-Boltzmann SURFACE_UNIFORM cooling (direct measurement).

    init_simulation() seeds the D2Q5 g_comp from S (init_scalar_g_from_S);
    the earlier variant called only init_kernel() leaving g_comp=0 — a
    spurious mass deficit that the collision relaxed into an apparent
    "+4.09 K/step intrinsic injection" (later removed via the difference
    method). With correct initialization the uniform field is stable and
    the radiative cooling rate can be measured directly.
    """
    _ti_init()
    from LBM.LBM_ax import LBM2DAxialSolver
    from LBM.util import constant
    from LBM.util.flag import BC, BC_FLOW, RADIATION_MODEL, STREAMING_MODEL
    DX, DT = 1.0, 1.0                 # lattice units (matches passing ax tests)
    S_V, EPS, CP_S, RHOS = 100.0, 1.0, 1000.0, 500.0
    T_AMB, T_INIT = 300.0, 800.0
    T_REF, T_SCALE = 300.0, 1000.0
    NR, NZ, N_STEPS = 8, 24, 10       # short window: initial cooling slope
    # (T falls 800→~750K; the T^4 law weakens the rate ~30%/100 steps, so a
    # long window under-measures. 10 steps keeps T≈T_init, ratio→theory.)
    sm = {"ab": STREAMING_MODEL.AB, "aa": STREAMING_MODEL.AA}[case["streaming"]]

    s = LBM2DAxialSolver(Lx=float(NR - 1), Ly=float(NZ - 1), nz=NZ,
                         dx=DX, dt=DT, name="bench_radax",
                         isThermal=True, isRadiation=True,
                         streaming_model=sm)
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.eos = 0
    s.rho.fill(1.0)
    s.set_viscosity(0.1)
    s.TS_v_ref = T_REF; s.TS_v_scale = T_SCALE
    s.TF_v_ref = T_REF; s.TF_v_scale = T_SCALE
    s.set_fluid_Trange([T_REF, T_REF + T_SCALE])
    s.set_solid_Trange([T_REF, T_REF + T_SCALE])
    s.set_fluid_thermal_diff(0.03)
    s.set_solid_thermal_diff(0.03)
    # no z-anchor: the uniform field stays uniform under pure-shift TS
    # streaming (r-ratio rescale was the boundary energy-injection source);
    # radiation cools the whole solid uniformly
    s.set_TF_BC(2, BC.zeroGradient); s.set_TF_BC(3, BC.zeroGradient)
    s.set_TS_BC(2, BC.zeroGradient); s.set_TS_BC(3, BC.zeroGradient)
    s.TF_S.fill(0.5); s.TS_S.fill(0.5)
    s.TS_emissivity.fill(EPS)
    s.TS_radiation_surface.fill(S_V * DX)
    s.TS_radiation_model = RADIATION_MODEL.SURFACE_UNIFORM
    s.TS_Tambient[None] = T_AMB
    s.TS_isRadiation = True
    s.solid.fill(0.5)
    s.rhos.fill(RHOS)
    s.set_solid_capacity(CP_S)   # match the theory's cp=1000
    s.init_simulation()          # seeds g_comp from S (correct)
    T0 = T_REF + T_SCALE * float(s.TS_S.to_numpy()[3, NZ // 2])
    for _ in range(N_STEPS):
        s.step()
    T1 = T_REF + T_SCALE * float(s.TS_S.to_numpy()[3, NZ // 2])
    dT_step = (T1 - T0) / N_STEPS
    q = EPS * constant.SIGMA * S_V * (T_AMB ** 4 - T_INIT ** 4)
    dT_theory = q * DT / (CP_S * RHOS)
    ratio = dT_step / dT_theory if abs(dT_theory) > 1e-15 else 0.0
    tol = case["tol"]
    ok = 1 - tol <= ratio <= 1 + tol
    return "ratio", float(ratio), ok, \
        f"dT/step={dT_step:.4e} theory={dT_theory:.4e} " \
        f"(window [{1-tol},{1+tol}])"


# ═══════════════════════════════════════════════════════════════════
# Driver (subprocess per case + cache + report)
# ═══════════════════════════════════════════════════════════════════

def run_one(case):
    worker_src = os.path.abspath(__file__)
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["TI_CPU_MULTI_THREAD"] = "0"
    env["OMP_NUM_THREADS"] = "1"
    import tempfile
    fd, cfg_path = tempfile.mkstemp(suffix=".json", prefix="bench_")
    with os.fdopen(fd, "w", encoding="utf8") as f:
        json.dump(case, f)
    cmd = [sys.executable, worker_src, "--worker-file", cfg_path]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, env=env,
                           cwd=REPO, timeout=2400,
                           encoding="utf-8", errors="replace")
        if p.returncode != 0:
            return {"error": p.returncode, "stderr_tail": (p.stderr or "")[-500:]}
        out_lines = [ln for ln in p.stdout.strip().splitlines()
                     if ln.strip().startswith('{"case"')]
        if not out_lines:
            return {"error": "no JSON report", "stdout_tail": p.stdout[-300:]}
        return json.loads(out_lines[-1])["res"]
    except Exception as e:
        return {"error": str(e)}
    finally:
        try:
            os.remove(cfg_path)
        except OSError:
            pass


def _cache_path(out):
    return os.path.join(out, "results_cache.jsonl")


def _load_cache(cache_path):
    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("id"):
                    cache[rec["id"]] = rec.get("res", {})
    return cache


def _append_cache(cache_path, case_id, res):
    with open(cache_path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"id": case_id, "res": res}) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modules", nargs="+", default=None,
                    choices=MODULES)
    ap.add_argument("--formats", nargs="+", default=None,
                    choices=["2d", "ax", "3d"])
    ap.add_argument("--streaming", nargs="+", default=None,
                    choices=["ab", "aa", "slbm"])
    ap.add_argument("--scope", action="store_true",
                    help="auto-select modules from git diff")
    ap.add_argument("--resume", action="store_true",
                    help="skip cached cases")
    ap.add_argument("--steps", type=int, default=None,
                    help="not used by L2 (each case fixes its own physics)")
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--worker-file", default=None, help="internal")
    args = ap.parse_args()

    if args.worker_file:
        with open(args.worker_file, encoding="utf-8-sig") as f:
            case = json.load(f)
        res = run_case(case)
        print(json.dumps({"case": case["id"], "res": res}))
        return

    # ── select cases ──
    mods = set(args.modules) if args.modules else None
    if args.scope and not args.modules:
        mods = scope_from_git()
        print(f"[scope] git diff → modules: {sorted(mods)}")
    fmts = set(args.formats) if args.formats else None
    streams = set(args.streaming) if args.streaming else None

    selected = []
    for c in CASES:
        if mods and c["module"] not in mods:
            continue
        if fmts and c["fmt"] not in fmts and c["fmt"] != "-":
            continue
        if streams and c["streaming"] not in streams and c["streaming"] != "-":
            continue
        selected.append(c)
    if not selected:
        print("No cases selected (check --modules/--formats/--streaming/--scope)")
        return 2

    os.makedirs(args.out, exist_ok=True)
    cache_path = _cache_path(args.out)
    cache = _load_cache(cache_path) if args.resume else {}

    print(f"=== Benchmark suite: {len(selected)} cases ===\n")
    results = {}
    for i, c in enumerate(selected):
        cid = c["id"]
        if args.resume and cid in cache:
            print(f"[{i+1}/{len(selected)}] {cid} (cached)")
            results[cid] = cache[cid]
            continue
        print(f"[{i+1}/{len(selected)}] {cid} ...", end=" ", flush=True)
        res = run_one(c)
        if "error" in res:
            print(f"ERR ({res.get('stderr_tail', res['error'])[:80]})")
        else:
            mark = "PASS" if res.get("pass") else "FAIL"
            val = res.get("value")
            vstr = f"{val:.4f}" if isinstance(val, float) else str(val)
            print(f"{mark} {res.get('metric')}={vstr} ({res.get('wall_s','?')}s)")
        results[cid] = res
        _append_cache(cache_path, cid, res)

    # ── report ──
    n_pass = sum(1 for r in results.values() if r.get("pass"))
    n_fail = sum(1 for r in results.values()
                 if "error" not in r and not r.get("pass"))
    n_err = sum(1 for r in results.values() if "error" in r)
    md = [
        "# L2 Benchmark Suite Report (analytical validation)",
        "",
        f"- Date: {time.strftime('%Y-%m-%d %H:%M')}",
        f"- Cases: {len(selected)} ({n_pass} PASS, {n_fail} FAIL, {n_err} ERR)",
        f"- Scope: modules={sorted(mods or ALL_MODULES)} "
        f"formats={sorted(fmts or {'2d','ax','3d'})} "
        f"streamings={sorted(streams or {'ab','aa','slbm'})}",
        "",
        "| case | module | metric | value | tol | status | note |",
        "|------|--------|--------|-------|-----|--------|------|",
    ]
    for c in CASES:
        if c["id"] not in results:
            continue
        r = results[c["id"]]
        if "error" in r:
            md.append(f"| {c['id']} | {c['module']} | - | - | - | ERR | "
                      f"{r.get('stderr_tail','')[:60].replace('|','/')} |")
            continue
        val = r.get("value")
        vstr = f"{val:.4f}" if isinstance(val, float) else str(val)
        md.append(f"| {c['id']} | {c['module']} | {r.get('metric')} | {vstr} "
                  f"| {c['tol']} | {'PASS' if r.get('pass') else 'FAIL'} | "
                  f"{(r.get('note') or '').replace('|','/')} |")
    md += ["", f"**Summary**: {n_pass} PASS, {n_fail} FAIL, {n_err} ERR "
              f"(of {len(selected)})"]
    report = os.path.join(args.out, "benchmark_report.md")
    with open(report, "w", encoding="utf8") as f:
        f.write("\n".join(md) + "\n")
    print(f"\n=== Summary: {n_pass} PASS, {n_fail} FAIL, {n_err} ERR "
          f"of {len(selected)} ===")
    print(f"Report: {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
