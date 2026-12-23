"""Read-only planner for the variable-D(r,T) Bessel convergence matrix (group C).

Purpose: emit the dx/dt matrix, polynomial k(T) coefficients and stability
metrics for a FUTURE CPU-only validation of position/temperature-dependent
thermal diffusivity on the closed-axisymmetric Bessel box. This script does
NOT import the solver, does NOT run any case, and does NOT touch the GPU.

Usage (repo root):
  python scripts/experiments/varD_bessel_convergence_plan.py [--emit]

With --emit it writes configs/gpu_preanalysis_2026-12-03/varD_bessel_matrix.json
(next to the pre-analysis note; never overwrites existing Bessel results in
_tmp/bessel_closure_2026-12-03/).
"""
import json
import math
import pathlib
import sys

# Closed-box setup, identical to _tmp/bessel_closure_2026-12-03/final_common_t.py
R = 0.02
D0 = 1.0e-4
NZ = 4
J11 = 3.8317059702075125
LAM = J11 / R
TAU = 1.0 / (D0 * LAM * LAM)
T_END = 0.544
TRANGE = (250.0, 2300.0)
S_BASE = 0.5
AMP = 0.2           # spatial self-convergence leg (variable D)
AMP_WEAK = 0.02     # temporal-order leg (near-constant D, isolates time error)
CP = 1000.0         # constant fluid capacity of the k(T) comparison legs
RHO = 1.0
BETA = 2.0e-4       # d ln D / d T, chosen small enough to keep d_lu < 0.25
T_REF = TRANGE[0] + S_BASE * (TRANGE[1] - TRANGE[0])

# k(T) = c0 + T*(c1 + T*(c2 + T*(c3 + T*c4))) with cp*rho constant
K_COEF = [D0 * CP * RHO * (1.0 - BETA * T_REF), D0 * CP * RHO * BETA, 0.0, 0.0, 0.0]
T_LO = TRANGE[0] + (S_BASE - AMP) * (TRANGE[1] - TRANGE[0])
T_HI = TRANGE[0] + (S_BASE + AMP) * (TRANGE[1] - TRANGE[0])
D_LO = D0 * (1.0 + BETA * (T_LO - T_REF))
D_HI = D0 * (1.0 + BETA * (T_HI - T_REF))


def leg(dx, dt, tag):
    d_lu = D_HI * dt / dx ** 2
    return dict(tag=tag, dx_mm=dx * 1000.0, dt_s=dt,
                n_steps=int(round(T_END / dt)), n_r=int(round(R / dx)),
                n_z=NZ, d_lu_at_Dmax=round(d_lu, 6), m=int(math.ceil(4.0 * d_lu)))


# Two groups, mirroring the existing constant-D Bessel review but with DERIVED k(T).
# Fixed DT/DX^2 = 2000 s/m^2 (matches the archived spatial group exactly).
SPATIAL = [leg(2e-3, 8e-3, "V_S2"), leg(1e-3, 2e-3, "V_S1"), leg(5e-4, 5e-4, "V_S05")]
# Fixed DT = 5e-4 s; V_F05 at dx=0.5 mm is the same leg as V_S05 -> reuse it.
TIME = [leg(2e-3, 5e-4, "V_F2"), leg(1e-3, 5e-4, "V_F1"), leg(5e-4, 5e-4, "V_S05 (reuse)")]

PLAN = dict(
    purpose="Validate order of accuracy of the axisymmetric scalar kernel when "
            "thermal diffusivity varies with temperature, D(T)=k(T)/(cp*rho), "
            "using the existing DERIVED + POLYNOMIAL conductivity path (no source edits).",
    what_is_verified=[
        "Space order of the per-cell/per-face variable-D diffusion closure at fixed DT/DX^2.",
        "Space order at fixed DT (no substep contamination: m=1 for every leg).",
        "Time order isolated with a weak-amplitude leg where D(T) is almost constant.",
        "Regression: beta=0 (constant k) must reproduce the archived constant-D Bessel E2/Einf.",
        "Clamp counters must remain zero (Neumann closed box, S in [0.3,0.7]).",
    ],
    acceptance=[
        "beta=0: E2 = 1.69352e-3 / 3.12097e-4 / 5.70324e-5 for dx=2/1/0.5 mm "
        "within 5e-3 relative (f32 reproducibility of the archived run).",
        "beta=2e-4: Richardson p_x from E2 between neighbouring grids in [1.7, 2.3] "
        "for BOTH the fixed-ratio and fixed-DT groups.",
        "All legs m=1 (d_lu_max < 0.25); fusion/substep clamp counts = 0.",
        "Time order from eigenmode decay rate on the weak-amplitude leg: p_t in [0.7, 1.4].",
        "No claim of an analytic solution for variable D: convergence is self-convergence "
        "against the fine-grid solution interpolated to common r_i=(i+0.5)dx.",
    ],
    setup=dict(R_m=R, D0_m2s=D0, n_z=NZ, j_1_1=J11, lambda_1_over_m=LAM,
               tau_s=round(TAU, 10), t_end_s=T_END, Trange=list(TRANGE),
               S_base=S_BASE, amp=AMP, amp_weak=AMP_WEAK, cp=CP, rho=RHO,
               beta_per_K=BETA, T_ref_K=T_REF, T_range_K=[T_LO, T_HI],
               D_range_m2s=[D_LO, D_HI], k_poly=K_COEF),
    driver_recipe=[
        "ti.init(arch=ti.cpu); LBM2DAxialSolver(Lx=(nr-1)*dx, Ly=NZ*dx, nz=NZ, "
        "dx=dx, dt=dt, isThermal=True, streaming_model=AB, collision_model=BGK)",
        "s.set_fluid_Trange(list(Trange)); s.set_fluid_capacity(cp); "
        "s.set_fluid_conductivity_poly(k_poly); s.set_fluid_thermal_diff_derived()",
        "s.bc=[BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]; "
        "set_TF_BC(f, BC.zeroGradient) for f in range(4); rho=1, v=0",
        "TF_S = repeat((0.5 + amp*j0(lambda*r_i))[:,None], NZ) BEFORE init_simulation()",
        "step n_steps times; report E2/Einf against the fine-grid reference "
        "(or the analytic exp(-D0*lambda^2*t) when beta=0), clamp rates, d_lu.",
    ],
    fixed_DT_over_DX2=SPATIAL, fixed_DT=TIME,
    note="Beta=0 regression and all legs run on CPU, single thread; "
         "never start them while the GPU leg is active.",
)


def main():
    emit = "--emit" in sys.argv[1:]
    print("variable-D Bessel convergence plan (planning only; no solver, no GPU)")
    print("tau=%.9g s  t_end=%.9g s  dlu_max spatial=%.6g  dlu_max fixedDT=%.6g" %
          (TAU, T_END, max(x["d_lu_at_Dmax"] for x in SPATIAL),
           max(x["d_lu_at_Dmax"] for x in TIME)))
    print("k_poly=", ["%.9g" % v for v in K_COEF],
          " D range=", ["%.9g" % D_LO, "%.9g" % D_HI])
    for tag, group in (("fixed DT/DX^2", SPATIAL), ("fixed DT", TIME)):
        print(tag)
        for c in group:
            print("  %-14s dx=%g mm dt=%g s n=%d d_lu=%.6g m=%d" %
                  (c["tag"], c["dx_mm"], c["dt_s"], c["n_steps"],
                   c["d_lu_at_Dmax"], c["m"]))
    if emit:
        out = pathlib.Path(__file__).resolve().parents[2] / "configs" / "gpu_preanalysis_2026-12-03"
        out.mkdir(parents=True, exist_ok=True)
        p = out / "varD_bessel_matrix.json"
        p.write_text(json.dumps(PLAN, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        print("emitted", p)


if __name__ == "__main__":
    main()
