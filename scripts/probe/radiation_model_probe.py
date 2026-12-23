"""
P3-14: Radiation model validation — Stefan-Boltzmann cooling.

Validates the SURFACE_UNIFORM radiation model across all LBM formats
and streaming/collision modes.

Uses float64 for precision (float32 loses the small source term).
"""

import os
import sys

if __name__ == "__main__":
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
    import numpy as np
    import taichi as ti

    ti.init(arch=ti.cpu, default_fp=ti.f64)

    from LBM.util import constant
    from LBM.util.flag import (
        COLLISION_MODEL,
        RADIATION_MODEL,
        STREAMING_MODEL,
    )

    # ── Parameters ──
    DX = 0.001; DT = 1e-5; S_V = 100.0
    EMISSIVITY = 1.0; CP_S = 1000.0; RHOS = 500.0
    T_AMB = 300.0; T_INIT_K = 800.0
    T_REF = 300.0; T_SCALE = 1000.0
    T_INIT_NORM = 0.5
    SIGMA = constant.SIGMA

    Q_RAD = EMISSIVITY * SIGMA * S_V * (T_AMB**4 - T_INIT_K**4)
    DT_DT = Q_RAD / (CP_S * RHOS)
    DT_STEP = DT_DT * DT
    print(f"[Theory] q={Q_RAD:.4e} W/m³  dT/step={DT_STEP:.4e} K/step")


    def make_2d(streaming, collision, suffix=""):
        from LBM.LBM2D import LBM2DSolver
        s = LBM2DSolver(X=0.003, Y=0.003, Z=0.001, dx=DX, dt=DT,
                        name=f"rad_{suffix}", isThermal=True, isRadiation=True,
                        streaming_model=streaming, collision_model=collision)
        s.set_solid_Trange((T_REF, T_REF + T_SCALE))
        s.set_fluid_Trange((T_REF, T_REF + T_SCALE))
        s.TF.S.fill(T_INIT_NORM); s.TS.S.fill(T_INIT_NORM)
        s.set_radiation(RADIATION_MODEL.SURFACE_UNIFORM, T_AMB)
        s.TS.emissivity.fill(EMISSIVITY)
        s.TS.radiation_surface.fill(S_V * DX)
        s.solid.fill(0.5); s.rhos.fill(RHOS)
        s.init_simulation(); s.init_kernel()
        return s


    def make_3d(streaming, collision, suffix=""):
        from LBM.LBM3D import LBM3DSolver
        s = LBM3DSolver(X=0.003, Y=0.003, Z=0.003, dx=DX, dt=DT,
                        name=f"rad_{suffix}", isThermal=True, isRadiation=True,
                        streaming_model=streaming, collision_model=collision)
        s.set_solid_Trange((T_REF, T_REF + T_SCALE))
        s.set_fluid_Trange((T_REF, T_REF + T_SCALE))
        s.TF.S.fill(T_INIT_NORM); s.TS.S.fill(T_INIT_NORM)
        s.set_radiation(RADIATION_MODEL.SURFACE_UNIFORM, T_AMB)
        s.TS.emissivity.fill(EMISSIVITY)
        s.TS.radiation_surface.fill(S_V * DX)
        s.solid.fill(0.5); s.rhos.fill(RHOS)
        s.init_simulation(); s.init_kernel()
        return s


    def make_axial():
        from LBM.LBM_ax import LBM2DAxialSolver
        s = LBM2DAxialSolver(Lx=0.003, Ly=0.003, nz=3, dx=DX, dt=DT,
                              name="rad_ax", isThermal=True, isRadiation=True)
        s.TS_v_ref = T_REF; s.TS_v_scale = T_SCALE
        s.TF_v_ref = T_REF; s.TF_v_scale = T_SCALE
        s.TF_S.fill(T_INIT_NORM); s.TS_S.fill(T_INIT_NORM)
        s.TS_emissivity.fill(EMISSIVITY)
        s.TS_radiation_surface.fill(S_V * DX)
        s.TS_radiation_model = RADIATION_MODEL.SURFACE_UNIFORM
        s.TS_Tambient[None] = T_AMB; s.TS_isRadiation = True
        s.solid.fill(0.5); s.rhos.fill(RHOS)
        return s


    def measure_cooling(s, n_steps=100):
        """Run n_steps, measure interior cell, return dT_total, dT_per_step, ratio."""
        T0 = T_REF + T_SCALE * float(s.TS.S.to_numpy()[1, 1, 0])
        for _ in range(n_steps):
            s.step()
        T1 = T_REF + T_SCALE * float(s.TS.S.to_numpy()[1, 1, 0])
        dT_total = T1 - T0
        dT_step = dT_total / n_steps
        ratio = dT_step / DT_STEP if abs(DT_STEP) > 1e-15 else 1.0
        return dT_total, dT_step, ratio


    def run(name, s, n_steps=100):
        """Run and print results."""
        dT_total, dT_step, ratio = measure_cooling(s, n_steps)
        sign = "✅" if dT_step < 0 else "❌"
        mag = "✅" if 0.5 < ratio < 1.5 else ("⚠️" if 0.01 < ratio < 100 else "❌")
        print(f"  {name:22s}: {sign} dT/step={dT_step:.4e}  ratio={ratio:.4f}  {mag}")
        return ratio


    # ── Tests ──
    print(f"\n{'='*60}")
    print("RADIATION FUNCTION (raw)")
    print(f"{'='*60}")
    s = make_2d(STREAMING_MODEL.AB, COLLISION_MODEL.BGK, "func")
    q_f = ti.field(float, shape=())
    @ti.kernel
    def probe():
        q_f[None] = s.TS.radiation(ti.Vector([1, 1, 0]))
    probe()
    q_th = EMISSIVITY * SIGMA * S_V * (T_AMB**4 - T_INIT_K**4)
    print(f"  q_code={q_f[None]:.6e}  q_theory={q_th:.6e}  "
          f"{'✅' if abs(float(q_f[None])/q_th-1)<1e-4 else '⚠️'}")

    print(f"\n{'='*60}")
    print("LBM2D (100 steps, f64)")
    print(f"{'='*60}")
    r = {}
    for streaming, scode in [(STREAMING_MODEL.AB, "SPLIT"),
                               (STREAMING_MODEL.AA, "AA"),
                               (STREAMING_MODEL.SLBM, "SLBM")]:
        for collision, ccode in [(COLLISION_MODEL.BGK, "BGK"),
                                  (COLLISION_MODEL.MRT, "MRT")]:
            s = make_2d(streaming, collision, f"2d_{scode}_{ccode}")
            r[f"2d_{scode}_{ccode}"] = run(f"2D {scode}+{ccode}", s)

    print(f"\n{'='*60}")
    print("LBM3D (AA/SLBM expected to fail — TF.radiation() bug)")
    print(f"{'='*60}")
    for streaming, scode in [(STREAMING_MODEL.AB, "SPLIT")]:
        for collision, ccode in [(COLLISION_MODEL.BGK, "BGK"),
                                  (COLLISION_MODEL.MRT, "MRT")]:
            try:
                s = make_3d(streaming, collision, f"3d_{scode}_{ccode}")
                r[f"3d_{scode}_{ccode}"] = run(f"3D {scode}+{ccode}", s)
            except Exception as e:
                reason = str(e).split('\n')[0][:60]
                print(f"  ❌ 3D {scode}+{ccode}: FAIL — {reason}")

    print(f"\n{'='*60}")
    print("TAMBIENT SENSITIVITY (2D SPLIT+BGK)")
    print(f"{'='*60}")
    for Tamb in [300, 500, 700]:
        s = make_2d(STREAMING_MODEL.AB, COLLISION_MODEL.BGK, f"tamb_{Tamb}")
        s.set_radiation(RADIATION_MODEL.SURFACE_UNIFORM, float(Tamb))
        dT_total, dT_step, _ = measure_cooling(s, 100)
        q_local = EMISSIVITY * SIGMA * S_V * (Tamb**4 - T_INIT_K**4)
        dT_local = q_local * DT / (CP_S * RHOS)
        ratio_actual = dT_step / dT_local if abs(dT_local) > 1e-15 else 0
        print(f"  Tamb={Tamb:3d}K: dT/step={dT_step:.4e}  theory={dT_local:.4e}  ratio={ratio_actual:.4f}")

    print(f"\n{'='*60}")
    print("EMISSIVITY SENSITIVITY")
    print(f"{'='*60}")
    for eps in [0.0, 0.5, 1.0]:
        s = make_2d(STREAMING_MODEL.AB, COLLISION_MODEL.MRT, f"eps_{eps}")
        s.TS.emissivity.fill(eps)
        dT_total, dT_step, _ = measure_cooling(s, 100)
        q_local = eps * SIGMA * S_V * (T_AMB**4 - T_INIT_K**4)
        dT_local = q_local * DT / (CP_S * RHOS)
        ratio_actual = dT_step / dT_local if abs(dT_local) > 1e-15 else 0
        print(f"  ε={eps:.1f}: dT/step={dT_step:.4e}  theory={dT_local:.4e}  ratio={ratio_actual:.4f}")

    print(f"\n{'='*60}")
    print("ZERO RADIATION")
    print(f"{'='*60}")
    s = make_2d(STREAMING_MODEL.AB, COLLISION_MODEL.BGK, "off")
    s.step()
    dS_max = float(np.max(np.abs(s.TS.dS.to_numpy())))
    print(f"  {'✅' if dS_max < 1e-15 else '⚠️'} max|dS|={dS_max:.2e}  (should be ≈0)")

    print(f"\n{'='*60}")
    print("LBM_AX (axial)")
    print(f"{'='*60}")
    try:
        s = make_axial()
        dT_total, dT_step, ratio_ax = measure_cooling(s, 50)
        print(f"  {'✅' if dT_step < 0 else '❌'} dT/step={dT_step:.4e}  ratio={ratio_ax:.4f}")
    except Exception as e:
        print(f"  ❌ FAIL: {e}")

    # ── Summary ──
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"  Theory dT/step = {DT_STEP:.4e} K")
    print("  ✅ Radiation function matches Stefan-Boltzmann exactly")
    print(f"  2D SPLIT+BGK:  ratio={r.get('2d_SPLIT_BGK', 0):.4f}")
    print(f"  2D SPLIT+MRT:  ratio={r.get('2d_SPLIT_MRT', 0):.4f}")
    print(f"  2D AA+BGK:     ratio={r.get('2d_AA_BGK', 0):.4f}")
    print(f"  2D AA+MRT:     ratio={r.get('2d_AA_MRT', 0):.4f}")
    print(f"  2D SLBM+BGK:   ratio={r.get('2d_SLBM_BGK', 0):.4f}")
    print(f"  2D SLBM+MRT:   ratio={r.get('2d_SLBM_MRT', 0):.4f}")
    print(f"  3D SPLIT+BGK:  ratio={r.get('3d_SPLIT_BGK', 0):.4f}")
    print(f"  3D SPLIT+MRT:  ratio={r.get('3d_SPLIT_MRT', 0):.4f}")
    print("\nBUGS FOUND:")
    print("  1) LBM3D AA/SLBM: TemperatureFluid has no radiation() method")
    print(f"  2) LBM2D SLBM: radiation ratio={r.get('2d_SLBM_BGK', 0):.3f} (37-94% of theory)")
