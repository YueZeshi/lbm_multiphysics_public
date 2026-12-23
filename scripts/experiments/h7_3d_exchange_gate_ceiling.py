"""vv_ladder H7 腿（test_porous_still_exchanges）判据标定探针（§28.9 第二条）。

旧门 `TS_max > 0.02` 归一 = 20 K 温升；本探针给出该夹具的**解析上限**
（两容量平衡温升）与实测轨迹 + 能量闭合，证明 0.02 在本夹具**构造上不可达**。
精度 = taichi 默认 float32（与测试一致）。

运行：`PYTHONPATH=src .venv/Scripts/python.exe scripts/experiments/h7_3d_exchange_gate_ceiling.py`
（原为 `_tmp/probe_h7_gate_calibration.py`， 迁入）。
"""
import os

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["TI_CPU_MULTI_THREAD"] = "0"
import numpy as np
import taichi as ti

ti.init(arch=ti.cpu)
from LBM.LBM3D import LBM3DSolver
from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

T_F0, T_S0 = 1100.0, 300.0
CP_F = CP_S = 1500.0
RHOS = 400.0
SPAN = 1000.0            # Trange [300, 1300]
CHECK = (1, 2, 3, 5, 10, 30)


def run(solid_value, steps=30):
    s = LBM3DSolver(6.0, 4.0, 4.0, 1.0, 1.0, f"h7c_{solid_value}",
                    isThermal=True, isChemical=False,
                    streaming_model=STREAMING_MODEL.AB,
                    collision_model=COLLISION_MODEL.BGK)
    s.set_fluid_Trange([300.0, 1300.0])
    s.set_solid_Trange([300.0, 1300.0])
    s.set_fluid_thermal_diff(0.01)
    s.set_solid_thermal_diff(0.01)
    s.set_fluid_capacity(CP_F)
    s.set_solid_capacity(CP_S)
    s.init_simulation()
    for face in range(6):
        s.set_BC(face, BC_FLOW.periodic)
    s.solid.fill(solid_value)
    s.rhos.fill(RHOS)
    s.TF.S.fill((T_F0 - 300.0) / SPAN)
    s.TS.S.fill(0.0)
    s.TS.exchangeCoef.fill(100.0)
    s.TS.exchangeSurface.fill(100.0)
    s.init_kernel()
    rows = []
    for n in range(1, steps + 1):
        s.step()
        if n not in CHECK:
            continue
        ts = s.TS.S.to_numpy()
        tf = s.TF.S.to_numpy()
        rho = s.rho.to_numpy()
        T_S = 300.0 + ts * SPAN
        T_F = 300.0 + tf * SPAN
        dE_s = float(np.mean(CP_S * RHOS * (T_S - T_S0)))
        dE_f = float(np.mean(CP_F * rho * (T_F - T_F0)))
        rows.append((n, float(ts.max()), float(tf.mean()), dE_s, dE_f,
                     (dE_s + dE_f) / abs(dE_s) if dE_s else 0.0,
                     float(np.mean(rho))))
    return rows


print(f"kernel 口径: c_f = cp_f*rho (无 eps 加权), c_s = cp_s*rhos = "
      f"{CP_S*RHOS:.3e};  两容量平衡 T_inf = "
      f"{(CP_F*T_F0 + CP_S*RHOS*T_S0)/(CP_F + CP_S*RHOS):.6f} K")
ceil_norm = (CP_F * (T_F0 - T_S0) / (CP_F + CP_S * RHOS)) / SPAN
print(f"解析 TS 归一上限 = {ceil_norm:.8f}  (旧门 0.02 = 20 K 由此判不可达)")
for sv in (0.9, 1.0, 0.5):
    for n, tsm, tfm, des, def_, cl, rm in run(sv):
        print(f"  solid={sv:<4g} n={n:<3d} TS_max={tsm:.8f} TF_mean={tfm:.8f} "
              f"dE_s={des:+.6e} dE_f={def_:+.6e} closure={cl:+.2e} mean(rho)={rm:.6f}")
