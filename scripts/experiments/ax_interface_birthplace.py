"""低 β 界面失稳的出生地判据探针（问题①试验腿，）。

背景：`ax_interface_eigenmode.py` 的线性化径向算子在**全部**实测爆炸腿上给出
σ_max < 0（连续 1D 界面问题中性/稳定；解析涡片极限 σ = −ik(V₁+V₂)/2 纯虚）。
首轮 ball 腿实测（同日）：σ(200-500)=2.184e-3 与归档逐位一致，但末段结构 =
轴行 i=0-1 上的 z-Nyquist 网格尺度棋盘，首个 NaN 在球内轴行 (0,167)——
不是从噪声指数生长的全局模，而是「基底漂移 → 轴行网格尺度模突然爆发」。

本探针（一条命令一腿；monkeypatch A/B 必须分进程，见 low_darcy 探针头注）：
  ball         球夹具基线（darcy=0）：每 25 步记  ρ_axis.min / |v|_axis.max /
               |u_r| 的界面带与轴行分量、z-Nyquist 幅值（轴行 vs 界面带）；
               末段（≥0.85 NaN 步）每 5 步；NaN 格坐标 + 末三个检查点的
               k 谱与径向剖面。
  offaxis      球心抬到 r=16dx（照炸腿，09-25 已知）：NaN 出生地随球移吗？
  tube         齐次管 + 径向 ε 台阶：周期 z + 体力、无球、无进出口。
               特征值工具预测 1500 步干净；若爆炸 ⇒ 1D 连续分析不完整。
  tube_sphere  球 + 周期 z + 体力（去进出口）：分辨入口发展段 vs 球 2D 基态。
"""
import logging
import sys
from pathlib import Path

import numpy as np
import taichi as ti

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
logging.basicConfig(level=logging.CRITICAL)

from ruamel.yaml import YAML  # noqa: E402

from LBM.config._config_loader import normalise_numeric_strings  # noqa: E402
from LBM.run.runner import SimulationRunner  # noqa: E402

ti.init(arch=ti.cpu, offline_cache=True)

CFG = ROOT / "configs" / "_vv_darcy_scan_base.yaml"
A_LU = 8.0            # 球/界面半径（格）
STEPS = 1500


def build_leg(mode, u_in=5e-3, nu_lu=0.1, porosity=0.05, darcy=0.0,
              r_center=0.0):
    cfg = YAML().load(open(CFG, encoding="utf-8"))
    sp = cfg["initialCondition"]["solid"]["sphere"]
    sp["darcy"] = darcy
    sp["porosity"] = porosity
    cfg["geometry"]["sphere"]["center"] = [r_center, 1.6e-3, 0.0]
    cfg["flowProperties"]["viscosity"]["value"] = nu_lu * 1e-5  # ν_lu=v·dt/dx²
    cfg["timeControl"]["endTime"] = STEPS * cfg["timeControl"]["DT"]
    cfg["outputControl"]["vtk"]["interval"] = 1e30
    cfg["outputControl"]["log"]["interval"] = 1e30
    # yaml 为 units: si：入口速度写物理量（dx=dt=1e-5 ⇒ 数值与 LU 相同）
    cfg["boundaryCondition"]["down"]["flow"]["velocity"] = [0.0, u_in * 1e-5 / 1e-5]
    if mode in ("tube", "tube_sphere"):
        # 周期 z + 体力；β=0 泊肃叶解析 U(r)=F(Rw²−r²)/4ν，标定界面外侧 U=u_in
        for face in ("down", "up"):
            cfg["boundaryCondition"][face]["flow"] = {"type": "periodic"}
        rw, r_int = 40.0, 8.5
        force = u_in * 4.0 * nu_lu / (rw * rw - r_int * r_int)
        # yaml 为 units: si：体力按 a_si = a_lu·dx/dt² 换算（dx=dt=1e-5 ⇒ 数值同）
        force_si = force * 1.0e-5 / (1.0e-5 ** 2)
        cfg["flowProperties"]["bodyForce"] = {"x": 0.0, "y": float(force_si)}
    if mode == "tube":
        cfg["geometry"]["sphere"]["radius"] = 1.0e-12  # 无球；ε 台阶由本脚本盖章
    cfg, _ = normalise_numeric_strings(cfg)
    runner = SimulationRunner(cfg, logging.getLogger("probe"))
    runner._load_all()
    runner._load_initial(None)
    lb = runner.lb
    if mode == "tube":
        solid = np.zeros((lb.flow.LBM.nr, lb.flow.LBM.nz), dtype=np.float32)
        solid[: int(A_LU), :] = 1.0 - porosity
        lb.flow.LBM.solid.from_numpy(solid)
    lb.init_simulation()
    return lb


def nyq_amp(field2d):
    """z-Nyquist 幅值（|半行和差|/2 —— 网格尺度棋盘的逐位稳定读数）。"""
    return float(np.abs(field2d[:, 0::2] - field2d[:, 1::2]).mean())


mode = sys.argv[1] if len(sys.argv) > 1 else "ball"
lb = build_leg(mode)
nr = lb.flow.LBM.nr
icore = int(A_LU)  # 界面内侧最后一行 (i=7)；界面带 = 7..9
ZMID = 160         # 球心 z（格）
A = int(A_LU)

rows = []
last = {}
SPEC_STEPS = (350, 500, 650, 800)
nan_at = 0
nan_cell = None
for step in range(1, STEPS + 1):
    lb.step()
    v = lb.v.to_numpy()
    rho = lb.rho.to_numpy()
    if not np.isfinite(v).all():
        nan_at = step
        idx = np.argwhere(~np.isfinite(v).all(axis=2))[0]
        nan_cell = (int(idx[0]), int(idx[1]))
        break
    aur = np.abs(v[:, :, 0])
    rec = dict(
        step=step,
        ur_max=float(aur.max()),
        ur_axis=float(aur[:2].max()),
        ur_core=float(aur[:icore].max()),
        ur_int=float(aur[icore - 1:icore + 2].max()),
        rho_axis=float(rho[:2].min()),
        rho_min=float(rho.min()),
        nyq_axis=nyq_amp(v[:2, :, 0]),
        nyq_int=nyq_amp(v[icore - 1:icore + 2, :, 0]),
        vabs_max=float(np.abs(v).max()),
    )
    stride = 5 if (nan_at == 0 and step > 600 and rec["ur_max"] > 0.02) else 25
    if step % stride == 0 or step <= 10:
        rows.append(rec)
    if step in SPEC_STEPS:
        i0, j0 = np.unravel_index(np.argmax(aur), aur.shape)
        urf = v[:, :, 0]
        core_spec = np.abs(np.fft.rfft(urf[:icore], axis=1)).mean(axis=0)
        kdom = int(np.argmax(core_spec[1:]) + 1)
        band = slice(int(j0) - 12, int(j0) + 12)
        zprof = urf[:, j0].copy()
        rprof = np.abs(urf[:, ZMID - A:int(ZMID) + A]).mean(axis=1)
        last[f"spec@{step}"] = dict(
            argmax=(int(i0), int(j0)), kdom=kdom,
            zprof=[float(x) for x in zprof[max(0, int(j0) - 14):int(j0) + 15]],
            rprof=[float(x) for x in rprof[:16]])

fit = [r for r in rows if 200 <= r["step"] <= 500]
sigma = (np.polyfit([r["step"] for r in fit],
                    np.log([r["ur_max"] + 1e-30 for r in fit]), 1)[0]
         if len(fit) >= 3 else float("nan"))

print(f"leg={mode}  NaN@{nan_at or 'clean'}  sigma(200-500)={sigma:.3e}")
print(f"{'step':>6} {'ur_max':>9} {'ur_axis':>9} {'ur_core':>9} {'ur_int':>9} "
      f"{'rho_ax':>8} {'rho_min':>8} {'nyq_ax':>9} {'nyq_int':>9} {'|v|':>8}")
for r in rows[:: max(1, len(rows) // 40)] + ([rows[-1]] if rows else []):
    print(f"{r['step']:6d} {r['ur_max']:9.2e} {r['ur_axis']:9.2e} "
          f"{r['ur_core']:9.2e} {r['ur_int']:9.2e} {r['rho_axis']:8.4f} "
          f"{r['rho_min']:8.4f} {r['nyq_axis']:9.2e} {r['nyq_int']:9.2e} "
          f"{r['vabs_max']:8.3f}")

# 末检查点：z-k 谱 + 径向剖面（轴行与界面带各一）
v = lb.v.to_numpy()
for key in sorted(last):
    if key.startswith("spec@"):
        s = last[key]
        print(f"{key}: argmax(i,j)={s['argmax']} k_dom(core)={s['kdom']}")
        print(f"    radial<equator band>[0:16] = "
              f"{['%.2e' % x for x in s['rprof']]}")
        print(f"    z-profile at j_argmax ±14 = "
              f"{['%.2e' % x for x in s['zprof']]}")
if np.isfinite(v).all():
    urf = v[:, :, 0]
    for tag, sl in (("axis(i=0)", slice(0, 1)),
                    ("interface(i=7-9)", slice(icore - 1, icore + 2))):
        spec = np.abs(np.fft.rfft(urf[sl], axis=1)).mean(axis=0)
        kdom = int(np.argmax(spec[1:]) + 1)
        print(f"k-spectrum {tag}: k_dom={kdom}  "
              f"top3={sorted(np.argsort(spec[1:])[-3:] + 1, reverse=False)}")
    if nan_at:
        print(f"first NaN cell (i,j) = {nan_cell}  (i: 0=axis 39=wall, "
              f"interface i~8, sphere z 152..168)")
