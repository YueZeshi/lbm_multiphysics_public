"""Run the 350mm full-physics case (or its flow-only baseline) and render the
coupled fields.  One process = one run + one PNG.

Usage:
  python scripts/experiments/run_qz350_full.py MODE STEPS [WALL_TEMP]
    MODE = flow | full
      flow : flow + porous only (matches stage-1 流场)
      full : flow + porous + temperature + radiation + chemistry/pyrolysis
    STEPS : number of lattice steps (endTime = STEPS*DT)
    WALL_TEMP : optional, override the right-wall thermal BC to fixedValue [K]
                (demo only: triggers near-wall ignition in a short window)

Fields read (see audit_ax_cases.py):
  lb.v (velocity), lb.rho, lb.TF_S / lb.TS_S (scaled T, T=300+S*2000),
  lb.species[i].S (FIX solid, kg/m3) / .raw_S (transport, kg/m3)
"""
import logging
import os
import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from LBM.config import load_config
from LBM.run.runner import SimulationRunner

CFG = os.environ.get("LBM_QZ_CFG", "configs/ax_qz350_ifc.yaml")
VIN = os.environ.get("LBM_QZ_VIN")  # optional inlet-velocity override [m/s]
MODE = sys.argv[1] if len(sys.argv) > 1 else "full"
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
WALL_TEMP = float(sys.argv[3]) if len(sys.argv) > 3 else None
DX = 5e-4            # 由 config 覆盖（见下方 DX = float(cfg[...])）
# 反归一化常数从 lb 现读（config Trange=[300,1300] → scale 1000；早先这里写死
# 2000 是把 800 K 的壁温印成 1300 K 的原因）。

logging.disable(logging.CRITICAL)
cfg = load_config(CFG)
cfg["basic"]["arch"] = "cpu"
# 阻力车道 A/B（实验仪器）：LBM_QZ_POROUS=darcy|darcy-high 只覆盖
# initialCondition 里所有多孔区的 porousModel，其余字段逐字不动，保证
# 两条腿严格只差阻力积分格式。不设该变量 = 完全沿用配置文件（生产/归档
# 行为不变）。canonical 全炉配置写的是 darcy，全轴灵敏度写的是 darcy-high，
# 这个开关让两者能在同一份配置上直接对拍。
_POROUS = os.environ.get("LBM_QZ_POROUS")
if _POROUS:
    if _POROUS not in ("darcy", "darcy-high"):
        raise SystemExit("LBM_QZ_POROUS must be darcy | darcy-high")
    # 真实路径是 initialCondition.solid.<zone>.porousModel（不是 initialCondition
    # 直属）。首版写错了层级，静默得到 "override 0 zones"，A/B 两条腿会跑成
    # 完全一样 —— 所以这里必须硬失败而不是只打印。
    _solid_zones = cfg.get("initialCondition", {}).get("solid", {})
    _nzones = 0
    for _zone in _solid_zones.values():
        if isinstance(_zone, dict) and "porousModel" in _zone:
            _zone["porousModel"] = _POROUS
            _nzones += 1
    if _nzones == 0:
        raise SystemExit(
            "[porous] no initialCondition.solid.* zone carried porousModel — "
            "refusing to run a silent no-op A/B")
    print(f"[porous] override {_nzones} zones -> {_POROUS}")
# 网格随 config 走（粗 0.5mm / 加密 0.25mm 共用这一个脚本）
DX = float(cfg["spaceControl"]["DX"])
RUN_ID = os.environ.get("LBM_QZ_RUN", "qz350_full")
# 图名用整个 RUN_ID（去掉 `qz350_` 前缀），**不要**只取最后一个 token：
# 旧写法 `RUN_ID.split('_')[-1]` 让 `qz350_bed_ramp20_6rxn_coarse` 与
# `qz350_bed_ramp20_3rxn_coarse` 都落到 `qz350_coarse_full.png`，后跑的静默
# 覆盖前跑的（2026-11-17 实测：3rxn 腿把已入库的 6rxn 图换掉了，差点误提交）。
_fsuf = "" if RUN_ID == "qz350_full" else f"{RUN_ID.removeprefix('qz350_')}_"
if MODE == "flow":
    cfg["module"]["temperature"] = False
    cfg["module"]["radiation"] = False
    cfg["module"]["chemistry"] = False
    cfg["basic"]["pyroMassSource"] = False
    cfg["basic"]["pyroMassSourceEnthalpy"] = False
    # Only flipping module.* is not enough: the loader still walks
    # thermalPropertiesFluid -> set_fluid_conductivity -> lb.tf, which touches
    # TF_S on a solver built without the temperature module (AttributeError).
    # Strip the section keys themselves so the config matches the enabled stack.
    for _k in ("thermalPropertiesFluid", "thermalPropertiesSolid",
               "radiationProperties", "chemicalProperties"):
        cfg.pop(_k, None)
    for _face in cfg.get("boundaryCondition", {}).values():
        for _k in ("thermalFluid", "thermalSolid", "chemical"):
            _face.pop(_k, None)
    for _k in ("thermal", "chemical"):
        cfg.get("initialCondition", {}).pop(_k, None)
elif MODE == "heat":
    cfg["module"]["chemistry"] = False
    cfg["basic"]["pyroMassSource"] = False
    cfg["basic"]["pyroMassSourceEnthalpy"] = False
if WALL_TEMP is not None and MODE != "flow":
    # Demo override: the production config ramps 300->800 K over ~2000 s, but a
    # bed of 24.5 mm radius needs R^2/alpha ~ 2800 s to light up, which is 5.6e6
    # lattice steps -- outside any demo budget. Raising the furnace temperature
    # is the only lever that shortens the *reaction* delay without faking the
    # transport: the radial diffusion profile stays exactly as solved.
    # The cone/bed radiative ambient ALWAYS tracks the wall (the user's ruling:
    # "锥面温度 = 边界条件环境温度(炉温)"), so both move together.
    cfg["boundaryCondition"]["right"]["thermalFluid"] = {
        "type": "fixedValue", "value": WALL_TEMP}
    cfg.setdefault("radiationProperties", {})["Tambient"] = WALL_TEMP
    print(f"[demo] wall = Tambient = {WALL_TEMP} K (production config: 800 K)")
# Ramp 升温：LBM_QZ_RAMP="start,rate,end" → 只 ramps 管壁（+ 辐射 Tambient）；
#            LBM_QZ_RAMP="s,r,e, s_in,r_in,e_in" → 同时 ramps 入口气相温度。
# rate 单位 K/s，end 是天花板（min(val,end)）。走库自带的 ramp 通道：
# 壁面/入口的 thermalFluid 用 type=ramp、辐射 Tambient 用 type=ramp，壁面与
# 辐射环境共用同一个 start/rate/end，保证"锥/床的辐射环境 = 炉温"这条口径在
# 升温过程中也成立（否则锥会被固定在初值上）。主循环里每步调
# runner._apply_ramps(lb)，它按 t_phys = tLattice*dt 线性推进并夹顶。
# 入口单独给一套曲线时，它只改入口气相温度（载气预热史），不影响辐射环境：
# 辐射环境属于炉子，物理上跟的是管壁，不是进气。
RAMP = os.environ.get("LBM_QZ_RAMP")
_ramp_specs = []
if RAMP and MODE != "flow":
    _v = [float(x) for x in RAMP.split(",")]
    if len(_v) not in (3, 6):
        raise SystemExit("LBM_QZ_RAMP needs 3 (wall) or 6 (wall,inlet) numbers")
    _s, _r, _e = _v[:3]
    cfg["boundaryCondition"]["right"]["thermalFluid"] = {
        "type": "ramp", "start": _s, "rate": _r, "end": _e, "unit": "K/s"}
    cfg.setdefault("radiationProperties", {}).update(
        {"type": "ramp", "start": _s, "rate": _r, "end": _e, "unit": "K/s"})
    _ramp_specs.append(("wall", _s, _r, _e, cfg["boundaryCondition"]["right"]))
    if len(_v) == 6:
        _si, _ri, _ei = _v[3:]
        cfg["boundaryCondition"]["down"]["thermalFluid"] = {
            "type": "ramp", "start": _si, "rate": _ri, "end": _ei, "unit": "K/s"}
        _ramp_specs.append(("inlet", _si, _ri, _ei, cfg["boundaryCondition"]["down"]))
    for _n, _a, _b, _c, _ in _ramp_specs:
        print(f"[ramp] {_n:5s}: {_a:.0f} K + {_b:g} K/s -> {_c:.0f} K "
              f"(ceiling at {(_c - _a) / _b:.0f} s)")
if VIN is not None:
    cfg["boundaryCondition"]["down"]["flow"]["velocity"] = [0.0, float(VIN), 0.0]
# 内边界气固界面（锥 = solid>=1）已经折进标准路径，**没有臂**（2026-11-15）：
# 固相里没有气相、界面按 q=h·A·(Tg−Ts)·dt 两面记账，恒开。归档四臂
# （wall/flux 的开关组合）只剩历史意义，`LBM_QZ_IFC` 不再被接受 —— 给出来就报错，
# 免得有人以为换了臂却跑的还是同一条。
if os.environ.get("LBM_QZ_IFC"):
    raise SystemExit(
        "[ifc] LBM_QZ_IFC 已退休：wall + 界面热流是标准路径，没有开关可切。"
        "要改界面换热系数用 LBM_QZ_IFC_H=<W/(m2K)>，要改内部固相温度口径用 "
        "LBM_QZ_IFC_TS=wallBC|none。")
_IFC_H = os.environ.get("LBM_QZ_IFC_H")
if _IFC_H and MODE != "flow":
    cfg.setdefault("flowProperties", {})["solidInterfaceH"] = float(_IFC_H)
    print(f"[ifc] h override = {float(_IFC_H):.4g} W/(m2 K)")
_IFC_TS = os.environ.get("LBM_QZ_IFC_TS")
if _IFC_TS and MODE != "flow":
    cfg.setdefault("flowProperties", {})["solidInteriorTemperature"] = _IFC_TS
    print(f"[ifc] solidInteriorTemperature = {_IFC_TS}")
# 入口**速度** ramp：LBM_QZ_RAMP_U="v0,rate,end"（m/s, m/s², m/s）
#   v(t) = min(v0 + rate*t, end)
# 为什么走 velocityProfile 而不是 bc_v：ax 的 `bc_v` 是 Python list，被
# `_z_flow_bc_point` 以 ti.static 下标读进内核 ⇒ 编译期常量，改它不生效。
# `v_bc_profile[face]` 是 ti.field，内核每步运行期读，是唯一可 ramp 的通道。
RAMPU = os.environ.get("LBM_QZ_RAMP_U")
_u_spec = None
if RAMPU:
    _u0, _ur, _ue = [float(x) for x in RAMPU.split(",")]
    _u_spec = (_u0, _ur, _ue)
    print(f"[rampU] {_u0*1e3:.3f} mm/s + {_ur*1e3:g} mm/s² -> {_ue*1e3:.3f} mm/s "
          f"(ceiling at {(_ue - _u0) / _ur if _ur else 0:.1f} s)")
if os.environ.get("LBM_QZ_NORAD"):
    cfg["module"]["radiation"] = False
# DT 覆盖：LBM_QZ_DT=<秒/步>。
#   只给"没有喉部收缩"的算例用（床段子算例 vmag max ~1e-2，而父配置把 DT 钉在
#   2.5e-4 是为了不让 24.5->4mm 收缩把喉部格点速度顶到可压性上限）。放大 DT 等
#   比例放大 u_lat / nu_lat / 标量 D_lat，所以**换 DT 必须重测稳定性和精度**，
#   不能当纯加速开关用。
_DT_ENV = os.environ.get("LBM_QZ_DT")
if _DT_ENV:
    _dt_new = float(_DT_ENV)
    print(f"[dt] DT override {cfg['timeControl']['DT']:g} -> {_dt_new:g} s"
          f"  (u_lat/nu_lat/D_lat all scale by x{_dt_new / float(cfg['timeControl']['DT']):g})")
    cfg["timeControl"]["DT"] = _dt_new
cfg["timeControl"]["endTime"] = STEPS * float(cfg["timeControl"]["DT"])
cfg["outputControl"]["vtk"]["interval"] = 1e9
cfg["outputControl"]["snapshot"]["interval"] = 1e9
cfg["outputControl"]["log"]["interval"] = 1e9

runner = SimulationRunner(cfg, logging.getLogger("run"))
runner.mode = "verify"
runner.restart_path = None
runner._load_all()
lb = runner.lb
runner._load_initial()
lb.init_simulation()

# ⚠ 「yml 写了 ramp」≠「ramp 真的在跑」。
# 配置里的 `thermalFluid: {type: ramp, ...}` 只是让 `_load_all()` 把
# ("TF", face, start, rate, end) 塞进 `runner.ramps`，并把该面设成
# fixedValue(start)；**每步推进**必须由主循环调 `runner._apply_ramps(lb)`。
# 这里原来写的是 `if RAMP:`（只看 LBM_QZ_RAMP 环境变量），于是"配置文件声明
# 了 ramp 但忘了设环境变量"= 边界永远钉在 start 值：2026-11-02 实测跑了
# 21 分钟、t=60s 全场仍是 300.0K。改成看 `runner.ramps`：配置说了算，
# 环境变量退化成"覆盖/追加"手段。
_RAMPS_ON = MODE != "flow" and bool(getattr(runner, "ramps", None))
if _RAMPS_ON:
    _items = []
    for _t, _i, _s, _r, *_rest in runner.ramps:
        _m = _rest[0] if _rest else None
        _items.append(f"{_t}[{_i}] {_s:g}K +{_r:g}K/s"
                      + (f" ->{_m:g}K" if _m is not None else ""))
    print(f"[ramp] active {len(runner.ramps)} 条: " + " | ".join(_items))
elif MODE != "flow":
    print("[ramp] 配置与环境变量都没有声明 ramp —— 边界取固定值")

# 入口速度 ramp 的落地：在 z=0 面（face index 2）装一条均匀速度剖面。
# 装完之后 `_z_flow_bc_point` 走 `v_bc_profile_active != 0` 分支，
# 每步读一次该 field —— 这就是 ramp 能生效的原因（见上面的 bc_v 说明）。
_u_prof = None
if _u_spec:
    _u_prof = np.zeros((int(lb.nr), 3), dtype=np.float32)
    _u_prof[:, 1] = _u0
    lb.set_v_bc_profile(2, _u_prof)
    print(f"[rampU] velocityProfile installed on face 2 (nr={int(lb.nr)}), "
          f"v(0)={_u0*1e3:.3f} mm/s")

t0 = time.time()
# 进度按**墙钟**打，不按步数：长腿（9.6M 步 ≈ 14h）用 STEPS//5 就是 2.8 小时
# 一行，等于没法监控。60s 一行的代价可以忽略，短腿也顺手得到细粒度速率曲线。
REPORT_S = float(os.environ.get("LBM_QZ_REPORT_S", "60"))
_last_report = [0.0]
SNAP = int(os.environ.get("LBM_QZ_SNAP", "0"))
SNAPDIR = os.path.join("runs", RUN_ID)
if SNAP:
    os.makedirs(SNAPDIR, exist_ok=True)


# ax stores velocity with a 3-component axis; locate it and orient to (nr, nz).
def _vmag(v, nr, nz):
    if v.shape == (nr, nz, 3) or v.shape == (nr, nz, 2):
        return np.sqrt(v[..., 0]**2 + v[..., 1]**2)
    if v.shape == (3, nr, nz) or v.shape == (2, nr, nz):
        return np.sqrt(v[0]**2 + v[1]**2)
    if v.shape == (3, nz, nr) or v.shape == (2, nz, nr):
        return np.sqrt(v[0].T**2 + v[1].T**2)
    if v.shape == (nz, nr, 3) or v.shape == (nz, nr, 2):
        return np.sqrt(v[..., 0].T**2 + v[..., 1].T**2)
    if v.shape == (nr, nz):
        return np.abs(v)
    raise ValueError(f"unexpected velocity shape {v.shape}, nr={nr} nz={nz}")


def _dump(tag):
    """Snapshot the raw (nr,nz) fields so a later pass can render a time series."""
    d = {"solid": np.asarray(lb.solid.to_numpy(), dtype=np.float32)}
    if MODE != "flow":
        d["TF"] = np.asarray(lb.TF_S.to_numpy(), dtype=np.float32)
        d["TS"] = np.asarray(lb.TS_S.to_numpy(), dtype=np.float32)
        for sp in getattr(lb, "species", []):
            d[f"sp_{sp.name}"] = np.asarray(sp.S.to_numpy(), dtype=np.float32)
    d["vmag"] = _vmag(np.asarray(lb.v.to_numpy(), dtype=np.float64),
                      *np.asarray(lb.solid.to_numpy()).shape).astype(np.float32)
    d["rho"] = np.asarray(lb.rho.to_numpy(), dtype=np.float32)
    np.savez_compressed(os.path.join(SNAPDIR, f"{MODE}_{tag}.npz"),
                        t_phys=k_phys_now[0], **d)


k_phys_now = [0.0]
for k in range(1, STEPS + 1):
    lb.step()
    k_phys_now[0] = k * float(cfg["timeControl"]["DT"])
    if _RAMPS_ON:
        runner._apply_ramps(lb)      # t_phys = tLattice*dt, min(val, end)
    if _u_prof is not None:
        _v = min(_u0 + _ur * k_phys_now[0], _ue)
        _u_prof[:, 1] = _v
        lb.v_bc_profile[2].from_numpy(_u_prof)
    if SNAP and k % SNAP == 0:
        _dump(f"snap_{k:07d}")
    if k == STEPS or time.time() - t0 - _last_report[0] >= REPORT_S:
        el = time.time() - t0
        _last_report[0] = el
        extra = ""
        if _RAMPS_ON:
            # bc_TF_val is stored NORMALISED ((T-v_ref)/v_scale) -> denormalise
            _vr, _vs = float(lb.TF_v_ref), float(lb.TF_v_scale)
            extra = (f"  wall={_vr + _vs * float(lb.bc_TF_val[1]):.1f}K"
                     f"/inlet={_vr + _vs * float(lb.bc_TF_val[2]):.1f}K"
                     f"/Tamb={float(lb.TS.Tambient[None]):.1f}K")
        print(f"[{MODE}] step {k}/{STEPS}  t={k_phys_now[0]:.1f}s  {el:.0f}s  "
              f"({k/max(el,1e-9):.0f} step/s){extra}")
if SNAP:
    _dump("snap_final")

# ---- extract ----
solid = np.asarray(lb.solid.to_numpy(), dtype=np.float64)
nr, nz = solid.shape
rho = np.asarray(lb.rho.to_numpy(), dtype=np.float64)
v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
vmag = _vmag(v, nr, nz)
assert vmag.shape == (nr, nz), f"vmag {vmag.shape} != {(nr,nz)}"
ext = [0, nz * DX * 1e3, 0, nr * DX * 1e3]

fields = {}
if MODE != "flow":
    fields["TF"] = (lb.TF_v_ref
                    + np.asarray(lb.TF_S.to_numpy(), dtype=np.float64) * lb.TF_v_scale)
    fields["TS"] = (lb.TS_v_ref
                    + np.asarray(lb.TS_S.to_numpy(), dtype=np.float64) * lb.TS_v_scale)
    for sp in getattr(lb, "species", []):
        nm = sp.name
        if nm == "N2":
            continue
        arr = sp.S.to_numpy()
        fields[nm] = np.asarray(arr, dtype=np.float64)

print(f"vmag max={vmag.max():.4g}  solid max={solid.max():.3f}")
if "TF" in fields:
    print(f"TF [{fields['TF'].min():.1f},{fields['TF'].max():.1f}]K  "
          f"TS [{fields['TS'].min():.1f},{fields['TS'].max():.1f}]K")
    for nm in ("wood", "char", "tar", "syngas", "intermediate"):
        if nm in fields:
            a = fields[nm]
            print(f"  {nm:>12s}: max={a.max():.4g} sum={a.sum()*1e0:.3e}")

def show(ax, arr, title, cmap, vmin=None, vmax=None, mask=True, wall_alpha=0.12):
    im = ax.imshow(arr, origin="lower", extent=ext, cmap=cmap, aspect="auto",
                   vmin=vmin, vmax=vmax)
    if mask:
        # solid 是四档：0 气相 / 0.1 石英棉 / 0.6 生物质床 / 1.0 石英实心墙。
        # 旧版只画 levels=[0.5] 一条等值线：960 格石英棉整段漏画，5897 格
        # 实心墙也只剩一条斜边界、内部一片空白 —— 视觉上「mask 跟 YAML 对不上」，
        # 但求解器用的是完整 solid 场，所以流场/温度场本身一直是对的。
        # 三条等值线分别勾出三类固相；实心墙再加一层淡填充表示「整块是墙」。
        # 网格用像素中心，和 imshow 的 extent 严格对齐（旧 linspace 差半格）。
        xg = (np.arange(nz) + 0.5) * DX * 1e3
        yg = (np.arange(nr) + 0.5) * DX * 1e3
        # flow 的深紫底需要更强的白纱才能显出整块墙；六联图 TF/TS 是 inferno
        # 亮色，填充调淡（wall_alpha 默认 0.12），免得把温度读数冲淡。
        ax.contourf(xg, yg, (solid >= 0.95).astype(float), levels=[0.5, 1.5],
                    colors=["#ffffff"], alpha=wall_alpha)
        ax.contour(xg, yg, solid, levels=[0.05, 0.5, 0.95],
                   colors=["#7fb3d5", "#e67e22", "k"], linewidths=[0.5, 0.7, 0.8])
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("z (mm)"); ax.set_ylabel("r (mm)")
    ax.set_xticks(np.arange(0, ext[1]+1, 50)); ax.set_yticks(np.arange(0, ext[3]+1, 5))
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

if MODE == "flow":
    fig, ax = plt.subplots(figsize=(9, 3.8))
    show(ax, vmag, f"flow |v| (m/s)  steps={STEPS}  max={vmag.max():.3g}",
         "viridis", wall_alpha=0.30)
    fig.tight_layout()
    out = f"scripts/experiments/qz350_{_fsuf}flow.png"
    fig.savefig(out, dpi=130); print("saved", out)
else:
    panel_names = ["TF", "TS", "wood", "char", "tar", "syngas"]
    cmaps = {"TF": "inferno", "TS": "inferno", "wood": "YlOrBr",
             "char": "Greys", "tar": "PuBu", "syngas": "PuBu"}
    have = [p for p in panel_names if p in fields]
    n = len(have)
    ncol = 3; nrow = (n + ncol - 1)//ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(13, 3.6*nrow))
    axes = np.atleast_1d(axes).ravel()
    for ax, nm in zip(axes, have):
        unit = "K" if nm in ("TF", "TS") else "kg/m3"
        show(ax, fields[nm], f"{nm} [{unit}]  max={fields[nm].max():.3g}", cmaps[nm])
    for ax in axes[n:]:
        ax.axis("off")
    wall = f" wall={WALL_TEMP}K" if WALL_TEMP else " wall=ramp"
    fig.suptitle(f"350mm full physics | steps={STEPS}{wall}", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = f"scripts/experiments/qz350_{_fsuf}full.png"
    fig.savefig(out, dpi=130); print("saved", out)
