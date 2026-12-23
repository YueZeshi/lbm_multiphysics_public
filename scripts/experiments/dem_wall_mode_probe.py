"""壁面模式探针：`none` 必须放行、`project` 必须反射且不越界、未知模式必须响亮失败。

2026-12-01 的 round-2 修复把位置钳位块收进 `if self.wall_mode[None] == 1:`
（`src/DEM/_core.py:380`/`:408`）。修复前 `set_wall_bc("none")` 只写入不读取，
`none`/`open` 与 `project` 完全等价：0.1 m/s 的颗粒穿过盒面后被 `e_rest` 弹回，
动量记账因此出现 7.5e-4 kg·m/s 的虚假反冲（2D 耦合门的 `ledger_residual=0.844`）。
本探针不经任何门夹具，直接盯住这三条行为：

* `none`：颗粒应穿出域（``x_max > hi``）且速度保持 0.1 m/s；
* `project`：``x_max <= hi - R``，首次反向的速度比等于入射恢复系数（0.9）；
* 未知字符串：``set_wall_bc`` 抛 ``ValueError`` 且文案点名 "unknown wall mode"。

用法：``PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/experiments/dem_wall_mode_probe.py``
判据全过 exit 0，任一不满足 exit 1（读数原样打印，便于贴进证据表）。
"""

import numpy as np
import taichi as ti

from DEM import DEMSystem

DT = 1e-5
R = 5e-5
LO = np.zeros(2)
HI = np.full(2, 1.0e-3)
START = np.array([[9.5e-4, 5.0e-4]])
VEL = np.array([[0.1, 0.0]])


def build(mode):
    system = DEMSystem(ndim=2, max_particles=1, dt=DT, dx=1e-4, seed=3)
    system.set_material(restitution=0.9, friction=0.0, normal_stiffness=1e5)
    system.set_gravity(np.zeros(2))
    system.set_domain(LO, HI)
    system.set_wall_bc(mode)
    system.add_particles(pos=START, vel=VEL, radius=np.array([R]), density=2500.0)
    return system


def trace(mode, frames):
    system = build(mode)
    x = []
    vx = []
    for _ in range(frames):
        system.step(1)
        x.append(float(system.pos.to_numpy()[0][0]))
        vx.append(float(system.vel.to_numpy()[0][0]))
    return np.asarray(x), np.asarray(vx)


def main():
    ti.init(arch=ti.cpu, random_seed=1, offline_cache=False, log_level=ti.WARN)
    limit = float(HI[0] - R)
    report = {}

    x_open, vx_open = trace("none", 200)
    report["none"] = {
        "x_final": float(x_open[-1]),
        "x_max": float(x_open.max()),
        "vx_final": float(vx_open[-1]),
        "left_domain": bool(x_open.max() > float(HI[0])),
        "velocity_kept": bool(abs(vx_open[-1] - 0.1) < 1e-12),
    }

    x_proj, vx_proj = trace("project", 200)
    first_negative = int(np.flatnonzero(vx_proj < 0.0)[0]) if np.any(vx_proj < 0.0) else -1
    # 起点贴壁，反射落在第 0 帧，入射速度就是注入值。
    vx_before = float(vx_proj[first_negative - 1]) if first_negative > 0 else float(VEL[0, 0])
    report["project"] = {
        "x_final": float(x_proj[-1]),
        "x_max": float(x_proj.max()),
        "limit": limit,
        "inside": bool(np.all(x_proj <= limit + 1e-15)),
        "vx_before": vx_before,
        "vx_after": float(vx_proj[first_negative]) if first_negative >= 0 else None,
        "e_measured": float(-vx_proj[first_negative] / vx_before) if first_negative >= 0 else None,
    }

    rejected = False
    try:
        build("bogus")
    except ValueError as exc:
        rejected = "unknown wall mode" in str(exc)

    print("none   :", report["none"])
    print("project:", report["project"])
    print("unknown mode rejected:", rejected)

    ok = (
        report["none"]["left_domain"]
        and report["none"]["velocity_kept"]
        and report["project"]["inside"]
        and report["project"]["e_measured"] is not None
        and abs(report["project"]["e_measured"] - 0.9) < 1e-6
        and rejected
    )
    print("VERDICT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
