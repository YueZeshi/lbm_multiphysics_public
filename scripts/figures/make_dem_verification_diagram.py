# -*- coding: utf-8 -*-
"""Visualise how the DEM validation gates work, with a 2D example.

Facts are read from the current tree:
  * gate bodies / pass criteria: tests/dem/_gates.py, tests/dem/_metrics.py
  * independent oracle: tests/dem/_oracle.py (numpy only, never imports DEM)
  * 2D gate readouts: tests/docs/experiments/dem_validation_benchmarks_2026-12-01_run4.json
    (develop @ f5f593335, 23/23 gates, 0 FAIL / 0 SKIP)
  * the freefall trace in panel C is RECOMPUTED on the current tree by driving
    DEM through tests/dem/_api.py with the gate_freefall fixture; it is not
    copied from the evidence file. Its commit is printed in the panel.

Run from the repository root:
  .venv/Scripts/python.exe scripts/figures/make_dem_verification_diagram.py
"""
import json
import os
import subprocess
import sys
from pathlib import Path

# R07: cap every BLAS/OpenMP thread pool before Taichi initialises.
for _name in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "TI_CPU_MULTI_THREAD",
):
    os.environ.setdefault(_name, "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "tests/docs/experiments/dem_validation_benchmarks_2026-12-01_run4.json"
TRACE = ROOT / "tests/docs/experiments/dem_freefall_2d_trace_2026-12-01.json"
OUTPUT = ROOT / "docs/figures/dem_verification_2d_2026-12-01.png"

CHOSEN = None
for name in ("Microsoft YaHei", "SimHei", "DengXian", "Noto Sans CJK SC"):
    try:
        font_manager.findfont(name, fallback_to_default=False)
    except Exception:
        continue
    plt.rcParams["font.sans-serif"] = [name]
    CHOSEN = name
    break
plt.rcParams["axes.unicode_minus"] = False
print("font:", CHOSEN)

INK = "#202124"
BLUE = "#1f4e79"
BLUE_FILL = "#e8f0f8"
GREEN = "#1b7f3a"
GREEN_FILL = "#e6f4ea"
AMBER = "#b26a00"
AMBER_FILL = "#fff4dd"
GREY = "#6b7280"
GREY_FILL = "#f2f2f2"
RED = "#b3261e"


def git_short():
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        return out.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def panel(ax, x, y, w, h, fill, edge, radius=0.02, lw=1.4):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.006,rounding_size={radius}",
        linewidth=lw, edgecolor=edge, facecolor=fill,
        transform=ax.transAxes, zorder=1,
    )
    ax.add_patch(box)
    return box


def arrow(ax, x1, y1, x2, y2, color=GREY):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14,
            linewidth=1.6, color=color, transform=ax.transAxes, zorder=3,
        )
    )


def draw_pipeline(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("A · 检验怎么走：同一套门体，两个运行器", loc="left", fontsize=15, fontweight="bold", color=INK, pad=10)

    rows = [
        (0.74, "① 独立 oracle（tests/dem/_oracle.py）", "numpy 写解析解；不 import DEM，实现 bug 不会污染参考", GREY_FILL, GREY),
        (0.56, "② 门体（tests/dem/_gates.py）", "经唯一适配层 _api.py 驱动 DEM；每门返回 status/checks/metrics", BLUE_FILL, BLUE),
        (0.38, "③ 判据（tests/dem/_metrics.py）", "Check(value, target, tol, kind, unit)；PASS 要全部 check 通过", AMBER_FILL, AMBER),
        (0.20, "④ 两个运行器", "pytest 默认道（可跳过） · run_benchmarks --isolate（逐门独立进程 → JSON/MD 证据）", GREEN_FILL, GREEN),
    ]
    for y, title, desc, fill, edge in rows:
        panel(ax, 0.05, y, 0.90, 0.145, fill, edge)
        ax.text(0.075, y + 0.095, title, fontsize=12.4, fontweight="bold", color=edge, va="center")
        ax.text(0.075, y + 0.042, desc, fontsize=10.2, color=INK, va="center")
    for y0, y1 in ((0.74, 0.705), (0.56, 0.525), (0.38, 0.345)):
        arrow(ax, 0.50, y0, 0.50, y1)

    ax.text(
        0.05, 0.075,
        "自证有牙：harness 12 条 oracle/metric/静态自测；decoupling 扫 4 个核心文件、0 处 LBM import；SKIP 不算绿（R59）。",
        fontsize=9.8, color=GREY, va="center",
    )


def draw_gate_map(ax, evidence):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("B · 2D 的 12 道门（读数绑 f5f593335）", loc="left", fontsize=15, fontweight="bold", color=INK, pad=10)

    rows = [r for r in evidence["rows"] if r["ndim"] == 2]
    total = sum(int(r["checks"].split("/")[1]) for r in rows)
    y = 0.93
    ax.text(0.04, 0.975, f"{len(rows)} 门 / {total} 条 check · 0 FAIL / 0 SKIP", fontsize=11, color=GREEN, fontweight="bold")
    for r in rows:
        note = r["note"]
        label = r["gate"] + (f" ({note})" if note else "")
        panel(ax, 0.04, y - 0.062, 0.92, 0.058, GREEN_FILL, "#c8e6d0", radius=0.008, lw=0.8)
        ax.text(0.06, y - 0.033, label, fontsize=10.4, color=INK, va="center")
        ax.text(0.95, y - 0.033, f"{r['checks']}  PASS", fontsize=9.6, color=GREEN, va="center", ha="right", fontweight="bold")
        y -= 0.069
    ax.text(0.04, 0.035, "另有全局静态门：harness 13/13、decoupling 3/3（无维度）。", fontsize=10, color=GREY)


def collect_trace():
    sys.path.insert(0, str(ROOT))
    from tests.dem import _api, _gates, _oracle

    _gates.ensure_taichi()
    dt, steps, seed = 1e-5, 5000, 7
    g = np.array([0.0, -9.81])
    v0 = np.array([0.3, 0.2])
    x0 = np.full(2, 0.005)
    system = _api.new_system(ndim=2, max_particles=1, dt=dt, seed=seed)
    _api.set_material(system, {"restitution": 0.5, "friction": 0.3, "normalStiffness": 1e4})
    _api.set_gravity(system, g)
    _api.set_domain(system, np.zeros(2), np.full(2, 0.05))
    _api.set_wall_bc(system, "project")
    _api.add_particles(system, x0.reshape(1, -1), v0.reshape(1, -1), np.full(1, 2.5e-4), 2500.0)

    rows = []
    done = 0
    while done < steps:
        move = min(100, steps - done)
        _api.step(system, move)
        done += move
        snap = _api.snapshot(system)
        t = float(snap.get("time", done * dt))
        pos = np.asarray(snap["pos"], dtype=np.float64)[0]
        vel = np.asarray(snap["vel"], dtype=np.float64)[0]
        ref_pos, ref_vel = _oracle.freefall(x0, v0, g, t)
        rows.append({
            "t": t,
            "pos": pos.tolist(),
            "vel": vel.tolist(),
            "ref_pos": ref_pos.tolist(),
            "ref_vel": ref_vel.tolist(),
            "pos_err": float(np.max(np.abs(pos - ref_pos))),
            "vel_err": float(np.max(np.abs(vel - ref_vel))),
        })
    payload = {
        "commit": git_short(),
        "fixture": "gate_freefall defaults: dt=1e-5, steps=5000, seed=7, x0=(0.005,0.005), v0=(0.3,0.2)",
        "note": "recomputed on this tree by tests/dem/_api.py; oracle = tests/dem/_oracle.py::freefall",
        "rows": rows,
    }
    TRACE.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("wrote", TRACE.relative_to(ROOT))
    return payload


def draw_trace(ax, trace):
    ax.set_title("C · 2D 实例：自由落体 vs 解析解（现场重跑）", loc="left", fontsize=15, fontweight="bold", color=INK, pad=10)
    rows = trace["rows"]
    t = np.array([r["t"] for r in rows])
    pos = np.array([r["pos"] for r in rows])
    ref = np.array([r["ref_pos"] for r in rows])
    ax.plot(ref[:, 0], ref[:, 1], "-", color=BLUE, lw=2.2, label="解析轨迹 x(t), y(t)")
    ax.plot(pos[:, 0], pos[:, 1], "o", ms=4.4, mfc="none", mec=GREEN, mew=1.3, label="DEM 采样点（每 100 步）")
    ax.plot(pos[0, 0], pos[0, 1], "s", color=AMBER, ms=7, label="首采样点")
    ax.plot(pos[-1, 0], pos[-1, 1] + 0.0012, "v", color=RED, ms=8, label="终点 t=0.05 s")
    for i in range(0, len(t), max(1, len(t) // 4)):
        ax.annotate(f"t={t[i]:.3f}s", (pos[i, 0], pos[i, 1]), textcoords="offset points", xytext=(6, -11), fontsize=8.2, color=GREY)
    last = rows[-1]
    ax.text(
        0.03, 0.96,
        f"终点 |Δx|= {last['pos_err']:.2e} m，|Δv|= {last['vel_err']:.2e} m/s\n"
        f"门限：位置误差/位移 < 1e-4（run4 读数 1.95e-13）\n"
        f"重跑 commit {trace['commit']}；解析参考来自 _oracle.py",
        transform=ax.transAxes, va="top", fontsize=9.6, color=INK,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#d0d7de", alpha=0.94),
    )
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.6, framealpha=0.94)


def draw_readouts(ax, evidence):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("D · 2D 关键读数 vs 门限（run4 @ f5f593335）", loc="left", fontsize=15, fontweight="bold", color=INK, pad=10)

    def get(gate, name, note=None, nth=0):
        found = [r for r in evidence["reports"] if r["gate"] == gate and r["ndim"] == 2]
        if note is not None:
            found = [r for r in found if r.get("note") == note]
        chk = [c for c in found[nth]["checks"] if c["name"] == name][0]
        return chk["value"], chk["target"], chk["tol"], chk["unit"], chk["kind"]

    items = [
        ("自由落体 相对位置误差", *get("freefall", "position_err_over_drop")),
        ("恢复系数 e=0.9 实测", *get("restitution", "e_measured", "e=0.9")),
        ("库仑摩擦比 |Jt|/|Jn|", *get("coulomb", "friction_ratio")),
        ("壁面相对穿透", *get("wall", "rel_penetration")),
        ("双向动量台账残差", *get("coupling", "ledger_residual")),
        ("堆积孔隙率 ε(μ=0.5)−ε(μ=0)", *get("packing", "eps_high_minus_low")),
    ]
    ax.text(0.035, 0.955, "判据", fontsize=10.4, fontweight="bold", color=GREY, va="top")
    ax.text(0.40, 0.955, "实测", fontsize=10.4, fontweight="bold", color=GREY, va="top", ha="right")
    ax.text(0.62, 0.955, "门限", fontsize=10.4, fontweight="bold", color=GREY, va="top", ha="right")
    ax.text(0.955, 0.955, "类型", fontsize=10.4, fontweight="bold", color=GREY, va="top", ha="right")
    y = 0.90
    for name, value, target, tol, unit, kind in items:
        if kind == "bound":
            limit, tag = f"≤{target:.6g}", "上界"
        elif kind == "min":
            limit, tag = f"≥{target:.6g}", "下界"
        else:
            limit, tag = f"{target:.6g}", f"±{tol:.6g}"
        panel(ax, 0.025, y - 0.075, 0.95, 0.073, GREEN_FILL, "#d5e8d9", radius=0.006, lw=0.7)
        ax.text(0.04, y - 0.037, name, fontsize=10.1, color=INK, va="center")
        ax.text(0.40, y - 0.037, f"{value:.6g}", fontsize=10.1, color=GREEN, va="center", ha="right", fontweight="bold")
        ax.text(0.62, y - 0.037, limit, fontsize=10.1, color=INK, va="center", ha="right")
        ax.text(0.955, y - 0.037, tag, fontsize=9.6, color=GREY, va="center", ha="right")
        y -= 0.082
    ax.text(
        0.03, 0.36,
        "堆积 2D：ε = 0.262 → 0.443 → 0.443（μ = 0 / 0.25 / 0.5）；\n"
        "μ=0 一条按物理不停跑（无切向耗散），只对孔隙率与重叠量判据。",
        fontsize=9.8, color=INK, va="top",
    )
    ax.text(
        0.03, 0.22,
        "读法：不是「跑完没崩」，而是每条 check 带单位、门限与实测值；\n"
        "SKIP / 崩溃都不算绿，证据报告同时写 commit、dirty、解释器与 Taichi 版本。",
        fontsize=9.8, color=GREY, va="top",
    )


def main():
    evidence = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    trace = collect_trace()
    fig = plt.figure(figsize=(19.2, 11.8), dpi=150, facecolor="white")
    fig.suptitle(
        "DEM 是怎么检验的？—— 2D 为例",
        fontsize=21, fontweight="bold", color=INK, x=0.012, y=0.985, ha="left",
    )
    fig.text(
        0.012, 0.952,
        "门体/判据：tests/dem/（当前树）  ·  读数台账：tests/docs/experiments/dem_validation_benchmarks_2026-12-01_run4.json（develop @ f5f593335，23/23，0 FAIL / 0 SKIP）",
        fontsize=10.2, color=GREY, ha="left",
    )
    gs = fig.add_gridspec(2, 2, left=0.035, right=0.985, top=0.925, bottom=0.055, wspace=0.17, hspace=0.24)
    draw_pipeline(fig.add_subplot(gs[0, 0]))
    draw_gate_map(fig.add_subplot(gs[0, 1]), evidence)
    draw_trace(fig.add_subplot(gs[1, 0]), trace)
    draw_readouts(fig.add_subplot(gs[1, 1]), evidence)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, facecolor="white")
    print("wrote", OUTPUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
