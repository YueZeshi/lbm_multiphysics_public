"""ax 多孔介质的理论界校验：Brinkman 管从**极低阻到极高阻**全扫。

物理题（稳态、轴向周期、径向 axis/wall、全域均匀多孔、轴向体力 a_z）：

    nu*(u_rr + u_r/r) - beta*u + eps*a = 0,  beta = eps*nu*Dc,  lam = sqrt(beta/nu)
    u(r) = (eps*a/beta) * [1 - I0(lam*r)/I0(lam*Rw)]

控制量 = **Brinkman 数 lamR = Rw*sqrt(eps*Dc)** = Rw/delta（delta = Brinkman
边界层厚）。两个解析极限必须同时命中：

  lamR -> 0   （极低阻）u_max -> eps*a*Rw^2/(4*nu)   —— Poiseuille，**∝ eps**
  lamR -> inf （极高阻）u_max -> a/(nu*Dc)           —— 活塞流，**与 eps 无关**

中间逐格贴 I0 精确解。这一扫同时检验 ε 的两处记账是否**恰好相消成上式**：
`_acceleration` 的 `a *= eps` 与 `beta = eps*nu*Dc`（错一个因子，eps=0.5 与
eps=0.9 两条腿会同向偏一个固定倍数，且两个渐近率的 ε 指数都会错）。

全域均匀 ε ⇒ 无 ε 突变界面，天然避开 定位的 `_geq` 1/eps 对流失稳
（每条腿打印 Re_adv = u_max*Rw/(eps*nu) 以自证在窗内），因此本扫**只考物理**。

每腿一个子进程：同进程里建十几个求解器会持续吃内存（实测 18 腿涨到 ~350 MB），
且崩溃即丢全部缓冲输出。

用法：
    .venv/Scripts/python.exe scripts/experiments/ax_porous_theory_bounds.py            # 全扫
    .venv/Scripts/python.exe scripts/experiments/ax_porous_theory_bounds.py --child 0.5 6.0
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

NR, NZ = 16, 16
NU = float(os.environ.get("AX_BENCH_NU", 0.2))
ACC = 1e-4                     # LU 轴向体力
STEPS = 3000
CHECK = 2000                   # 稳态判据：CHECK 与 STEPS 两个读数的相对变化


def steps_for(nr: int) -> int:
    """粘性时间 Rw^2/nu 随加密平方增长：跑 3 倍它，否则粗网格腿根本没到稳态
    （实测 nr=16 在 3000 步时 2000->3000 的 u_max 变化已只有 3.7e-5）。"""
    rw = nr + 0.5
    return max(STEPS, int(np.ceil(3.0 * rw * rw / NU)))


LAM_R = (0.02, 0.06, 0.2, 0.6, 2.0, 6.0, 20.0, 60.0, 180.0)
LAM_R = (0.02, 0.06, 0.2, 0.6, 2.0, 6.0, 20.0, 60.0, 180.0)
EPS_LIST = (0.5, 0.9)


def grid(nr: int):
    """RW 用既有 Brinkman 验收的 NEES 约定 (nr+0.5)；REFF 是 AGENTS 记的
    几何有效半径 nr+2/3（Poiseuille 幅值残留 +3.29% 的来源）。"""
    rw = nr + 0.5
    return rw, nr + 2.0 / 3.0, np.arange(nr, dtype=np.float64) + 0.5


def brinkman_exact(dc: float, eps: float, nr: int) -> tuple[np.ndarray, np.ndarray]:
    """稳态剖面，两种壁半径约定各给一条（同一物理，只差闭合面的位置）。"""
    rw, reff, r_grid = grid(nr)
    beta = eps * NU * dc
    lam = np.sqrt(beta / NU)
    prof = (eps * ACC / beta) * (1.0 - np.i0(lam * r_grid) / np.i0(lam * rw))
    prof_eff = (eps * ACC / beta) * (1.0 - np.i0(lam * r_grid) / np.i0(lam * reff))
    return prof, prof_eff


_BENCH_EPS = 1.0        # set by run_child when AX_EPS_SOURCE=1 (see below)


def _patch_source_real_eps():
    """A/B：把 `_source` 的 geq 从硬编码 eps=1.0 改成吃碰撞侧同一个 eps。

    这是报告登记的「口径不一致」欠账（Rong2009 Eq.9 的严格转写，还是漏乘 eps，
    没有原 PDF 判不了）。**只对「全域均匀 ε」的本判据台合法**：`_source(k,…)` 的
    签名里没有 (i,j)，取不到本格 eps，所以这里用模块级基准值 `_BENCH_EPS` 代替。
    一般几何要改就得给 `_source` 加 i,j 参数（动内核调用点，另案）。
    """
    import taichi as ti

    from LBM.LBM_ax import _flow

    def source(self, k, rho, u, r, tau_paper, acceleration, eps=1.0):
        # 忽略调用方传的 eps（内核里 `_source` 只按 6 个位置参数调用 => 恒 1.0），
        # 一律用台面的均匀 eps。Taichi 不支持 `if eps is None:` 这类哨兵。
        sf = tau_paper + 0.5
        r_lu = r / self.LBM.dx
        at_r = acceleration[0] + (1.0 / 3.0) / r_lu * (1.0 - 2.0 * sf * u[0] / r_lu)
        geq_force = self._geq(k, rho, u, r, _BENCH_EPS)
        K = 3.0 * ((self.LBM.e9[k][0] - u[0]) * at_r
                   + (self.LBM.e9[k][1] - u[1]) * acceleration[1])
        return K * geq_force

    _flow.AxialFlowSolver._source = ti.func(source)


def run_child(dc: float, eps: float, nr: int) -> dict:
    import taichi as ti

    logging.basicConfig(level=logging.CRITICAL)
    sys.path.insert(0, str(ROOT / "src"))
    from LBM.LBM_ax import LBM2DAxialSolver
    from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

    ti.init(arch=ti.cpu, offline_cache=True)
    global _BENCH_EPS
    _BENCH_EPS = eps
    if os.environ.get("AX_EPS_SOURCE") == "1":
        _patch_source_real_eps()
    nz = max(8, nr)
    rw, reff, r_grid = grid(nr)
    s = LBM2DAxialSolver(Lx=float(nr - 1), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
                         isPoro=True, streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 1
    s.visco = NU
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.solid.fill(1.0 - eps)
    s.coefDarcy.fill(dc)
    s.coefForchheimer.fill(0.0)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, ACC, 0.0])
    s.flow.init_flow_strict()
    s.set_time_lattice(1.0)

    prof_check = None
    total = steps_for(nr)
    check_at = int(0.66 * total)
    marks = {int(f * total) for f in (0.25, 0.5, 0.75, 1.0)}
    series = []
    for n in range(total):
        s.step()
        if n + 1 == check_at:
            v = s.v.to_numpy()
            if not np.isfinite(v).all():
                return {"dc": dc, "eps": eps, "nr": nr, "diverged_at": n + 1}
            prof_check = np.asarray(v[:, 0, 1], dtype=np.float64)
        if n + 1 in marks:
            v = s.v.to_numpy()
            if not np.isfinite(v).all():
                return {"dc": dc, "eps": eps, "nr": nr, "diverged_at": n + 1,
                        "series": series}
            series.append(float(np.abs(v[:, :, 1]).max()))
    v = s.v.to_numpy()
    if not np.isfinite(v).all():
        return {"dc": dc, "eps": eps, "nr": nr, "diverged_at": total}
    prof = np.asarray(v[:, 0, 1], dtype=np.float64)
    exact, exact_eff = brinkman_exact(dc, eps, nr)
    return {
        "dc": dc, "eps": eps, "nr": nr,
        "u_max": float(prof.max()),
        "u_exact": float(exact.max()), "u_exact_eff": float(exact_eff.max()),
        "l2": float(np.linalg.norm(prof - exact) / np.linalg.norm(exact)),
        "l2_eff": float(np.linalg.norm(prof - exact_eff) / np.linalg.norm(exact_eff)),
        "steady_change": float(np.abs(prof.max() - prof_check.max())
                               / max(prof.max(), 1e-30)),
        "series": series,
        "lamR": float(rw * np.sqrt(eps * dc)),
        "beta": float(eps * NU * dc),
        "re_adv": float(prof.max() * rw / (eps * NU)),
        "argmax_row": int(np.argmax(prof)),
    }


def leg(eps: float, lam_r: float, nr: int = NR) -> dict:
    rw = grid(nr)[0]
    return child((lam_r / rw) ** 2 / eps, eps, nr)


def child(dc: float, eps: float, nr: int = NR) -> dict:
    out = subprocess.run(
        [sys.executable, str(Path(__file__)), "--_run",
         f"{dc:.10e}", f"{eps:.4f}", str(nr)],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    for line in (out.stdout or "").splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    return {"error": (out.stderr or "")[-400:], "dc": dc, "eps": eps, "nr": nr}


def table(rows):
    print(f"{'nr':>4} {'eps':>5} {'Dc':>10} {'lamR':>7} {'beta':>9} "
          f"{'regime':>11} {'u_max':>10} {'u(Rw)':>10} {'u(R_eff)':>10} "
          f"{'ratio':>8} {'ratio_eff':>9} {'L2':>8} {'L2_eff':>8} "
          f"{'steady':>8} {'Re_adv':>7}")
    for r in rows:
        if "u_max" not in r:
            print(f"{r.get('nr'):>4} {r.get('eps'):>5} {r.get('dc'):>10.2e} "
                  f"{'FAILED/DIVERGED':>11}  "
                  f"{r.get('diverged_at', str(r.get('error', ''))[:120])}")
            continue
        regime = ("Poiseuille" if r["lamR"] < 0.3 else
                  "Darcy-plug" if r["lamR"] > 30 else "Brinkman")
        print(f"{r['nr']:>4} {r['eps']:5.2f} {r['dc']:10.2e} {r['lamR']:7.2f} "
              f"{r['beta']:9.2e} {regime:>11} {r['u_max']:10.3e} "
              f"{r['u_exact']:10.3e} {r['u_exact_eff']:10.3e} "
              f"{r['u_max'] / r['u_exact']:8.4f} "
              f"{r['u_max'] / r['u_exact_eff']:9.4f} {r['l2']:8.2e} "
              f"{r['l2_eff']:8.2e} {r['steady_change']:8.1e} {r['re_adv']:7.2f}")


def convergence():
    print("\n=== 加密判决：偏差随 nr 收敛 = 壁位离散；不收敛 = 因子错 ===")
    print("    （同一 Brinkman 数下 nr = 8 / 16 / 32，Dc 按 (lamR/Rw)^2/eps 折算；"
          "每腿跑到 3·Rw^2/nu 步，nr=16 => 4594）")
    for lr in (0.4, 20.0):
        for nr in (8, 16, 32):
            r = leg(0.5, lr, nr)
            if "u_max" not in r:
                print(f"    lamR={lr:5.2f}  nr={nr}: FAILED", flush=True)
                continue
            print(f"    lamR={lr:5.2f}  nr={nr} (Rw={nr + 0.5:5.1f}, "
                  f"steps={steps_for(nr)}): u/u(Rw)={r['u_max'] / r['u_exact']:.4f} "
                  f"u/u(R_eff)={r['u_max'] / r['u_exact_eff']:.4f} "
                  f"L2={r['l2']:.1e} L2_eff={r['l2_eff']:.1e} "
                  f"稳态变={r['steady_change']:.1e}", flush=True)


def delta_study():
    """高阻判决：固定 Brinkman 边界层厚度 delta = Rw/lamR（格数），扫 delta 与 Rw。

    如果精度/稳定性只由 delta（BL 用几格解析）决定、与 Rw 无关，则高阻失效是
    **边界层欠解析**（可写成使用条件）；如果同一 delta 在大 Rw 上仍炸，则是
    高 beta 通路本身的缺陷。Dc = 1/(delta^2 * eps) 保证 lamR = Rw/delta。
    这一格里 u_plug = a/(nu*Dc) = a*delta^2*eps/nu，Re_adv 处处 << 1
    => 与 那条 ε 界面对流失稳彻底解耦。
    """
    print("\n=== 高阻判决：Brinkman 边界层 delta = Rw/lamR 用几格 ===")
    print("    eps=0.5, nu=0.2, a=1e-4；稳态变化 >1e-3 记为未到稳")
    print(f"{'delta':>6} {'Rw':>6} {'lamR':>7} {'Dc':>8} {'beta':>8} "
          f"{'u_meas':>10} {'u_plug':>10} {'u/u_ex':>8} {'L2':>8} "
          f"{'steady':>8} {'series(max|u|)':>26}")
    for nr in (16, 32):
        rw = nr + 0.5
        for d in (0.5, 1.0, 2.0, 4.0):
            dc = 1.0 / (d * d * 0.5)
            r = child(dc, 0.5, nr)
            if "u_max" not in r:
                print(f"{d:6.2f} {rw:6.1f} {rw * np.sqrt(0.5 * dc):7.2f} "
                      f"{dc:8.3f} {0.5 * NU * dc:8.3f}  "
                      f"{'FAILED/DIVERGED':>10}  {r.get('diverged_at', '')}")
                continue
            series = ",".join(f"{x:.1e}" for x in r.get("series", []))
            print(f"{d:6.2f} {rw:6.1f} {r['lamR']:7.2f} {dc:8.3f} "
                  f"{r['beta']:8.3f} {r['u_max']:10.3e} {r['u_exact']:10.3e} "
                  f"{r['u_max'] / r['u_exact']:8.4f} {r['l2']:8.2e} "
                  f"{r['steady_change']:8.1e} {series:>26}")


def beta_vs_delta():
    """把 beta 与边界层格子数 delta 分开：固定 delta=0.5 格，只改 nu。

    delta = sqrt(nu/beta)，所以 delta 固定时 beta = nu/delta^2 = 4*nu —— 改变 nu
    就同时改变 beta，而 BL 的「格子数」始终 0.5。
      * 若失效点跟着 beta 走（小 nu / 小 beta 的腿即使 delta=0.5 也稳）
        => 这是**隐式阻力的 beta 上限**，与分辨率无关；
      * 若 delta=0.5 全炸 => 这是**边界层欠解析**，只能加密。
    """
    print("\n=== delta=0.5 格固定，扫 nu（beta = nu/delta^2 = 4*nu）===")
    print(f"{'nu':>7} {'beta':>8} {'Dc':>7} {'u_meas':>10} {'u_plug':>10} "
          f"{'u/u_ex':>8} {'L2':>8} {'steady':>8}  series(max|uz|)")
    dc = 1.0 / (0.5 ** 2 * 0.5)
    for nu in (0.05, 0.1, 0.2, 0.4):
        os.environ["AX_BENCH_NU"] = str(nu)
        r = child(dc, 0.5, 16)
        series = ",".join(f"{x:.1e}" for x in r.get("series", []))
        if "u_max" not in r:
            print(f"{nu:7.2f} {nu * dc:8.3f} {dc:7.3f} "
                  f"{'DIVERGED@' + str(r.get('diverged_at')):>10}  {series}")
            continue
        print(f"{nu:7.2f} {r['beta']:8.3f} {dc:7.3f} {r['u_max']:10.3e} "
              f"{r['u_exact']:10.3e} {r['u_max'] / r['u_exact']:8.4f} "
              f"{r['l2']:8.2e} {r['steady_change']:8.1e} {series}")
    os.environ.pop("AX_BENCH_NU", None)


def eps_source_ab():
    """`_source` 的 ε 口径 A/B：同一双腿比 Brinkman 解析界的读数。

    基线（未贴）已在正文记录：nr=16、eps=0.5 → lamR=0.4 时 u/u(Rw)=0.9454、
    L2=7.5e-2；delta=4 时 u/u_plug=0.9677。
    """
    # dc = 1/(delta^2 * eps) 才是「边界层 delta 格」（delta=4, eps=0.5 → 0.125）；
    # lamR 腿按 (lamR/Rw)^2/eps 折算。
    legs = [("lamR=0.4", (0.4 / RW16) ** 2 / 0.5), ("delta=4", 1.0 / (4.0 ** 2 * 0.5))]
    print("=== _source eps 口径 A/B（均匀 eps=0.5 台面）===")
    for tag, dc in legs:
        for mode, env in (("eps=1.0(现)", "0"), ("eps=真实", "1")):
            os.environ["AX_EPS_SOURCE"] = env
            r = child(dc, 0.5, 16)
            if "u_max" not in r:
                print(f"  {tag:>9} {mode}: FAILED "
                      f"{r.get('diverged_at') or str(r.get('error', ''))[-260:]}")
                continue
            print(f"  {tag:>9} {mode:>12}: u/u_exact={r['u_max'] / r['u_exact']:.4f} "
                  f"L2={r['l2']:.2e} u_max={r['u_max']:.4e}")
    os.environ.pop("AX_EPS_SOURCE", None)


RW16 = 16 + 0.5


def main(part=None):
    if part == "conv":
        convergence()
        return
    if part == "delta":
        delta_study()
        return
    if part == "beta":
        beta_vs_delta()
        return
    if part == "epssource":
        eps_source_ab()
        return
    print(f"Brinkman pipe bench  nr={NR} nu={NU} a={ACC:.1e} steps={STEPS} "
          f"(稳态门: {CHECK}->{STEPS} 变化)")
    rows = []
    for eps in EPS_LIST:
        for lr in LAM_R:
            r = leg(eps, lr)
            rows.append(r)
            if "u_max" in r:
                print(f"  leg eps={eps:.1f} lamR={lr:6.2f}: "
                      f"u/u(Rw)={r['u_max'] / r['u_exact']:.4f} "
                      f"u/u(R_eff)={r['u_max'] / r['u_exact_eff']:.4f} "
                      f"L2={r['l2']:.1e} 稳态变={r['steady_change']:.1e} "
                      f"Re_adv={r['re_adv']:.2f}", flush=True)
            else:
                print(f"  leg eps={eps:.1f} lamR={lr:6.2f}: "
                      f"{r.get('diverged_at', 'FAILED')} {str(r.get('error', ''))[:90]}",
                      flush=True)
    table(rows)

    ok = [r for r in rows if "u_max" in r]
    print("\n=== 判决：三个区间的幅值与剖面 ===")
    for tag, grp in (("Poiseuille(lamR<0.3)", [r for r in ok if r["lamR"] < 0.3]),
                     ("Brinkman 中间带", [r for r in ok if 0.3 <= r["lamR"] <= 30]),
                     ("Darcy-plug(lamR>30)", [r for r in ok if r["lamR"] > 30])):
        if not grp:
            continue
        rat = np.array([r["u_max"] / r["u_exact"] for r in grp])
        rat_e = np.array([r["u_max"] / r["u_exact_eff"] for r in grp])
        l2 = np.array([r["l2"] for r in grp])
        l2e = np.array([r["l2_eff"] for r in grp])
        print(f"  {tag:>22} n={len(grp)}  "
              f"u/u(Rw=nr+.5) ∈ [{rat.min():.4f},{rat.max():.4f}]  "
              f"L2 ≤ {l2.max():.2e}   |   u/u(nr+2/3) ∈ "
              f"[{rat_e.min():.4f},{rat_e.max():.4f}]  L2 ≤ {l2e.max():.2e}")
    bad = [(r["nr"], round(r["lamR"], 2), f"{r['steady_change']:.1e}")
           for r in ok if r["steady_change"] > 1e-3]
    print(f"  未达稳态（变化 >1e-3）: {bad or '无'}")
    unsafe = [(round(r["lamR"], 2), round(r["re_adv"], 2))
              for r in ok if r["re_adv"] > 3.0]
    print(f"  越出对流窗口 Re_adv>3 的腿: {unsafe or '无'}")

    print("\n=== eps 记账的两条独立理论界 ===")
    print("  (a) 固定 lamR（Dc ∝ 1/eps）：u = (a/(nu*Dc))*f(lamR) => 比值应 = 1.800")
    for lr in (0.02, 6.0, 180.0):
        g = {r["eps"]: r for r in ok if abs(r["lamR"] - lr) < 1e-9}
        if len(g) == 2:
            print(f"    lamR={lr:7.2f}  u(.9)/u(.5) = "
                  f"{g[0.9]['u_max'] / g[0.5]['u_max']:7.4f}")
    print("  (b) 固定 Dc：低阻端 u ∝ eps（体力带 eps）；高阻端 eps 相消 => 比值应 = 1")
    for dc in (1e-5, 1e2):
        u = {}
        for eps in EPS_LIST:
            r = child(dc, eps)
            u[eps] = r.get("u_max", float("nan"))
        expect = 1.8 if dc < 1e-3 else 1.0
        print(f"    Dc={dc:.0e} (lamR~{grid(NR)[0] * np.sqrt(0.5 * dc):.2f})  "
              f"u(.9)/u(.5) = {u[0.9] / u[0.5]:7.4f}  期望 {expect:.4f}")

    print("\n=== 极高 beta（隐式阻力）可用性 ===")
    for r in sorted(ok, key=lambda x: x["beta"])[-5:]:
        print(f"    beta={r['beta']:8.3e} (lamR={r['lamR']:6.1f}) "
              f"u/u_exact={r['u_max'] / r['u_exact']:.4f} L2={r['l2']:.2e} "
              f"Re_adv={r['re_adv']:.2f}")

    convergence()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--_run":
        res = run_child(float(sys.argv[2]), float(sys.argv[3]),
                        int(sys.argv[4]) if len(sys.argv) > 4 else NR)
        print("RESULT " + json.dumps(res))
    else:
        main(part=sys.argv[1] if len(sys.argv) > 1 else None)
