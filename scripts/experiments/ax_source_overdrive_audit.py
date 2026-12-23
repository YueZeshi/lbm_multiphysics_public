"""#31 预登记测量（§22.5 的下一步）：开源腿到底把颗粒吹冷了多少、通过哪条通道。

三支读数，全部只读 VTS + sampling CSV，不 import 求解器、不改任何参数：

A. 连续方程闭合：颗粒包络面的质量外流 + 包络内累积 对账 化学产气率。
   若 |u| 是「过驱动」，外流会系统性大于产气需求；若只是连续性要求的输运，比值 ≈ 1。
B. Darcy 反算倍率：逐格 u_Darcy = |∇p|/(3ρ·β)... 即 u_D = (|∇ρ|/ρ)/3 / β，
   β = ε·(ν_lu/ρ)·Dc_lu（与 `_flow.py::_acceleration` 的 Rong2010 Eq.(5) 同式），
   p_lu = ρ_lu/3。报 |u|_实测 / u_Darcy 的中位/分位，两腿同表。
C. 焓通道：包络面平流功率 ∮ C_g (u·n) Tf dA，以及「质量源没带焓」造成的能量漏
   Q_leak = C_g·⟨Tf⟩·ṁ/ρ_config，对账两腿的实测能量差 ΔE = ∫[C_s ΔTs + C_g ΔTf]dV。
   C_g 按本实现口径（ρ_config·cp）与 OF 口径（ε·ρ·cp ≈ 207）各报一次。

用法（仓库根，PYTHONPATH 指向本树 src）：
  python scripts/experiments/ax_source_overdrive_audit.py \
      --cfg-a configs/ax688_long_strictzh.yaml --vtk-a vtk_ax688_long_strictzh \
      --smp-a sampling_ax688_long_strictzh \
      --cfg-b configs/ax688_long_strictzh_drho.yaml --vtk-b vtk_ax688_long_strictzh_drho \
      --smp-b sampling_ax688_long_strictzh_drho --frames 150,300,420,600
"""
from __future__ import annotations

import argparse
import math
import os

import numpy as np
import yaml

TWO_PI = 2.0 * math.pi
CS2_LU = 1.0 / 3.0  # lattice pressure p_lu = cs²·rho_lu, cs² = 1/3
OF_GAS_CAPACITY = 207.0  # J/m³K, porGasiFoam 孔隙气体积容量 ε·ρ·cp（源码口径，见 memory）


def _const(node, default=None):
    """config 里物性既可以是标量也可以是 {type, value}。"""
    if node is None:
        return default
    if isinstance(node, dict):
        if str(node.get("type", "constant")).lower() != "constant":
            raise ValueError(f"本工具只支持 constant 物性，收到 {node.get('type')}")
        return float(node["value"])
    return float(node)


class Leg:
    """一条腿：配置常数 + VTS 帧读出 + 产气率。"""

    def __init__(self, tag, cfg_path, vtk_dir, smp_dir):
        with open(cfg_path, encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        self.tag = tag
        self.vtk_dir = vtk_dir
        self.cfg_name = os.path.basename(cfg_path)
        sp, tc, fp = cfg["spaceControl"], cfg["timeControl"], cfg["flowProperties"]
        self.dx = float(sp["DX"])
        self.dt = float(tc["DT"])
        self.nu_phys = _const(fp["viscosity"])
        self.rho_cfg = _const(cfg["initialCondition"]["flow"]["rho"], 1.0)
        tfp, tsp = cfg["thermalPropertiesFluid"], cfg["thermalPropertiesSolid"]
        self.cp_g = _const(tfp["capacity"])
        self.cp_s = _const(tsp["capacity"])
        self.alpha_g = _const(tfp["thermalDiff"])
        part = cfg["initialCondition"]["solid"]["particle"]
        self.rho_zone = float(part["rho"])
        self.eps0 = float(part["porosity"])
        self.dc0_phys = float(part["darcy"])
        self.h_exch = float(part.get("exchangeCoef", 0.0))
        self.surf_exch = float(part.get("exchangeSurface", 0.0))
        # 渗透率 UDF（yaml 字面量）：Dc(X) = 1/((1-X)/Dc_wood + X/Dc_char)
        udf = part.get("darcyUdf")
        self.dc_char_phys = None
        if udf:
            needle = "X/1.25e4"
            if needle in udf:
                self.dc_char_phys = 1.25e4
            else:
                raise ValueError(f"darcyUdf 形式超出本工具认知，需手工登记: {udf}")
        # 导出量（格子单位）
        self.nu_lu = self.nu_phys * self.dt / self.dx**2
        self.c_g = self.rho_cfg * self.cp_g            # J/m³K, 本实现的气相体积容量
        self.c_s = self.rho_zone * self.cp_s           # J/m³K, 固相（bulk 口径）
        self.u_conv = self.dx / self.dt                # LU -> m/s
        self._cache = {}
        self._load_rates(smp_dir)

    # ── VTS ──────────────────────────────────────────────────────────────
    def frame(self, t_s):
        step = int(round(t_s / self.dt))
        path = os.path.join(self.vtk_dir, f"{self.tag}_{step}.vts")
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        key = (step, os.path.getmtime(path))
        if self._cache.get("key") != key:
            self._cache = {"key": key, "d": self._read(path)}
        return self._cache["d"]

    @staticmethod
    def _read(path):
        import pyvista as pv

        g = pv.read(path)
        nr, nz, _ = g.dimensions
        n = nr * nz

        def a(name, nc=1):
            v = np.asarray(g.point_data[name]).reshape(n, nc)
            cols = [v[:, c].reshape((nr, nz), order="F") for c in range(nc)]
            return cols[0] if nc == 1 else np.stack(cols, axis=-1)

        out = {"nr": nr, "nz": nz}
        for k in ("rho", "Ts", "Tf", "solid"):
            out[k] = a(k)
        out["u"] = a("velocity", 3)
        out["hx"] = a("solid_fluid_exchange_coef")
        out["hs"] = a("solid_fluid_exchange_surface")
        return out

    # ── 产气率（sampling CSV）───────────────────────────────────────────
    def _load_rates(self, smp_dir):
        def col(name):
            p = os.path.join(smp_dir, f"{name}_S_global_integral.csv")
            v = np.genfromtxt(p, delimiter=",", skip_header=2)
            return np.asarray(v[:, 0], float), np.asarray(v[:, 1], float)

        t, wood = col("wood")
        _, inter = col("intermediate")
        _, char = col("char")
        m0 = float(wood[0])
        gas_born = m0 - (wood + inter + char)      # 已离开固相、进入气相的总质量 [kg]
        self.t_s, self.m0, self.gas_born = t, m0, gas_born

    def window(self, t0, t1):
        """窗口 [t0,t1] 的产气率与固相失重率（端点差分，kg/s）。"""
        i0 = int(np.argmin(np.abs(self.t_s - t0)))
        i1 = int(np.argmin(np.abs(self.t_s - t1)))
        dt = self.t_s[i1] - self.t_s[i0]
        mdot_gas = (self.gas_born[i1] - self.gas_born[i0]) / dt
        return i0, i1, dt, mdot_gas

    # ── 几何 ─────────────────────────────────────────────────────────────
    def geom(self, d):
        nr, nz = d["nr"], d["nz"]
        i = np.arange(nr)[:, None]
        j = np.arange(nz)[None, :]
        r_c = (i + 0.5) * self.dx                    # 格心半径
        r_face = i * self.dx                         # 面 i-1/i 的半径 = i·dx
        vol = TWO_PI * np.broadcast_to(r_c, (nr, nz)) * self.dx**2   # 环带体积
        return r_c, r_face, vol, nz


def envelope_flux(d, leg, mask, geom):
    """包络面（mask 与非 mask 之间）的向外通量，按径向/轴向分开。

    返回 (mdot_r, mdot_z, qadv_r, qadv_z, area)，
    qadv_* 是 ∮(u·n)Tf dA（未乘容量）。注意颗粒坐在受迫贯穿流里，
    包络面的绝对读数由贯穿流主导，只有 B−A 差值才携带「源造成的额外输运」。
    """
    r_c, r_face, vol, nz = geom
    rho, u, Tf = d["rho"], d["u"], d["Tf"]
    up = u[..., 0] * leg.u_conv          # m/s, 径向（+r）
    wp = u[..., 1] * leg.u_conv          # m/s, 轴向（+z）
    rho_p = rho * leg.rho_cfg            # kg/m³
    out = [0.0, 0.0, 0.0, 0.0, 0.0]

    def add(p_in, q_in, f_rho, f_u, f_T, A, slot):
        """面通量：p→q 方向为正；sgn 把「离开颗粒」定为正。"""
        # 形状守卫：面积/场数组一旦因 newaxis 升维，广播会把积分悄悄放大几十倍
        if A.shape != p_in.shape or f_rho.shape != p_in.shape or f_u.shape != p_in.shape:
            raise ValueError(f"face array shape mismatch: A{A.shape} rho{f_rho.shape} "
                             f"u{f_u.shape} vs mask{p_in.shape}")
        sgn = np.where(p_in, 1.0, -1.0)
        sel = p_in ^ q_in
        out[slot] += float(np.sum(np.where(sel, sgn * f_rho * f_u * A, 0.0)))
        out[slot + 2] += float(np.sum(np.where(sel, sgn * f_u * f_T * A, 0.0)))
        out[4] += float(np.sum(np.where(sel, A, 0.0)))

    # 径向面：p=(i,j) 与 q=(i+1,j)（axis0 = r），法向 +r，面半径 = (i+1)·dx
    A = TWO_PI * r_face[1:, 0][:, None] * np.ones((1, nz)) * leg.dx
    add(mask[:-1, :], mask[1:, :],
        0.5 * (rho_p[:-1, :] + rho_p[1:, :]), 0.5 * (up[:-1, :] + up[1:, :]),
        0.5 * (Tf[:-1, :] + Tf[1:, :]), A, 0)
    # 轴向面：p=(i,j) 与 q=(i,j+1)（axis1 = z），法向 +z，面半径 = 格心 r_c
    A = TWO_PI * r_c * np.ones((1, nz - 1)) * leg.dx
    add(mask[:, :-1], mask[:, 1:],
        0.5 * (rho_p[:, :-1] + rho_p[:, 1:]), 0.5 * (wp[:, :-1] + wp[:, 1:]),
        0.5 * (Tf[:, :-1] + Tf[:, 1:]), A, 1)
    return tuple(out)


def channel_outflow(d, leg, geom):
    """整条通道两端（j=0 入口面 / j=nz−1 出口面）的质量/体积/焓流量。

    返回 (m_in, m_out, m_net, v_net, q_net)，q_net = ∮(u·n)Tf dA（流出域外为正，
    未乘容量）。净外流必须等于域内产生率，否则速度场与连续方程不自洽。
    """
    r_c, r_face, vol, nz = geom
    rho_p = d["rho"] * leg.rho_cfg
    wp = d["u"][..., 1] * leg.u_conv
    Tf = d["Tf"]
    A = TWO_PI * r_c[:, 0] * leg.dx                     # (nr,)
    m_in = float(np.sum(rho_p[:, 0] * wp[:, 0] * A))
    m_out = float(np.sum(rho_p[:, -1] * wp[:, -1] * A))
    v_net = float(np.sum(wp[:, -1] * A) - np.sum(wp[:, 0] * A))
    q_net = float(np.sum(Tf[:, -1] * wp[:, -1] * A) - np.sum(Tf[:, 0] * wp[:, 0] * A))
    return m_in, m_out, m_out - m_in, v_net, q_net


def darcy_ratio(d, leg, mask, geom, solid0):
    """逐格 |u|_实测 对 u_Darcy = (|∇p|/ρ)/β 的倍率（全在格子单位内）。"""
    r_c, r_face, vol, nz = geom
    rho, u, solid = d["rho"], d["u"], d["solid"]
    nr = d["nr"]
    X = np.clip(1.0 - solid / np.maximum(solid0, 1e-9), 0.0, 1.0)
    if leg.dc_char_phys is not None:
        dc_phys = 1.0 / ((1.0 - X) / leg.dc0_phys + X / leg.dc_char_phys)
    else:
        dc_phys = np.full_like(X, leg.dc0_phys)
    dc_lu = dc_phys * leg.dx**2
    eps = np.maximum(1.0 - solid, 1e-6)
    beta = eps * (leg.nu_lu / np.maximum(rho, 1e-6)) * dc_lu      # 每步阻尼
    drho_dr = np.zeros_like(rho)
    drho_dz = np.zeros_like(rho)
    drho_dr[1:-1, :] = (rho[2:, :] - rho[:-2, :]) * 0.5
    drho_dr[0, :] = rho[1, :] - rho[0, :]
    drho_dr[-1, :] = rho[-1, :] - rho[-2, :]
    drho_dz[:, 1:-1] = (rho[:, 2:] - rho[:, :-2]) * 0.5
    drho_dz[:, 0] = rho[:, 1] - rho[:, 0]
    drho_dz[:, -1] = rho[:, -1] - rho[:, -2]
    a_press = CS2_LU * np.sqrt(drho_dr**2 + drho_dz**2) / np.maximum(rho, 1e-6)
    u_darcy = np.full(rho.shape, np.nan)
    np.divide(a_press, np.maximum(beta, 1e-30), out=u_darcy, where=beta > 0)
    umag = np.sqrt(u[..., 0] ** 2 + u[..., 1] ** 2)
    m = np.full(rho.shape, np.nan)
    np.divide(umag, u_darcy, out=m, where=np.isfinite(u_darcy) & (u_darcy > 0))
    s = mask & np.isfinite(m) & (u_darcy > 1e-8)
    return m[s], umag[mask], u_darcy[s], beta[mask], X[mask]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg-a", required=True)
    ap.add_argument("--vtk-a", required=True)
    ap.add_argument("--smp-a", required=True)
    ap.add_argument("--cfg-b", required=True)
    ap.add_argument("--vtk-b", required=True)
    ap.add_argument("--smp-b", required=True)
    ap.add_argument("--tag-a", default=None)
    ap.add_argument("--tag-b", default=None)
    ap.add_argument("--frames", default="30,150,300,420,600")
    ap.add_argument("--of-capacity", type=float, default=OF_GAS_CAPACITY)
    args = ap.parse_args()

    tag_a = args.tag_a or os.path.splitext(os.path.basename(args.cfg_a))[0]
    tag_b = args.tag_b or os.path.splitext(os.path.basename(args.cfg_b))[0]
    A = Leg(tag_a, args.cfg_a, args.vtk_a, args.smp_a)
    B = Leg(tag_b, args.cfg_b, args.vtk_b, args.smp_b)
    frames = [float(x) for x in args.frames.split(",")]

    for leg in (A, B):
        print(f"[{leg.tag}] cfg={leg.cfg_name} DX={leg.dx:g} DT={leg.dt:g} "
              f"nu_lu={leg.nu_lu:.6g} Dc0_lu={leg.dc0_phys*leg.dx**2:.6g} "
              f"rho_cfg={leg.rho_cfg:g} C_g={leg.c_g:g} J/m3K  C_s={leg.c_s:.4g} J/m3K  "
              f"m0={leg.m0:.6e} kg")
    print(f"OF 孔隙气容量口径 = {args.of_capacity:g} J/m3K  ⇒ 容量倍率 "
          f"{A.c_g/args.of_capacity:.3f}x\n")

    d0 = A.frame(frames[0] if frames[0] > 30 else 0.0)
    solid0 = d0["solid"]
    mask0 = solid0 > 0.3
    r_c, r_face, vol, nz = A.geom(d0)
    v_pel = float(np.sum(vol[mask0]))
    print(f"颗粒包络：{int(mask0.sum())} 格，体积 {v_pel:.4e} m³ "
          f"(解析 4/3πR³ = {4/3*math.pi*0.0127**3:.4e})\n")

    hdr = (f"{'t窗口':>12} {'腿':>7} {'ṁ_prod':>10} {'域净外流':>10} {'连续闭合':>8} "
           f"{'包络净外流':>10} {'(径向)':>9} {'|u|max_lu':>9} {'Darcy中位':>9} "
           f"{'P90':>6} {'Q_leak':>8}")
    print(hdr)
    cum_leak = 0.0
    for k in range(1, len(frames)):
        t0, t1 = frames[k - 1], frames[k]
        dt_w = t1 - t0
        rec = {}
        for leg in (A, B):
            f0, f1 = leg.frame(t0), leg.frame(t1)
            g = leg.geom(f0)
            _, _, _, mdot_prod = leg.window(t0, t1)
            env0 = envelope_flux(f0, leg, mask0, g)
            env1 = envelope_flux(f1, leg, mask0, g)
            env_r = 0.5 * (env0[0] + env1[0])
            env_z = 0.5 * (env0[1] + env1[1])
            qe_r = leg.c_g * 0.5 * (env0[2] + env1[2])
            qe_z = leg.c_g * 0.5 * (env0[3] + env1[3])
            ch0 = channel_outflow(f0, leg, g)
            ch1 = channel_outflow(f1, leg, g)
            net_out = 0.5 * (ch0[2] + ch1[2])
            vol_net = 0.5 * (ch0[3] + ch1[3])
            q_dom = leg.c_g * 0.5 * (ch0[4] + ch1[4])
            closure = net_out / mdot_prod if abs(mdot_prod) > 1e-15 else float("nan")
            umag = np.sqrt((f1["u"][..., 0] ** 2 + f1["u"][..., 1] ** 2))[mask0]
            rat = darcy_ratio(f1, leg, mask0, g, solid0)[0]
            Tf_mean = float(f1["Tf"][mask0].mean())
            q_leak = leg.c_g * Tf_mean * mdot_prod / leg.rho_cfg
            # 颗粒热含量（固相主导）与升温功率
            E_s = lambda f: float(np.sum(f["Ts"][mask0] * vol[mask0])) * leg.c_s
            E_g = lambda f: float(np.sum(f["Tf"][mask0] * vol[mask0])) * leg.c_g
            rec[leg.tag] = dict(mdot=mdot_prod, net=net_out, closure=closure,
                                vol=vol_net, env_r=env_r, env_z=env_z,
                                env=env_r + env_z, qe=qe_r + qe_z, q_dom=q_dom,
                                umax=float(umag.max()), med=float(np.median(rat)),
                                p90=float(np.percentile(rat, 90)), q_leak=q_leak,
                                dE=(E_s(f1) + E_g(f1)) - (E_s(f0) + E_g(f0)),
                                Ts=float(f1["Ts"][mask0].mean()),
                                Tf=Tf_mean)
            print(f"{t0:5.0f}->{t1:5.0f}s {leg.tag[-7:]:>7} {mdot_prod:10.3e} "
                  f"{net_out:10.3e} {closure:8.3f} {env_r+env_z:10.3e} {env_r:9.3e} "
                  f"{umag.max():9.5f} {np.median(rat):9.3f} {np.percentile(rat,90):6.2f} "
                  f"{q_leak:8.3f}")
        a, b = rec[tag_a], rec[tag_b]
        cum_leak += b["q_leak"] * dt_w
        print(f"{'':12} {'差值':>7} Δ域净外流={b['net']-a['net']:10.3e} kg/s  "
              f"(=ṁ_B {b['mdot']:.3e} 的 "
              f"{(b['net']-a['net'])/b['mdot'] if abs(b['mdot'])>1e-15 else float('nan'):.3f}x)"
              f"   Δ体积外流={b['vol']-a['vol']:9.3e} m³/s   Δ|u|max={b['umax']-a['umax']:+.5f} lu")
        print(f"{'':12} {'焓账':>7} 包络面净焓外流 control {a['qe']:8.3f} W  drho {b['qe']:8.3f} W"
              f"  ⇒ Δ={b['qe']-a['qe']:8.3f} W  |  域面净焓外流 Δ={b['q_dom']-a['q_dom']:8.3f} W"
              f"  |  无焓源预测漏 {b['q_leak']:8.3f} W")
        # 能量差：B 相对 A 在包络内少了多少热（累积与窗口增量）
        dE_now = _deficit(A, B, t1, mask0, vol)
        dE_prev = _deficit(A, B, t0, mask0, vol)
        print(f"{'':12} {'差值':>7} Δ域净外流={b['net']-a['net']:10.3e} kg/s  "
              f"(=ṁ_B {b['mdot']:.3e} 的 "
              f"{(b['net']-a['net'])/b['mdot'] if abs(b['mdot'])>1e-15 else float('nan'):.3f}x)"
              f"   Δ|u|max={b['umax']-a['umax']:+.5f} lu")
        print(f"{'':12} {'能量账':>7} ΔE(B-A)={dE_now:9.2f} J  窗口增量={dE_now-dE_prev:9.2f} J  "
              f"| 窗内漏焓={b['q_leak']*dt_w:9.2f} J  累计漏焓={cum_leak:9.2f} J  "
              f"漏/欠账={cum_leak/abs(dE_now) if dE_now else float('nan'):.2f}x")
        print(f"{'':12} {'指纹':>7} 包络内均值 ΔTs(B-A)={b['Ts']-a['Ts']:+7.2f} K  "
              f"ΔTf(B-A)={b['Tf']-a['Tf']:+7.2f} K  比值 "
              f"{(b['Tf']-a['Tf'])/(b['Ts']-a['Ts']) if abs(b['Ts']-a['Ts'])>1e-9 else float('nan'):+.3f}"
              f"  (换热刚性耦合 ⇒ 两相同幅下跌 = 能量被抽走的签名，而非气相单独 artifact)")
        print(f"{'':12} {'升温功率':>7} control {a['dE']/dt_w:8.3f} W  drho {b['dE']/dt_w:8.3f} W  "
              f"⇒ 源令颗粒净热流减少 {(a['dE']-b['dE'])/dt_w:8.3f} W"
              f"（漏焓读数 {b['q_leak']:8.3f} W，OF 容量口径下 {(b['q_leak']*args.of_capacity/A.c_g):8.3f} W）\n")


def _deficit(A, B, t, mask0, vol):
    """B 相对 A 在颗粒包络内少掉的热（J），固相主导、气相按各自容量口径。"""
    fa, fb = A.frame(t), B.frame(t)
    return float(np.sum(((fb["Ts"] - fa["Ts"]) * A.c_s
                         + (fb["Tf"] - fa["Tf"]) * A.c_g)[mask0] * vol[mask0]))


if __name__ == "__main__":
    main()
