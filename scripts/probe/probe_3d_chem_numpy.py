"""NumPy 复刻 LBM3D AB 模式单格点化学管线, 定位 t≈23 s 崩溃的 NaN 来源。

按 LBM3D/_evolution.py (_ab_macro_scalar_dense + _ab_scalar_collide_source) 与
common/_reaction_base.py (update_dS) 的**精确公式**逐格点复刻每个 AB 步:

  1. 碰撞+源+流送 (内部格点, u≈0, 无散度): Σg' = raw_S + dS   [非 FIX]
     FIX:  S += dS (带消耗上限 + max(rho,1) 上限)
  2. 宏量恢复: phi = ΣG (raw, kg/m^3); Yall = 1 + phi_tar + phi_syn (N2 raw=1)
     S = phi/Yall (质量分数); raw_S = phi
  3. update_dS: 解析指数积分 consumed = phi*(1-exp(-k*dt)), 稀缺缩放,
     反应热 dT 路由到 TS/TF (生产口径**不裁**: dT = -dH/(rho*cp*v_scale);
     下面代码里的 |dT|<=5K/步 是本探针自带的保护, 不是生产路径的限幅), drho = dS_tar+dS_syn
  4. 换热: dT_TS = h*a*(TF-TS)*dt/(cp_s*rhos*v_scale) 等
  5. TS.S = max(0, TS.S + dT); TF.S = max(0, TF.S + dT)
     rho += drho

对崩溃窗口附近的代表性格点状态做网格扫描, 报告任何 NaN/Inf 的产生点。
"""
import itertools

import numpy as np

# ── 物理参数 (thick_particle_3d.yaml) ──
DT = 1e-3
V_SCALE = 1000.0          # normalized K → K (Trange 300-1300)
V_REF = 300.0
CP_S = 1500.0             # J/kgK  (capacity 1500, SPECIE_UNIT.MASS? -> capacity_m)
CP_F = 1000.0             # J/kgK
H_EX = 1000.0 * 100.0     # exchangeCoef * exchangeSurface (W/m^3/K)
R = 8.314
A = [1.08e10, 4.38e9, 3.75e6, 1.38e10, 1.0e5, 4.28e6]
EA = [148000.0, 152700.0, 111700.0, 161000.0, 108000.0, 108000.0]
DH = [80000.0, 80000.0, 80000.0, -300000.0, -42000.0, -42000.0]
# 反应物: R1..R6 → (物种, FIX?): wood(FIX), wood(FIX), wood(FIX), int(FIX), tar(非FIX), tar(非FIX)
# dS 贡献 (coef = -reactant + product)
# R1 wood->tar:  wood -1, tar +1
# R2 wood->syngas: wood -1, syngas +1
# R3 wood->int: wood -1, int +1
# R4 int->char: int -1, char +1
# R5 tar->char: tar -1, char +1
# R6 tar->syngas: tar -1, syngas +1

FIX_NAMES = ["wood", "intermediate", "char"]
GAS_NAMES = ["tar", "syngas"]
N = 5  # wood, intermediate, char, tar, syngas (FIX first)


def arrhenius(T, i):
    return A[i] * np.exp(-EA[i] / (R * T))


def step(state, dt=DT, verbose=False):
    """One AB macro-step for an interior porous cell (u≈0).

    state: dict with:
      S: np.array(5)  — wood,int,char FIX 密度 (kg/m^3); tar,syngas 质量分数
      phi: np.array(2) — tar, syngas raw 浓度 (kg/m^3) (Σg)
      rhos: float — 固相密度 (kg/m^3)
      rho: float — 流体密度
      TS: float — 固相温度 (K)
      TF: float — 流体温度 (K)
    Returns new state dict (or the NaN marker dict).
    """
    S = np.array(state["S"], dtype=np.float64)       # 3: wood,int,char (FIX, kg/m^3)
    phi = np.array(state["phi"], dtype=np.float64)   # 2: tar,syngas raw 浓度 (kg/m^3)
    Sfrac = np.array(state["Sfrac"], dtype=np.float64)  # 2: tar,syngas 质量分数
    rhos = float(state["rhos"])
    rho = float(state["rho"])
    TS = float(state["TS"])
    TF = float(state["TF"])

    # ── 0. 归一化 (_ab_macro_scalar_dense): S_fraction = phi/Yall ──
    N2_raw = 1.0
    Yall = N2_raw + phi[0] + phi[1]
    if Yall > 1e-20:
        Sfrac = phi / Yall
    else:
        Sfrac = np.zeros(2)

    # ── update_dS ──
    TS_n = (TS - V_REF) / V_SCALE  # normalized
    if not (np.isfinite(TS)) or TS_n < 0 or TS_n > 1.5:
        return {"nan_at": "TS.normalized", "TS": TS, "TS_n": TS_n}

    k1, k2, k3 = arrhenius(TS, 0), arrhenius(TS, 1), arrhenius(TS, 2)
    k4 = arrhenius(TS, 3)
    k5, k6 = arrhenius(TF, 4), arrhenius(TF, 5)

    def consumed(phi_r, k):
        k_dt = k * dt
        if k_dt < 1e-3:
            return phi_r * k_dt
        return phi_r * (1.0 - np.exp(-k_dt))

    c1 = consumed(S[0], k1)            # wood→tar
    c2 = consumed(S[0], k2)            # wood→syngas
    c3 = consumed(S[0], k3)            # wood→int
    c4 = consumed(S[1], k4)            # int→char
    phi_tar_conc = Sfrac[0] * rho      # 非 FIX 反应物浓度 (代码实际用法)
    c5 = consumed(phi_tar_conc, k5)    # tar→char
    c6 = consumed(phi_tar_conc, k6)    # tar→syngas

    dS = np.zeros(5)
    dS[0] = -(c1 + c2 + c3)            # wood
    dS[1] = c3 - c4                    # intermediate
    dS[2] = c4 + c5                    # char
    dS[3] = c1 - c5 - c6               # tar (kg/m^3 浓度增量)
    dS[4] = c2 + c6                    # syngas

    # ── 稀缺缩放 (update_dS): 负 dS 物种不超过存量 ──
    avail = np.zeros(5)
    avail[0] = S[0]
    avail[1] = S[1]
    avail[2] = S[2]
    avail[3] = phi_tar_conc   # 与代码一致: avail = S*rho
    avail[4] = Sfrac[1] * rho
    dH_solid = 0.0
    dH_gas = 0.0
    # R1,R2,R3 (wood, solid): dH_solid; R4 (int, solid): dH_solid;
    # R5,R6 (tar, gas): dH_gas
    dH_solid = DH[0] * c1 + DH[1] * c2 + DH[2] * c3 + DH[3] * c4
    dH_gas = DH[4] * c5 + DH[5] * c6
    for j in range(5):
        if dS[j] < 0.0 and avail[j] > 0.0 and dS[j] < -avail[j]:
            scale = -avail[j] / dS[j]
            dS *= scale
            dH_solid *= scale
            dH_gas *= scale
            if verbose:
                print(f"    scarcity scale={scale:.6g} on species {j}")

    # ── 反应热路由 (生产不裁; 下面的 ±5 K 是本探针的局部保护) ──
    dT_solid = 0.0
    if dH_solid != 0.0:
        dT_solid = -dH_solid / (CP_S * max(rhos, 1e-12) * V_SCALE)
        dT_solid = max(dT_solid, -5.0 / V_SCALE)
        dT_solid = min(dT_solid, 5.0 / V_SCALE)
    dT_gas_ts = 0.0
    if dH_gas != 0.0:
        if True:  # 多孔格点 solid<1 → 路由到 TF
            dT_gas_ts = -dH_gas / (CP_F * max(rho, 1e-12) * V_SCALE)
            dT_gas_ts = max(dT_gas_ts, -5.0 / V_SCALE)
            dT_gas_ts = min(dT_gas_ts, 5.0 / V_SCALE)

    # ── 换热 (_ab_macro_scalar_dense, solid>0) ──
    dT_ex_ts = 0.0
    dT_ex_tf = 0.0
    if rhos > 1e-12:
        dH_ex = H_EX * (TF - TS) * dt
        dT_ex_ts = dH_ex / (CP_S * rhos * V_SCALE)
        dT_ex_tf = -dH_ex / (CP_F * max(rho, 1e-12) * V_SCALE)

    # ── 应用 (碰撞源注入后 Σ 不变式) ──
    # FIX: S += dS, 消耗上限 + min(max(rho,1))
    for j in range(3):
        d = dS[j]
        if d < 0.0 and -d > S[j]:
            d = -S[j]
        S[j] = S[j] + d
        S[j] = min(S[j], max(rho, 1.0))
        if S[j] < 0.0:
            S[j] = 0.0
    # 非 FIX: phi += dS (raw 浓度)
    phi[0] += dS[3]
    phi[1] += dS[4]
    Sfrac = np.zeros(2)
    # drho
    rho_new = rho + (dS[3] + dS[4])
    # TS/TF
    TS_new = TS + (dT_solid + dT_ex_ts) * V_SCALE
    TF_new = TF + (dT_gas_ts + dT_ex_tf) * V_SCALE
    TS_new = max(0.0, TS_new)
    TF_new = max(0.0, TF_new)

    out = {
        "S": S,
        "phi": phi,
        "Sfrac": Sfrac,
        "rhos": rhos,
        "rho": rho_new,
        "TS": TS_new,
        "TF": TF_new,
    }
    for kk, v in out.items():
        if isinstance(v, np.ndarray):
            if not np.all(np.isfinite(v)):
                return {"nan_at": f"state.{kk}", "vals": v, "dS": dS,
                        "c": [c1, c2, c3, c4, c5, c6], "Sfrac": Sfrac,
                        "phi_tar_conc": phi_tar_conc, "rho": rho, "Yall": Yall}
        else:
            if not np.isfinite(v):
                return {"nan_at": f"state.{kk}", "val": v, "dS": dS,
                        "c": [c1, c2, c3, c4, c5, c6], "Sfrac": Sfrac,
                        "phi_tar_conc": phi_tar_conc, "rho": rho, "Yall": Yall}
    return out


def run_cell(S0, phi0, rhos0, rho0, TS0, TF0, nsteps=400, verbose=False):
    st = {"S": np.array(S0, float), "phi": np.array(phi0, float),
          "Sfrac": np.zeros(2),
          "rhos": rhos0, "rho": rho0, "TS": TS0, "TF": TF0}
    trail = []
    for n in range(nsteps):
        st = step(st, verbose=verbose)
        if "nan_at" in st:
            return n, st
        trail.append((st["TS"], st["S"][0], st["S"][1], st["S"][2],
                      st["phi"][0], st["phi"][1], st["rho"]))
    return None, trail


def main():
    # 崩溃窗口 (t≈22.5s, TS_c=666K) 附近的状态网格
    print("=== 扫描崩溃窗口代表性状态 ===")
    hits = 0
    for (S_w, S_i, S_c, TS0, rho0) in itertools.product(
        [300.0, 250.0, 150.0, 60.0],   # wood kg/m^3
        [8.0, 40.0, 120.0],            # intermediate
        [0.5, 5.0, 20.0],              # char
        [666.0, 900.0, 1100.0, 1300.0],
        [1.0, 2.0, 5.0, 10.0],
    ):
        st = {"S": np.array([S_w, S_i, S_c], float),
              "phi": np.array([0.05 * rho0, 0.02 * rho0], float),
              "Sfrac": np.array([0.05, 0.02], float),
              "rhos": S_w + S_i + S_c, "rho": rho0,
              "TS": TS0, "TF": 873.0}
        res = run_cell(st["S"], st["phi"], st["rhos"], rho0, TS0, 873.0,
                       nsteps=300)
        if res[0] is not None:
            hits += 1
            n, info = res
            print(f"  NaN at step {n}: S_w={S_w} S_i={S_i} S_c={S_c} "
                  f"TS0={TS0} rho0={rho0}")
            print(f"    {info}")
            if hits >= 3:
                break
    if hits == 0:
        print("  无 NaN (300 步内) — 单格点闭合数学不产生 NaN")

    # 热失控单格点跟踪
    print("\n=== 热失控单格点轨迹 (TS0=900, wood=300, rho=2) ===")
    n, trail = run_cell([300.0, 8.0, 0.5], [0.1, 0.04], 308.0, 2.0,
                        900.0, 873.0, nsteps=200)
    if n is not None:
        print(f"  NaN at step {n}: {trail if False else ''}")
    else:
        for k, t in enumerate(trail[::10]):
            print(f"  step {k*10}: TS={t[0]:7.1f} wood={t[1]:9.3f} "
                  f"int={t[2]:9.3f} char={t[3]:9.4f} "
                  f"phi_tar={t[4]:9.4f} phi_syn={t[5]:9.4f} rho={t[6]:9.3f}")
    return hits


if __name__ == "__main__":
    main()
