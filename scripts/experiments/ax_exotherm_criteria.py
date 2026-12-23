"""ax_exotherm_criteria -- 为什么 ax 颗粒中心缺失实验那样的放热峰？（判据台）

三假设的定量判据（全部从一条腿自己的 checkpoint + sampling 现算，不引用外部结论）：

  H1 "放热不够多"   ->  绝热可释放焓 ΔT_ad(t) = E_rxn_remaining(t) / C_true(t)
                       与「剩余显热亏欠」 deficit(t) = C_true(t)*(T_bath - Tbar(t)) 之比
  H2 "传热太快"     ->  固相被气固交换钉住：局域超额上限 ΔT_cap = q_src/h_eff，
                       实测 max(TS-TF)；整体电导有**两个口径**：
                         G_circ = Q_net/(T_bath - Tbar)            Q_net 含 Q_rxn
                         G_ht   = (Q_exch + Q_rad)/(T_bath - Tbar) 不含反应热
                       两口径**都不可用作临界判据**（ 撤回）：
                       G_circ 的分子含 Q_rxn ⇒ Q_rxn/G_circ 循环（Q_exch+Q_rad -> 0 时
                       它恒等于 ΔT/(RT^2/Ea)，与 Q_rxn 大小无关）；G_ht 不含反应热，
                       但 Q_exch 与 Q_rad 近抵消时病态（688 K m3 t=450 s: -0.557 与
                       +0.593 得 0.036 W ⇒ 比值 19.4x，是抵消噪声）。且两者都不按实验
                       过冲排序 ⇒ **本台只印诊断量、不出"临界/点火"结论**，更不得据此
                       选「哪个温度该出峰」（见 ax_exotherm_missing_peak 的撤回横幅与
                       ax_exotherm_peak_accepted 的登记）。
  H3 "孔隙气流太快" ->  粒子内 |v|/自由流 + 对流项 eps*rho*cp*u*gradT 与 q_rxn 之比

输出：文本表 + PNG（中心温度族 / 亏欠-剩余放热赛跑 / 源项与累积放热）。

用法：.venv/Scripts/python.exe scripts/experiments/ax_exotherm_criteria.py
      .venv/Scripts/python.exe scripts/experiments/ax_exotherm_criteria.py \
          --leg ofcp_T879_park5 --t-bath 879 --scheme park5

`--scheme` 选择**腿实际跑的那套反应**（默认 m3 = Park model-3 三反应；park5 = Park 2010
model-1 五反应）。两套的反应表、放热池、阈值 Ea 都不同，配错不会报错，只会印出一份
物理上不可能的账（见 SCHEMES 上方注释）。
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Leg directories (checkpoint AND sampling, always the same root -- reading a
# checkpoint from one run against another run's series would mix two solutions)
# follow tscan_data's SAMPLING_ROOT, so an archived family can be read in place by
# setting LBM_SAMPLING_ROOT instead of copying it back into the repository root,
# where it would collide with a live leg of the same name.  Default = ROOT, so
# every reading taken before is byte-identical.
sys.path.insert(0, os.path.join(ROOT, "scripts", "experiments"))
from tscan_data import SAMPLING_ROOT  # noqa: E402

DX, DT = 1.0e-3, 5.0e-3
TREF, TSCALE = 250.0, 2050.0
CPF, R_GAS, SIG = 1000.0, 8.314, 5.67e-8
CP = {"wood": 2400.0, "intermediate": 1500.0, "char": 1500.0}
FIX3 = ("wood", "intermediate", "char")
RX = (("M1 wood->tar", 2.0e10, 147996.9, 110000.0, "wood"),
      ("M2 wood->inter", 2.51e7, 116402.5, 0.0, "wood"),
      ("M3 inter->char", 1.38e10, 157975.3, -210000.0, "intermediate"))
# Park 2010 model-1 (Table 3, five reactions) = the `park5` family: the three wood
# routes are ENDOTHERMIC (+64 kJ/kg) and the two tar routes are the only exothermic
# steps (-42 kJ/kg).  A table built for one scheme must NEVER be applied to the other:
# every energy/Semenov column below reads its reaction table, its exothermic pool
# species and its threshold Ea from SCHEMES[scheme], and the wrong pairing is invisible
# in the numbers (it only shows as a physically impossible budget).
RX_PARK5 = (("P1 wood->char", 3.27e6, 111700.0, 64000.0, "wood"),
            ("P2 wood->tar", 1.08e10, 148000.0, 64000.0, "wood"),
            ("P3 wood->gas", 4.38e9, 152700.0, 64000.0, "wood"),
            ("P4 tar->char", 1.00e5, 108000.0, -42000.0, "tar"),
            ("P5 tar->gas", 4.28e6, 108000.0, -42000.0, "tar"))
# Park 2010 Table 10, "proposed" (six reactions) = the `park6` family.  The exotherm
# moves onto the INTERMEDIATE route (R4 `intermediate => char`, -300 kJ/kg), and the
# intermediate is a SOLID species that stays inside the particle -- that is the whole
# reason this family exists (model-1's exotherm is 2 tar routes whose tar is swept out
# of the 12.7 mm particle before it can decompose).  R5/R6 are model-1's P4/P5 at the
# PUBLISHED pre-exponential; R4 is 1:1, so unlike model-3's 0.65 there is no yield
# factor to fold in.
RX_PARK6 = (("R1 wood->tar", 1.08e10, 148000.0, 80000.0, "wood"),
            ("R2 wood->gas", 4.38e9, 152700.0, 80000.0, "wood"),
            ("R3 wood->inter", 3.75e6, 111700.0, 80000.0, "wood"),
            ("R4 inter->char", 1.38e10, 161000.0, -300000.0, "intermediate"),
            ("R5 tar->char", 1.00e5, 108000.0, -42000.0, "tar"),
            ("R6 tar->gas", 4.28e6, 108000.0, -42000.0, "tar"))
# park6comsol = the SAME six-reaction topology at the COMSOL model's
# parameter-estimation INITIAL values (docs/comsol/pyrolysis_wood_reaction_parameters.txt
# with every *_opt = 0).  Only three numbers differ from RX_PARK6 above: the three wood
# routes carry +50 kJ/kg instead of +80, R4 carries -200 instead of -300, and
# A(wood -> intermediate) is 1.0e7 instead of 3.75e6.  Every A and Ea of the tar routes,
# the topology and the pool species are identical.  A single 736 K leg of this
# parameterisation exists (archived at _archive/park6_comsol__0543/) and shows
# the only genuine thermal excursion at 736 K in this campaign: +12.258 K, fallback
# 11.585 K, where park5 reads +0.281 K and model-3 +0.443 K, both monotone.
RX_PARK6COMSOL = (("R1 wood->tar", 1.08e10, 148000.0, 50000.0, "wood"),
                  ("R2 wood->gas", 4.38e9, 152700.0, 50000.0, "wood"),
                  ("R3 wood->inter", 1.0e7, 111700.0, 50000.0, "wood"),
                  ("R4 inter->char", 1.38e10, 161000.0, -200000.0, "intermediate"),
                  ("R5 tar->char", 1.00e5, 108000.0, -42000.0, "tar"),
                  ("R6 tar->gas", 4.28e6, 108000.0, -42000.0, "tar"))
# scheme -> (rx, pool species, sampling stem, pool dH [J/kg], Semenov Ea, pool factor,
#            Chinese pool name, label, field that measures the pool, sampling statistic
#            ("end" for a monotone terminal product, "peak" for a consumed intermediate),
#            does the pool grow (True = the column is the UNRELEASED exotherm,
#            False = the pool is consumed, so the column is the RELEASED one))
SCHEMES = {
    "m3": (RX, "intermediate", "char_S_global_integral", 210000.0, 157975.0, 1.0 / 0.65,
           "中间体", "M3", "char", "end", True),
    "park5": (RX_PARK5, "tar", "tar_S_global_integral", 42000.0, 108000.0, 1.0,
              "焦油", "park5", "tar", "peak", False),
    "park6": (RX_PARK6, "intermediate", "intermediate_S_global_integral", 300000.0,
              161000.0, 1.0, "中间体", "park6", "intermediate", "peak", False),
    "park6comsol": (RX_PARK6COMSOL, "intermediate", "intermediate_S_global_integral",
                    200000.0, 161000.0, 1.0, "中间体", "park6comsol", "intermediate",
                    "peak", False),
}
T_BATH = 736.0


def read_series(d, stem):
    h = os.path.join(d, stem + ".csv")
    if not os.path.exists(h):
        return None
    try:
        a = np.loadtxt(h, delimiter=",", skiprows=2)
    except Exception:
        return None
    return a if (a.ndim == 2 and a.shape[0] > 2) else None


def ring_vol(nr, nz):
    return (2.0 * np.pi * (np.arange(nr) + 0.5) * DX * DX ** 2)[:, None] * np.ones((1, nz))


def load_ckpt(ck_dir, step):
    hits = glob.glob(os.path.join(ck_dir, f"step_0*{step}.npz"))
    return dict(np.load(hits[0], allow_pickle=False)) if hits else None


def fields(f, t_bath, rx):
    T = TREF + TSCALE * np.asarray(f["TS_S"], dtype=np.float64)
    TF = TREF + TSCALE * np.asarray(f["TF_S"], dtype=np.float64)
    solid = np.asarray(f["solid"], dtype=np.float64)
    m = solid > 0.0
    nr, nz = T.shape
    W = np.where(m, ring_vol(nr, nz), 0.0)
    sp = {n: np.asarray(f[f"specie_{n}_S"], dtype=np.float64)
          for n in ("wood", "intermediate", "char", "tar")}
    rhos = np.maximum(np.asarray(f["rhos"], dtype=np.float64), 1e-30)
    tot = sum(sp[n] for n in FIX3)
    cps = sum(CP[n] * sp[n] for n in FIX3) / np.maximum(tot, 1e-30)
    c_sm = cps * rhos                       # 模型口径（rhos 冻结）
    c_true = sum(CP[n] * sp[n] for n in FIX3)   # 真实体热容 J/(m3K)
    h_sav = (np.asarray(f["TS_exchangeCoef"], dtype=np.float64)
             * np.asarray(f["TS_exchangeSurface"], dtype=np.float64))
    rho_l = np.asarray(f["rho"], dtype=np.float64)
    a = DT * h_sav * (1.0 / np.maximum(CPF * rho_l, 1e-30) + 1.0 / np.maximum(c_sm, 1e-30))
    h_eff = h_sav * (1.0 - np.exp(-a)) / np.maximum(a, 1e-12)
    q_exch = h_eff * (TF - T)
    srad = np.asarray(f["TS_radiation_surface"], dtype=np.float64)
    eps = np.asarray(f["TS_emissivity"], dtype=np.float64)
    q_rad = eps * SIG * srad / DX * (-(T - t_bath) * (T + t_bath) * (T * T + t_bath ** 2))
    q_rxn = np.zeros_like(T)
    for nm, A, Ea, dH, reac in rx:
        q_rxn += (-dH) * A * np.exp(-Ea / (R_GAS * np.maximum(T, 1.0))) * np.maximum(sp[reac], 0.0)
    v = np.sqrt((np.asarray(f["v"], dtype=np.float64) ** 2).sum(axis=2))
    out = dict(T=T, TF=TF, W=W, m=m, sp=sp, h_eff=h_eff, q_exch=q_exch, q_rad=q_rad,
               q_rxn=q_rxn, c_sm=c_sm, c_true=c_true, v=v,
               C_model=float((c_sm * W).sum()), C_true=float((c_true * W).sum()),
               Q_rxn=float((q_rxn * W).sum()), Q_exch=float((q_exch * W).sum()),
               Q_rad=float((q_rad * W).sum()))
    out["Tbar"] = float((T * c_sm * W).sum()) / float((c_sm * W).sum())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--leg", default="ofcp_T736_paperprop",
                    help="输出目录后缀，例如 ofcp_T736_paperprop")
    ap.add_argument("--t-bath", type=float, default=T_BATH)
    ap.add_argument("--scheme", choices=sorted(SCHEMES), default="m3",
                    help="reaction table the leg actually ran (m3 = Park model-3, "
                         "park5 = Park model-1); the two are not interchangeable")
    ap.add_argument(
        "--out",
        default=None,
        help="figure (PNG) path; the numbers are only printed -- to archive them, "
        "redirect stdout (or run this under park5_report_snapshot.py), and note that "
        "an --out without a supported image suffix silently skips the plot",
    )
    a = ap.parse_args()
    ck = os.path.join(str(SAMPLING_ROOT), "ckpt_" + a.leg)
    sa = os.path.join(str(SAMPLING_ROOT), "sampling_" + a.leg)
    Tb = a.t_bath
    (rx, pool_sp, pool_stem, pool_dH, ea_sem, pool_factor, pool_cn, lbl, pool_rem_field,
     pool_stat, pool_grows) = SCHEMES[a.scheme]

    steps = sorted(int(os.path.basename(p).split("_")[1].split(".")[0])
                   for p in glob.glob(os.path.join(ck, "step_*.npz")))
    pool_g = read_series(sa, pool_stem)
    if pool_g is not None and pool_g.shape[0] > 2:
        pool_ref = (float(pool_g[-1, 1]) if pool_stat == "end"
                    else float(np.max(pool_g[:, 1])))
    else:
        pool_ref = 0.0
    E3 = pool_ref * pool_factor
    E3_TOT = pool_dH * E3
    e3_hdr = "E3rem" if pool_grows else "E3rel"
    print(f"leg = {a.leg}   scheme = {a.scheme} ({lbl})   T_bath = {Tb:.0f} K   "
          f"ckpt frames = {len(steps)}")
    print(f"由 sampling 反推：{pool_cn}{'终值' if pool_stat == 'end' else '峰值(下界)'} "
          f"{E3*1e3:.6f} g -> {lbl} {'可用' if pool_grows else '已发生'}总放热 {E3_TOT:.1f} J")

    print(f"\n{'t':>6} {'Tbar':>7} {'Cmod':>6} {'Ctrue':>6} {'deficit':>8} {'stor':>6} "
          f"{'Qrxn':>7} {'Qexc':>7} {'Qrad':>7} {'Ecum':>7} {'Gcirc':>6} {'Q/Gc':>6} "
          f"{'G_ht':>6} {'Q/Ght':>6} {'RT2/Ea':>7} "
          f"{e3_hdr:>7} {'adT_ad':>7} {'|v|_in':>8}")
    rows = []
    prev = None
    Ecum = 0.0
    for st in steps:
        f = load_ckpt(ck, st)
        if f is None:
            continue
        d = fields(f, Tb, rx)
        t = float(f["t"])
        m_pool = float((d["sp"][pool_rem_field] * d["W"]).sum())
        if pool_grows:
            E3rem = max(E3_TOT - pool_dH * m_pool * pool_factor, 0.0)
        else:
            E3rem = max(pool_dH * (E3 - m_pool * pool_factor), 0.0)
        deficit = d["C_true"] * (Tb - d["Tbar"])
        dTdt = (d["Tbar"] - prev["Tbar"]) / (t - prev["t"]) if prev else np.nan
        stor = d["C_model"] * dTdt if prev else np.nan
        Qnet = d["Q_rxn"] + d["Q_exch"] + d["Q_rad"]
        # 电导只在真正"欠温"时才有意义；越过炉温后商发散，必须挡住
        gap = Tb - d["Tbar"]
        # G_circ 由**含反应热**的净值反解 => Q_rxn/G_circ 是循环比值，只作诊断留档
        Gcirc = Qnet / gap if (prev and gap > 1.0) else np.nan
        QoverGc = d["Q_rxn"] / Gcirc if (Gcirc == Gcirc and abs(Gcirc) > 1e-12) else np.nan
        # G_ht 不含反应热 => 可用的（非循环）集总 Semenov 口径
        Ght = (d["Q_exch"] + d["Q_rad"]) / gap if (prev and gap > 1.0) else np.nan
        QoverGht = d["Q_rxn"] / Ght if (Ght == Ght and abs(Ght) > 1e-12) else np.nan
        if prev:
            Ecum += 0.5 * (d["Q_rxn"] + prev["Q_rxn"]) * (t - prev["t"])
        Tbar_react = max(d["Tbar"], 400.0)
        RT2Ea = R_GAS * Tbar_react ** 2 / ea_sem
        adT = E3rem / max(d["C_true"], 1e-9)
        vin = float(np.median(d["v"][d["m"]]))
        rows.append((t, d, E3rem, deficit, adT, stor, Qnet, Gcirc, QoverGc, RT2Ea, Ecum,
                     Ght, QoverGht))
        g_s = f"{Gcirc:6.3f}" if Gcirc == Gcirc else "   ---"
        q_s = f"{QoverGc:6.1f}" if QoverGc == QoverGc else "   ---"
        h_s = f"{Ght:6.3f}" if Ght == Ght else "   ---"
        qh_s = f"{QoverGht:6.1f}" if QoverGht == QoverGht else "   ---"
        print(f"{t:6.0f} {d['Tbar']:7.2f} {d['C_model']:6.2f} {d['C_true']:6.2f} "
              f"{deficit:8.1f} {stor:6.2f} {d['Q_rxn']:7.3f} {d['Q_exch']:7.3f} "
              f"{d['Q_rad']:7.3f} {Ecum:7.1f} {g_s} {q_s} {h_s} {qh_s} {RT2Ea:7.1f} "
              f"{E3rem:7.1f} {adT:7.1f} {vin:8.3e}")
        prev = {"t": t, "Tbar": d["Tbar"], "Q_rxn": d["Q_rxn"]}

    if rows:
        print("\n判据解读：")
        # 本台**不出**临界/点火结论（ 撤回两处旧判读）：
        #   (a) G_circ = Q_net/gap 的分子含 Q_rxn => Q_rxn/G_circ 是循环比值
        #       （Q_exch+Q_rad -> 0 时它恒等于 gap/(RT^2/Ea)，与 Q_rxn 大小无关）；
        #   (b) G_ht = (Q_exch+Q_rad)/gap 在两者近抵消时病态：688 K m3 t=450 s
        #       Q_exch=-0.557、Q_rad=+0.593 => 和 0.036 W，G_ht=0.0031 W/K，
        #       比值被抬到 19.4x —— 那是抵消噪声，不是临界性。
        # 两个口径都不按实验过冲排序 => 不得据本判据选「哪个温度该出峰」。
        hot = max(rows[1:], key=lambda r: r[1]["Q_rxn"])
        (t, d, E3rem, deficit, adT, stor, Qnet, Gcirc, QoverGc, RT2Ea, Ecum,
         Ght, QoverGht) = hot
        print(f"  峰值反应热帧 t={t:.0f} s: Tbar={d['Tbar']:.2f} K (还差 {Tb-d['Tbar']:.2f} K), "
              f"Q_rxn={d['Q_rxn']:.3f} W (Q_exch {d['Q_exch']:.3f}, Q_rad {d['Q_rad']:.3f})")
        print(f"  [诊断,循环口径] Q_rxn/G_circ = {QoverGc:.1f} K  (分子含反应热 => 循环，不判临界)")
        print(f"  [诊断,非循环] Q_rxn/G_ht = {QoverGht:.1f} K vs RT^2/Ea = {RT2Ea:.1f} K "
              f"-> 比值 {QoverGht/RT2Ea:.2f}x  (近抵消时病态，同样不判临界)")
        print("  本台自 2026-10-15 起不再输出临界/点火结论：两个电导口径分别循环与病态，"
              "且都不按实验过冲排序。")
        (t, d, E3rem, deficit, adT, stor, Qnet, Gcirc, QoverGc, RT2Ea, Ecum,
         Ght, QoverGht) = rows[len(rows) // 3]
        print(f"  代表性 t={t:.0f} s: deficit={deficit:.1f} J  {e3_hdr}={E3rem:.1f} J  "
              f"{e3_hdr}/deficit={E3rem/max(deficit,1e-9):.2f}  ΔT_ad={adT:.1f} K")
        print(f"  累计净反应热 ∫Q_rxn dt(全程) = {rows[-1][10]:.1f} J "
              f"({lbl} 总放热 {E3_TOT:.1f} J)")
        print(f"  C_model = {d['C_model']:.2f} J/K (冻结 rhos) vs C_true = {d['C_true']:.2f} J/K "
              f"-> 容量放大 {d['C_model']/max(d['C_true'],1e-9):.2f}x")
        tmax = max(rows, key=lambda r: r[1]["Tbar"])
        print(f"  粒子均值最高 {tmax[1]['Tbar']:.2f} K @ {tmax[0]:.0f} s "
              f"-> 相对炉温 {tmax[1]['Tbar']-Tb:+.2f} K (负 deficit = 过冲)")

    out = a.out or os.path.join(ROOT, "_viz_flow_attribution", "sweep",
                                f"exotherm_criteria_{a.leg}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(16.5, 4.6))
        ts = [r[0] for r in rows]
        ax[0].plot(ts, [r[1]["T"][0, 150] for r in rows], "o-", label="TS_center")
        ax[0].plot(ts, [r[1]["TF"][0, 150] for r in rows], "s--", label="TF_center")
        ax[0].axhline(Tb, color="k", lw=0.8, ls=":", label=f"furnace {Tb:.0f} K")
        ax[0].set_xlabel("t (s)"); ax[0].set_ylabel("T (K)")
        ax[0].set_title("(a) centre: solid vs gas"); ax[0].legend(fontsize=8)
        ax[1].plot(ts, [r[3] for r in rows], "o-", label="sensible deficit (J)")
        ax[1].plot(ts, [r[2] for r in rows], "s-", label=f"{lbl} exotherm left (J)")
        ax[1].plot(ts, [r[4] for r in rows], "^-", label="adiabatic dT of what is left (K)")
        ax[1].set_xlabel("t (s)"); ax[1].set_title("(b) deficit vs unreleased exotherm")
        ax[1].legend(fontsize=8)
        ax[2].plot(ts, [r[1]["Q_rxn"] for r in rows], "o-", label="Q_rxn (W)")
        ax[2].plot(ts, [r[1]["Q_rad"] for r in rows], "s-", label="Q_rad (W)")
        ax[2].plot(ts, [r[1]["Q_exch"] for r in rows], "^-", label="Q_exch (W)")
        ax[2].plot(ts, [r[6] for r in rows], "k--", lw=0.8, label="sum (W)")
        ax[2].axhline(0, color="gray", lw=0.6)
        ax[2].set_xlabel("t (s)"); ax[2].set_title("(c) global source terms")
        ax[2].legend(fontsize=8)
        fig.suptitle(f"ax exotherm criteria -- {a.leg}  (T_bath = {Tb:.0f} K)", fontsize=11)
        fig.tight_layout()
        fig.savefig(out, dpi=130)
        print(f"\nPNG -> {out}")
    except Exception as e:      # 绘图失败不影响判据
        print(f"\n(plot skipped: {type(e).__name__}: {e})")


if __name__ == "__main__":
    main()
