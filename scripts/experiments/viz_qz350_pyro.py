"""热解快照序列 -> 场图 + 转化时间序列（qz350 生产口径）。

读 `runs/<RUN>/full_snap_*.npz`（run_qz350_full.py 的 LBM_QZ_SNAP 产物），
按轴对称体积权重 2*pi*r*dr*dz 统计，所以"剩余 %"是真的质量分数而不是格数比。

用法：
  python scripts/experiments/viz_qz350_pyro.py [run_id] [对照 run_id]
默认 run_id = qz350_pyro_coarse。给第二个 run 时，床层径向 wood 剖面会把两套
网格叠在一起（粗网格橙、对照蓝），直接比转化锋面位置。
"""
import os
import re
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

RUN = sys.argv[1] if len(sys.argv) > 1 else "qz350_pyro_coarse"
RUN2 = sys.argv[2] if len(sys.argv) > 2 else None      # 可选：叠一张对照
DIR = os.path.join("runs", RUN)
# dx 反推：qz350 系列（全算例粗/细孪生 + 床段子算例）只有 0.5mm / 0.25mm 两档，
# 且 nr 精确对应 —— 粗 nr=49 (0.5mm)、细/床段 nr=97~99 (0.25mm)。按 nr 判档最稳，
# 因为床段 Lz 只有 35mm（nz=140），用 Lz/nz 会把 dx 算成 2.5mm（10×）。
# 需要时用 LBM_QZ_DX 直接盖。
V_REF, V_SCALE = 300.0, 1000.0


def _snaps(run=None):
    dirn = os.path.join("runs", run or RUN)
    if not os.path.isdir(dirn):
        raise SystemExit(f"没有目录 {dirn}")
    out = []
    for f in sorted(os.listdir(dirn)):
        m = re.match(r"^full_snap_(\d+)\.npz$", f)
        if m:
            out.append((int(m.group(1)), os.path.join(dirn, f)))
    if not out:
        raise SystemExit(f"{dirn} 里没有 full_snap_*.npz")
    return out


def _load(path):
    d = np.load(path)
    s = np.asarray(d["solid"], dtype=np.float64)
    nr, nz = s.shape
    _env_dx = os.environ.get("LBM_QZ_DX")
    if _env_dx:
        dx = float(_env_dx)
    else:
        # qz350 系列按 nr 判档：粗网格 nr=49 -> 0.5mm，细/床段 nr>=60 -> 0.25mm。
        dx = 5.0e-4 if nr < 60 else 2.5e-4
    r = (np.arange(nr) + 0.5) * dx
    w = 2.0 * np.pi * r[:, None] * dx * dx          # 环体积 mm^3 -> m^3 差常数
    w = np.broadcast_to(w, (nr, nz))
    out = {
        "t": float(d["t_phys"]),
        "dx": dx,
        "solid": s,
        "w": w,
        "TF": V_REF + np.asarray(d["TF"], dtype=np.float64) * V_SCALE,
        "TS": V_REF + np.asarray(d["TS"], dtype=np.float64) * V_SCALE,
        "sp": {k[3:]: np.asarray(d[k], dtype=np.float64)
               for k in d.files if k.startswith("sp_")},
    }
    return out


def mass(d, name):
    a = d["sp"].get(name)
    return float("nan") if a is None else float((a * d["w"]).sum())


def main():
    sn = _snaps()
    data = [_load(p) for _, p in sn]
    d0, dN = data[0], data[-1]
    DX = dN["dx"]
    wood0 = mass(d0, "wood")
    _s20 = _s2N = None
    data2 = None
    if RUN2:
        sn2 = _snaps(RUN2)
        data2 = [_load(p) for _, p in sn2]
        _s20, _s2N = data2[0], data2[-1]
        # 两条腿的步长不同（粗 1 步=0.5ms、细 0.25ms），末态时刻会差一截
        # （60s vs 50s）。叠图必须对齐到**公共时刻**，否则看起来像网格效应。
        _tc = min(dN["t"], _s2N["t"])
        dN = min(data, key=lambda d: abs(d["t"] - _tc))
        _s2N = min(data2, key=lambda d: abs(d["t"] - _tc))
        print(f"对齐到公共时刻 t = {dN['t']:g}s（{RUN}）/ {_s2N['t']:g}s（{RUN2}）")

    print(f"run = {RUN}   snapshots = {len(data)}   DX = {DX*1e3:g} mm")
    # 百分比的参照是**第一个快照**（t=10s / 细网格 t=5s），不是 t=0：那时 wood
    # 转化还不到 0.01%，可以当 t=0 用，但别把它说成"初始值"。
    print(f"参照 = 首个快照 t={d0['t']:g}s 的 wood 总量 {wood0:.6e}（kg，含 2πr·dx² 权）")
    # 单位提醒：FIX 物种（wood/char/intermediate）是 kg/m3 表观密度；非 FIX 物种
    # （N2/tar/syngas）是**质量分数 Y**（实测三者和 ≈1.0 而 rho≈1.06）⇒ tar/syngas
    # 列是 ΣY·V 的体积权，**不能**和 wood 的 kg 直接相加或相比，只能看趋势。
    print(f"{'t[s]':>8s}{'wood 剩%':>10s}{'char 产率%':>12s}{'ΣY·V tar':>12s}"
          f"{'ΣY·V syngas':>13s}{'床TS max':>10s}{'锥TS mean':>11s}")
    for d in data:
        bed = (d["solid"] > 0.0) & (d["solid"] < 1.0)
        cone = d["solid"] >= 1.0
        print(f"{d['t']:8.1f}{100*mass(d,'wood')/max(wood0,1e-30):10.2f}"
              f"{100*mass(d,'char')/max(wood0,1e-30):12.3f}"
              f"{mass(d,'tar'):12.4e}{mass(d,'syngas'):12.4e}"
              f"{d['TS'][bed].max():10.1f}"
              f"{d['TS'][cone].mean() if cone.any() else float('nan'):11.1f}")

    nr, nz = dN["solid"].shape
    fig, axes = plt.subplots(3, 3, figsize=(13.5, 9.6))
    ext = [0, nz * DX * 1e3, 0, nr * DX * 1e3]
    # 床层只有 3mm 厚（夹在两层石英棉之间）——在全域图上就是一条线，看不出
    # 转化锋面。所以第一行给全域，第二行专门放大床层。
    # 放大窗口**从数据推**而不是写死 180–200mm：全算例里床在 z=187–190，床段
    # 子算例里换成局部 22–25mm，写死就会两者只能用其一。
    _wr = np.nonzero(d0["sp"]["wood"].max(axis=0) > 0.0)[0] \
        if "wood" in d0["sp"] else np.array([], dtype=int)
    if _wr.size:
        jb0 = max(0, int(_wr.min() - 8e-3 / DX))
        jb1 = min(nz, int(_wr.max() + 1 + 6e-3 / DX))
    else:
        jb0, jb1 = 0, nz
    ib0 = min(int(15e-3 / DX), nr - 2)
    ext_b = [jb0 * DX * 1e3, jb1 * DX * 1e3, ib0 * DX * 1e3, nr * DX * 1e3]

    def _panel(ax, arr, ttl, cmap, e, vmin=None, vmax=None, bad=None, tsub=None):
        if arr is None:
            ax.axis("off")
            return
        cm = plt.get_cmap(cmap).copy()
        cm.set_bad(bad or "0.88")
        im = ax.imshow(np.ma.masked_invalid(arr), origin="lower", extent=e,
                       cmap=cm, aspect="auto", vmin=vmin, vmax=vmax,
                       interpolation="nearest")
        if tsub is None:
            tsub = "t=%.0fs" % dN["t"]
        ax.set_title(f"{ttl}   {tsub}", fontsize=9)
        ax.set_xlabel("z (mm)")
        ax.set_ylabel("r (mm)")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    # TF 只在气相有意义（solid>=1 里 TF_S 是 TS_S 的镜像），TS 只在有固相的地方
    # 有意义（气相区是 300K 的无效值）。两边都遮掉，图才读得懂：TF 与 TS 正好互补。
    gas = dN["solid"] < 1.0
    _panel(axes[0][0], np.where(gas, dN["TF"], np.nan), "TF 气相 [K]",
           "inferno", ext, 300, 1150)
    _panel(axes[0][1], np.where(dN["solid"] > 0.0, dN["TS"], np.nan),
           "TS 固相 [K]", "inferno", ext, 300, 1150)
    _panel(axes[0][2], np.where(gas, dN["sp"].get("tar"), np.nan),
           "tar 气相 [kg/m3]", "PuBu", ext, 0, None)

    def _bed(a):
        return None if a is None else a[ib0:, jb0:jb1]

    # wood 的色标钉在**床层**初值上：全域 max 也是 600，但床层里沿 z 平均后
    # 只有外围被吃掉一点，用 600 的量程会把转化锋面压成一片同色。
    _bed_rows = np.nonzero(((d0["solid"] > 0) & (d0["solid"] < 1)).any(axis=0))[0]
    if "wood" in d0["sp"] and _bed_rows.size:
        w0max = float(d0["sp"]["wood"][:, _bed_rows].max())
    else:
        w0max = float(d0["sp"]["wood"].max()) if "wood" in d0["sp"] else 1.0
    _panel(axes[1][0], _bed(d0["sp"].get("wood")), "wood 参照态", "YlOrBr", ext_b,
           0.0, 1.05 * w0max, tsub="t=%.0fs（首个快照）" % d0["t"])
    # 直接画"转化率"而不是 wood/char 的绝对值：60 s 的锋面只有 ~2.5mm 厚，
    # 用绝对值看只是一条同色细边，用 0-1 的转化率才看得出锋面在哪、有多陡。
    if "wood" in d0["sp"] and "wood" in dN["sp"]:
        conv = 1.0 - dN["sp"]["wood"] / np.maximum(d0["sp"]["wood"], 1e-30)
        conv = np.where(d0["sp"]["wood"] > 0.0, conv, np.nan)
        _panel(axes[1][1], _bed(conv), "wood 转化率 1−w/w0", "magma", ext_b, 0.0, 1.0)
    else:
        _panel(axes[1][1], _bed(dN["sp"].get("char")), "char", "Greys", ext_b)

    # 径向剖面只沿**装 wood 的那几行**（bio_bed，z=187–190）平均：三层床里
    # 两层石英棉的 wood 恒 0，混进去平均会把量级稀释 ~4.7 倍。
    # 给了第二个 run 时，把两个网格的 wood 剖面叠在同一张图上比锋面位置。
    ax = axes[1][2]
    r = (np.arange(nr) + 0.5) * DX * 1e3
    bed_rows = np.nonzero(d0["sp"]["wood"].max(axis=0) > 0.0)[0] \
        if "wood" in d0["sp"] else np.nonzero(
            ((dN["solid"] > 0) & (dN["solid"] < 1)).any(axis=0))[0]
    if bed_rows.size:
        for nm, c in (("wood", "C1"), ("char", "0.35"),
                      ("intermediate", "C4")):
            if nm in dN["sp"]:
                ax.plot(r, dN["sp"][nm][:, bed_rows].mean(axis=1), "-",
                        color=c, lw=1.5, label=f"{nm}  t={dN['t']:.0f}s")
        if "wood" in d0["sp"]:
            ax.plot(r, d0["sp"]["wood"][:, bed_rows].mean(axis=1), "--",
                    color="C1", lw=1.0, alpha=0.7, label="wood  t=0")
    if RUN2:
        _r2 = (np.arange(_s2N["solid"].shape[0]) + 0.5) * _s2N["dx"] * 1e3
        _rows2 = np.nonzero(_s20["sp"]["wood"].max(axis=0) > 0.0)[0]
        if _rows2.size:
            # 对照曲线不进主图例（主图例已经有 4 条），只在下面的放大插图里标注
            ax.plot(_r2, _s20["sp"]["wood"][:, _rows2].mean(axis=1), "--",
                    color="C0", lw=1.0, alpha=0.7)
            ax.plot(_r2, _s2N["sp"]["wood"][:, _rows2].mean(axis=1), "-",
                    color="C0", lw=1.8)
    ax.set_xlabel("r (mm)")
    ax.set_ylabel("kg/m3（bio_bed 内沿 z 平均）")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6.3, loc="lower left")
    ax.set_title("床层径向剖面（转化锋面）", fontsize=9)
    # 对照时锋面差只有 ~0.15 mm，在全量程上两条线是重合的 —— 加一个小插图把
    # r=21..24.5 放大，否则"看不出差别"和"完全一致"分辨不了。
    if RUN2 and bed_rows.size and _s2N is not None:
        _r2v = (np.arange(_s2N["solid"].shape[0]) + 0.5) * _s2N["dx"] * 1e3
        _rows2 = np.nonzero(_s20["sp"]["wood"].max(axis=0) > 0.0)[0]
        zi = ax.inset_axes([0.30, 0.07, 0.66, 0.50])
        zi.plot(r, dN["sp"]["wood"][:, bed_rows].mean(axis=1), "-",
                color="C1", lw=1.8, label=f"{RUN} ({DX*1e3:g}mm)")
        if _rows2.size:
            zi.plot(_r2v, _s2N["sp"]["wood"][:, _rows2].mean(axis=1), "--",
                    color="C0", lw=1.8, label=f"{RUN2} ({_s2N['dx']*1e3:g}mm)")
        zi.set_xlim(21.0, 24.6)
        zi.set_ylim(-30, 680)
        zi.tick_params(labelsize=7)
        zi.grid(alpha=0.25)
        zi.set_ylabel("kg/m3", fontsize=7)
        zi.legend(fontsize=6.8, loc="lower left")
        zi.set_title("锋面放大（t 已对齐）", fontsize=7.5)

    ts = [d["t"] for d in data]
    ax = axes[2][0]
    ax.plot(ts, [100 * mass(d, "wood") / max(wood0, 1e-30) for d in data],
            "o-", color="C1", label="wood 剩余 %")
    # char / intermediate 和 wood 同为 kg/m3 表观密度 ⇒ 都以初始 wood 归一
    for nm, c, mk in (("char", "0.35", "s-"), ("intermediate", "C4", "^-")):
        if nm in dN["sp"]:
            ax.plot(ts, [100 * mass(d, nm) / max(wood0, 1e-30) for d in data],
                    mk, color=c, label=f"{nm} 产率 %（对齐 wood 初值）")
    ax.set_xlabel("t (s)")
    ax.set_ylabel("% of initial wood")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    ax.set_title("固相转化序列（同 kg/m3 口径）", fontsize=9)

    # 温度历史不要只给 max/mean —— 那是"最热一格"和"整体平均"，恰好掩盖了
    # 这张图真正要回答的问题：**床层跟不跟得上炉温**。改成按半径取样：
    #   · 壁温取最外一圈气相格（right 边界就在 r=nr*DX 上，该格的 TF 就是 BC 值）
    #   · 床内取若干净半径在床层中段 z 的 TS
    # 等温炉时壁温是水平线；20 K/min ramp 时是斜线，一眼能看出各半径落后多少。
    ax = axes[2][1]
    _mb = int(_wr[len(_wr) // 2]) if _wr.size else nz // 2
    ax.plot(ts, [d["TF"][-1, _mb] for d in data], "-", color="C0", lw=2.2,
            label="壁温（最外圈气相格）")
    for rt in (0.5, 5.0, 10.0, 15.0, 20.0, 23.0):
        ir = min(int(rt * 1e-3 / DX), nr - 1)
        ax.plot(ts, [d["TS"][ir, _mb] for d in data], ".-", lw=1.2,
                label=f"床 TS @ r={rt:g}mm")
    ax.set_xlabel("t (s)")
    ax.set_ylabel("K")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6.5, loc="lower right")
    ax.set_title("床内各半径温度 vs 壁温（跟不跟得上）", fontsize=9)

    ax = axes[2][2]
    # 只画非 FIX 物种（N2/tar/syngas 同为质量分数 Y，口径一致）。intermediate 是
    # FIX（kg/m3），混进来会因为数值区间巧合而看起来可比，实际上不可比 —— 它已经
    # 放在左边的"固相转化序列"里了。
    for nm, c in (("tar", "C0"), ("syngas", "C2")):
        if nm in dN["sp"]:
            ax.plot(ts, [mass(d, nm) for d in data], "o-", color=c, label=nm)
    ax.set_yscale("log")
    ax.set_xlabel("t (s)")
    ax.set_ylabel("ΣY·V (体积权，无量纲)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    ax.set_title("气相产物（质量分数积分，不是 kg）", fontsize=9)

    fig.suptitle(f"qz350 热解 | {RUN}"
                 + (f"  vs  {RUN2}" if RUN2 else "")
                 + f" | {RUN} 末态 t={dN['t']:.0f}s  DX={DX*1e3:g}mm"
                   f"（等温炉或 ramp 看左下角壁温曲线）", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = f"scripts/experiments/qz350_pyro_{RUN.split('_')[-1]}.png"
    fig.savefig(out, dpi=125)
    print(f"\nsaved {out}")

    # 末态径向 wood 剖面（看锋面在哪）。只沿装 wood 的那几行平均。
    bed_rows = np.nonzero(d0["sp"]["wood"].max(axis=0) > 0.0)[0] \
        if "wood" in d0["sp"] else np.array([], dtype=int)
    if bed_rows.size:
        r = (np.arange(nr) + 0.5) * DX * 1e3
        w0 = d0["sp"]["wood"][:, bed_rows].mean(axis=1)
        w1 = dN["sp"]["wood"][:, bed_rows].mean(axis=1)
        has = (w0 > 1e-9) | (w1 > 1e-9)
        conv = np.where(w0 > 1e-9, 1.0 - w1 / np.maximum(w0, 1e-30), 0.0)
        # 只打印**已开始转化**的那几格 + 一格过渡 —— 细网格 96 格全部 100%
        # 时会刷出 90+ 行同样的数字，读不出任何信息。未转化内核改成一行汇总。
        hot = np.nonzero(has & (conv > 2e-3))[0]
        if hot.size:
            i0 = max(0, int(hot.min()) - 1)
            i1 = min(nr, int(hot.max()) + 2)
            print(f"\n床层径向 wood（bio_bed 内沿 z 平均，t={d0['t']:.0f}s -> "
                  f"{dN['t']:.0f}s，kg/m3）:")
            for i in range(i0, i1):
                if has[i]:
                    print(f"  r={r[i]:5.2f}mm  {w0[i]:8.1f} -> {w1[i]:8.1f}"
                          f"   (剩 {100*w1[i]/max(w0[i],1e-30):5.1f}%  conv {100*conv[i]:5.1f}%)")
            cold = np.nonzero(has & (conv <= 2e-3))[0]
            if cold.size:
                # 未转化内核的质量占比（按 2*pi*r*dr 权）
                wt = 2 * np.pi * r[cold] * DX
                print(f"  ── 未转化内核 r <= {r[cold].max():5.2f}mm，"
                      f"{cold.size} 格，占床 wood 质量 "
                      f"{100*wt.sum()/(2*np.pi*r[has]*DX).sum():.1f}%")
        else:
            print(f"\n床层径向 wood：全场转化均 <0.2%（t={dN['t']:.0f}s），"
                  f"wood 载量范围 r={r[has].min():.2f}–{r[has].max():.2f}mm")


if __name__ == "__main__":
    main()
