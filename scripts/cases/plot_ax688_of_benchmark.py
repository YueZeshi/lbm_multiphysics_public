"""ax 688K macro-TGA ↔ porousGasificationFoam / Park 实验 — 曲线与流场可视化.

输入（三源同列对比，判据与 `scripts/cases/of_macro_tga_anchors.py` 同源）：
  LBM  : `sampling_ax688_viz/`（runner 采样 CSV；第 1 行 = '#,' 元数据，
         第 2 行 = 列名，其后为数据行；global_integral = 环加权 kg，point = 物理量）
  OF   : `data/reference/park_macro_tga/688K/of3d/`（mass_yields 5s + 探针 1s）
  实验 : `data/reference/park_macro_tga/688K/experiment/`（Park massdrop + 温度）
  流场 : `vtk_ax688_viz/*.vts`（pyvista 全场帧，20 s 间隔）

产出（--out-dir，默认 output_ax688_of_compare/）：
  fig_mass_loss.png    固相总质量 + wood 转化率（LBM/OF/实验 + te 锚点）
  fig_char_yield.png   char 产率（+Park/OF 终态锚点）
  fig_temperature.png  中心/表面固相与孔隙气温度 2×2
  fig_field_thermal.png  TS / TF 云图（多时刻）
  fig_field_flow.png     速度矢量 + |u|（多时刻）
  readouts.txt          锚点数字对照表（te / char_final / 峰值温度）

用法:
  python scripts/cases/plot_ax688_of_benchmark.py \
      --sampling sampling_ax688_viz --vtk vtk_ax688_viz \
      --out output_ax688_of_compare [--times 100 300 600] [--tag fresh]
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "data" / "reference" / "park_macro_tga" / "688K"
M0_OF = 5.426060e-03          # OF 初始固相总质量 kg（mass_yields 首行）
PARK_CHAR_FINAL = 0.27        # Park Fig.2 @688K（配置头注释口径）


def read_sampler(path):
    """runner 采样 CSV → (t, v) 两列；第 1 行 '#,' 元数据，第 2 行列名，其后数据。"""
    d = np.genfromtxt(path, delimiter=",", skip_header=2)
    return d[:, 0], d[:, 1]


def crossing(t, y, thr):
    """单调序列首次穿越阈值的线性插值时刻（同 of_macro_tga_anchors.crossing）。"""
    for i in range(1, len(y)):
        a, b = y[i - 1], y[i]
        if (a >= thr > b) or (a < thr <= b):
            return t[i - 1] + (thr - a) / (b - a) * (t[i] - t[i - 1])
    return None


def fmt(v, pat="{:6.1f}"):
    return "  --  " if v is None or (isinstance(v, float) and np.isnan(v)) else pat.format(v)


def load_lbm(sampling_dir):
    def g(name):
        return read_sampler(Path(sampling_dir) / f"{name}.csv")

    t, wood = g("wood_S_global_integral")
    _, inter = g("intermediate_S_global_integral")
    _, char = g("char_S_global_integral")
    _, ts_c = g("TS_center_point")
    _, ts_s = g("TS_surface_point")
    _, tf_c = g("TF_center_point")
    _, tf_s = g("TF_surface_point")
    m0 = wood[0]
    out = dict(t=t, m0=m0,
               Y_solid=(wood + inter + char) / m0,
               wood=wood / m0, char=char / m0,
               ts_c=ts_c, ts_s=ts_s, tf_c=tf_c, tf_s=tf_s)
    out["te_wood10"] = crossing(t, out["wood"], 0.10)
    out["te_wood50"] = crossing(t, out["wood"], 0.50)
    out["te_Ys90"] = crossing(t, out["Y_solid"], 0.90)
    out["te_char90"] = None  # char 终态要在曲线走完后才有意义，图上不标
    return out


def read_cols(path, cols):
    """自动跳过 '#'-注释行后按列位读取；返回 (t, {name: col})。

    OF/实验 CSV 没有裸表头（列名在 '#' 注释里），列位按文件头注释固定。"""
    with open(path, encoding="utf-8") as fh:
        n_comment = 0
        for line in fh:
            if line.startswith("#"):
                n_comment += 1
            else:
                break
    d = np.genfromtxt(path, delimiter=",", skip_header=n_comment)
    return d[:, 0], {k: d[:, i] for k, i in cols.items()}


def load_of(of_dir="of3d"):
    # mass_yields.csv 列位: 0=t, 5=m_total_m0, 6=m_wood_m0, 8=m_char_m0
    t_m, m = read_cols(REF / of_dir / "mass_yields.csv",
                       dict(Y_solid=5, wood=6, char=8))
    # temperature_probes_1s.csv 列位: 0=t, 1=T_gas_center, 3=T_gas_surface,
    #                                  4=Ts_solid_center, 5=Ts_solid_surface
    t_p, p = read_cols(REF / of_dir / "temperature_probes_1s.csv",
                       dict(tgc=1, tgs=3, tsc=4, tss=5))
    out = dict(t=t_m, Y_solid=m["Y_solid"], wood=m["wood"], char=m["char"],
               ts_c=p["tsc"], ts_s=p["tss"], tf_c=p["tgc"], tf_s=p["tgs"])
    out["te_wood10"] = crossing(t_m, m["wood"], 0.10)
    out["te_wood50"] = crossing(t_m, m["wood"], 0.50)
    out["te_Ys90"] = crossing(t_m, m["Y_solid"], 0.90)
    return out, dict(t=t_p, **p)


def load_park():
    t_m, m = read_cols(REF / "experiment" / "massdrop_688K_column.csv",
                       dict(m=1))
    t_T, tp = read_cols(REF / "experiment" / "temperature_park.csv",
                        dict(surface=1, center=2))
    return dict(t=t_m, Y_solid=m["m"],
                t_T=t_T, T_surface=tp["surface"], T_center=tp["center"])


def te_line(ax, t, label, color):
    if t is not None:
        ax.axvline(t, ls=":", lw=1.2, color=color)
        ax.annotate(label, (t, ax.get_ylim()[1]), rotation=90,
                    va="top", ha="right", fontsize=8, color=color)


def fig_mass(lbm, of, park, out_dir, tag, of_label="OF full3D"):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.plot(of["t"], of["Y_solid"], "-C0", lw=1.8, label=of_label + " (porGasiFoam)")
    ax.plot(lbm["t"], lbm["Y_solid"], "-C3", lw=1.8, label="LBM ax (本文)")
    ax.plot(park["t"], park["Y_solid"], "ko", ms=3.5, mfc="none", label="Park 实验")
    ax.set_xlabel("t (s)"); ax.set_ylabel("Y_solid = m_固/m0")
    ax.set_title("固相总质量"); te_line(ax, of["te_Ys90"], "OF Ys90", "C0")
    te_line(ax, lbm["te_Ys90"], f"LBM Ys90", "C3")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(of["t"], of["wood"], "-C0", lw=1.8, label=of_label)
    ax.plot(lbm["t"], lbm["wood"], "-C3", lw=1.8, label="LBM ax (本文)")
    ax.axhline(0.10, color="gray", lw=0.8, ls="--")
    ax.set_xlabel("t (s)"); ax.set_ylabel("m_wood/m0")
    ax.set_title("wood 转化（te 判据 wood≤0.10·m0）")
    te_line(ax, of["te_wood10"], f"OF te={of['te_wood10']:.0f}s", "C0")
    te_line(ax, lbm["te_wood10"], f"LBM te={fmt(lbm['te_wood10'], '{:.0f}')}",
            "C3")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.suptitle(f"ax macro-TGA 688K vs OF/Park（{tag}）", fontsize=11)
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "fig_mass_loss.png", dpi=150)
    plt.close(fig)


def fig_char(lbm, of, out_dir, tag, of_label="OF full3D"):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(of["t"], of["char"], "-C0", lw=1.8, label=of_label)
    ax.plot(lbm["t"], lbm["char"], "-C3", lw=1.8, label="LBM ax (本文)")
    ax.axhline(PARK_CHAR_FINAL, color="k", ls="--", lw=1.0)
    ax.annotate(f"Park 实验终态 ≈{PARK_CHAR_FINAL}", (of["t"][-1] * 0.55, PARK_CHAR_FINAL),
                fontsize=8, va="bottom")
    ax.annotate(f"OF 终态 {of['char'][-1]:.3f}", (of["t"][-1], of["char"][-1]),
                fontsize=8, color="C0", ha="right", va="bottom")
    ax.annotate(f"LBM 终态 {lbm['char'][-1]:.3f}", (lbm["t"][-1], lbm["char"][-1]),
                fontsize=8, color="C3", ha="right", va="top")
    ax.set_xlabel("t (s)"); ax.set_ylabel("m_char/m0")
    ax.set_title(f"char 产率（{tag}）")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "fig_char_yield.png", dpi=150)
    plt.close(fig)


def fig_temp(lbm, of, park, of_probe, out_dir, tag, of_label="OF full3D"):
    panels = [
        ("TS 中心", of_probe["tsc"], park["T_center"],
         lbm["ts_c"], "Ts_solid_center", park["t_T"], park["T_center"]),
        ("TS 表面", of_probe["tss"], park["T_surface"],
         lbm["ts_s"], "Ts_solid_surface", park["t_T"], park["T_surface"]),
        ("孔隙气 TF 中心", of_probe["tgc"], None,
         lbm["tf_c"], "T_gas_center", None, None),
        ("孔隙气 TF 表面", of_probe["tgs"], None,
         lbm["tf_s"], "T_gas_surface", None, None),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4))
    for ax, (title, of_y, pk_y, lbm_y, of_key, pk_t, pk_v) in zip(axes.flat, panels):
        ax.plot(of_probe["t"], of_y, "-C0", lw=1.4, label=f"OF {of_key}")
        ax.plot(lbm["t"], lbm_y, "-C3", lw=1.4, label="LBM ax (本文)")
        if pk_y is not None:
            ax.plot(pk_t, pk_v, "ko", ms=3.5, mfc="none", label="Park 实验")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("t (s)"); ax.set_ylabel("T (K)")
        ax.grid(alpha=0.3); ax.legend(fontsize=7)
    fig.suptitle(f"温度探针对比（{tag}）", fontsize=11)
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "fig_temperature.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 流场/温度场

def read_vts_frame(path):
    import pyvista as pv

    g = pv.read(path)
    pts = g.points
    # STRUCTURED 网格点序：i fastest。直接用 dimensions 重建规则网格坐标。
    nr, nz = g.dimensions[0], g.dimensions[1]
    r = np.unique(np.round(pts[:, 0], 12))
    z = np.unique(np.round(pts[:, 1], 12))
    d = g.point_data
    vel = d["velocity"][:, :2] if d["velocity"].ndim == 2 else d["velocity"]

    def arr(name):
        a = d[name]
        return a.reshape(nz, nr) if a.ndim == 1 else a.reshape(nz, nr, -1)

    return dict(r=r, z=z, nr=nr, nz=nz,
                solid=arr("solid"),
                Ts=arr("Ts"),
                Tf=arr("Tf"),
                vel=vel.reshape(nz, nr, 2),
                rho=arr("rho"),
                species={k: arr(k) for k in
                         ("wood(S)", "intermediate(S)", "char(S)",
                          "tar", "syngas")})


def fig_multiphysics(vtk_dir, times, out_dir, tag, particle_r=0.0127,
                     particle_z=0.017, dt=1e-3, u_scale=0.5):
    """全物理态面板：TS / TF / wood / char / tar / 速度场 × 若干时刻。

    物种单位：固相 (S) = 表观浓度 kg/m^3；气相 tar/syngas 是 S 场（质量分数
    量纲），作相对结构读数。
    """
    frames = find_frames(vtk_dir, times, dt=dt)
    if not frames:
        print(f"[fig_multiphysics] {vtk_dir} 无 .vts 帧，跳过")
        return
    n = len(frames)
    rows = [("TS 固相 (K)", lambda f: f["Ts"], "inferno"),
            ("TF 孔隙气 (K)", lambda f: f["Tf"], "coolwarm"),
            ("wood (kg/m^3)", lambda f: f["species"]["wood(S)"], "viridis"),
            ("char (kg/m^3)", lambda f: f["species"]["char(S)"], "cividis"),
            ("tar 相对量", lambda f: f["species"]["tar"], "magma"),
            ("|u| (mm/s)", None, "viridis")]
    fig, axes = plt.subplots(len(rows), n, figsize=(3.3 * n, 2.7 * len(rows)),
                             squeeze=False)
    quiv = 3
    for c, (t_s, p) in enumerate(frames):
        f = read_vts_frame(p)
        r, z = f["r"], f["z"]
        Z, R = np.meshgrid(z, r, indexing="ij")
        ur, uz = f["vel"][..., 0], f["vel"][..., 1]
        for ri, (title, getter, cmap) in enumerate(rows):
            ax = axes[ri][c]
            if getter is None:
                field = np.hypot(ur, uz) * u_scale * 1e3  # LU×dx/dt → mm/s
            else:
                field = getter(f)
            pc = ax.pcolormesh(R * 1e3, Z * 1e3, field, cmap=cmap,
                               shading="nearest")
            ax.contour(R * 1e3, Z * 1e3, f["solid"], levels=[0.5],
                       colors="w", linewidths=0.7)
            if ri == len(rows) - 1:
                ax.quiver(R[::quiv, ::quiv] * 1e3, Z[::quiv, ::quiv] * 1e3,
                          ur[::quiv, ::quiv], uz[::quiv, ::quiv],
                          color="w", scale=22, width=0.005)
            fig.colorbar(pc, ax=ax, pad=0.02)
            if c == 0:
                ax.set_ylabel(title, fontsize=9)
            if ri == 0:
                ax.set_title(f"t = {t_s:.0f} s", fontsize=10)
            ax.add_patch(plt.Circle((0.0, particle_z * 1e3), particle_r * 1e3,
                                    fill=False, color="cyan", lw=0.6, ls="--"))
            ax.tick_params(labelsize=7)
            ax.set_aspect("equal")
    for ax in axes[-1]:
        ax.set_xlabel("r (mm)", fontsize=7)
    fig.suptitle(f"ax 热解多物理场（{tag}）：固相/孔隙气温度、木→炭转化、焦油、渗流",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "fig_field_multiphysics.png", dpi=150)
    plt.close(fig)
    print(f"[fig_multiphysics] 写出 {n} 时刻 × {len(rows)} 物理场面板")


def find_frames(vtk_dir, times, dt=1e-3):
    """为每个目标时刻挑最近的帧；返回 [(t_frame, path)]。"""
    import re

    frames = []
    for f in sorted(os.listdir(vtk_dir)):
        m = re.search(r"_(\d+)\.vts$", f)
        if m:
            frames.append((int(m.group(1)), Path(vtk_dir) / f))
    if not frames:
        return []
    out = []
    for want in times:
        # 帧名是步号：t = step*DT（归档 viz 腿 DT=1e-3；ofgeom 家族 5e-3）。
        best = min(frames, key=lambda fs: abs(fs[0] * dt - want))
        out.append((best[0] * dt, best[1]))
    return out


def fig_fields(vtk_dir, times, out_dir, tag, particle_r=0.0127,
               particle_z=0.017, dt=1e-3, u_scale=0.5):
    frames = find_frames(vtk_dir, times, dt=dt)
    if not frames:
        print(f"[fig_fields] {vtk_dir} 无 .vts 帧，跳过")
        return
    n = len(frames)
    fig, axes = plt.subplots(3, n, figsize=(3.4 * n, 9.6), squeeze=False)
    for c, (t_s, p) in enumerate(frames):
        f = read_vts_frame(p)
        r, z = f["r"], f["z"]
        Z, R = np.meshgrid(z, r, indexing="ij")
        ur, uz = f["vel"][..., 0], f["vel"][..., 1]
        speed = np.hypot(ur, uz)
        # 速度 LU → 物理 m/s（ax: u_phys = u_lu·dx/dt；viz 归档腿 ×0.5，ofgeom 腿 ×0.2）
        uphys = speed * u_scale
        quiv = 2 if max(f["nr"], f["nz"]) // 16 > 2 else 1

        ax = axes[0][c]
        pc = ax.pcolormesh(R * 1e3, Z * 1e3, f["Ts"], cmap="inferno", shading="nearest")
        ax.contour(R * 1e3, Z * 1e3, f["solid"], levels=[0.5], colors="w", linewidths=0.8)
        fig.colorbar(pc, ax=ax, pad=0.02)
        ax.set_title(f"TS (K)  t={t_s:.0f}s", fontsize=9)

        ax = axes[1][c]
        pc = ax.pcolormesh(R * 1e3, Z * 1e3, f["Tf"], cmap="coolwarm", shading="nearest")
        ax.contour(R * 1e3, Z * 1e3, f["solid"], levels=[0.5], colors="k", linewidths=0.8)
        fig.colorbar(pc, ax=ax, pad=0.02)
        ax.set_title("TF 孔隙气 (K)", fontsize=9)

        ax = axes[2][c]
        pc = ax.pcolormesh(R * 1e3, Z * 1e3, uphys * 1e3, cmap="viridis",
                           shading="nearest")
        ax.quiver(R[::quiv, ::quiv] * 1e3, Z[::quiv, ::quiv] * 1e3,
                  ur[::quiv, ::quiv], uz[::quiv, ::quiv],
                  color="k", scale=14, width=0.006)
        fig.colorbar(pc, ax=ax, pad=0.02)
        ax.set_title(f"|u| (mm/s, LU×{u_scale:g})", fontsize=9)

        for ax in (axes[0][c], axes[1][c], axes[2][c]):
            # vts 网格 x = 径向 r（半平面，颗粒贴 r=0），y = 轴向 z
            ax.add_patch(plt.Circle((0.0, particle_z * 1e3), particle_r * 1e3,
                                    fill=False, color="cyan", lw=0.7, ls="--"))
            ax.set_xlabel("r (mm)"); ax.set_ylabel("z (mm)")
            ax.set_aspect("equal")
    fig.suptitle(f"ax 全场演化（{tag}）：固相温度 / 孔隙气温度 / 速度场", fontsize=11)
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "fig_field_thermal.png", dpi=150)
    plt.close(fig)

    # 单独流场图（更大视图，含流线）
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.8), squeeze=False)
    for c, (t_s, p) in enumerate(frames):
        f = read_vts_frame(p)
        r, z = f["r"], f["z"]
        Z, R = np.meshgrid(z, r, indexing="ij")
        ur, uz = f["vel"][..., 0], f["vel"][..., 1]
        ax = axes[0][c]
        ax.contourf(R * 1e3, Z * 1e3, f["solid"], levels=[0.5, 1.5],
                    colors=["0.85"], alpha=0.9)
        ax.streamplot(R * 1e3, Z * 1e3, ur, uz, color="C0", density=1.4,
                      linewidth=0.7, arrowsize=0.8)
        ax.add_patch(plt.Circle((0.0, particle_z * 1e3), particle_r * 1e3,
                                fill=False, color="crimson", lw=1.0))
        ax.set_title(f"流线（r-z 半平面，t={t_s:.0f}s）", fontsize=10)
        ax.set_xlabel("r (mm)"); ax.set_ylabel("z (mm)")
        ax.set_aspect("equal")
    fig.suptitle(f"孔隙气流场（{tag}；灰域 = 颗粒）", fontsize=11)
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "fig_field_flow.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sampling", default="sampling_ax688_viz")
    ap.add_argument("--vtk", default="vtk_ax688_viz")
    ap.add_argument("--out", default="output_ax688_of_compare")
    ap.add_argument("--times", type=float, nargs="*", default=[100, 300, 600])
    ap.add_argument("--tag", default="fresh run")
    ap.add_argument("--particle-z", type=float, default=0.017,
                    help="球心 z（m）——面板参考圆位置（units 无关，米）")
    ap.add_argument("--dt", type=float, default=1e-3,
                    help="vts 帧名步号→物理秒的换算（=配置 DT；viz 归档腿 1e-3，ofgeom 家族 5e-3）")
    ap.add_argument("--dx", type=float, default=5e-4,
                    help="速度 LU→物理换算用 dx（u_phys = u_lu·dx/dt；viz 归档腿 5e-4，ofgeom 家族 1e-3）")
    ap.add_argument("--of", default="of3d", dest="of_dir",
                    help="OF 参考数据子目录（data/reference/park_macro_tga/688K/ 下：of3d=full3D，ofax=轴对称楔形）")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    of_label = "OF " + a.of_dir
    lbm = load_lbm(a.sampling)
    of, of_probe = load_of(a.of_dir)
    park = load_park()

    fig_mass(lbm, of, park, a.out, a.tag, of_label=of_label)
    fig_char(lbm, of, a.out, a.tag, of_label=of_label)
    fig_temp(lbm, of, park, of_probe, a.out, a.tag, of_label=of_label)
    if Path(a.vtk).is_dir():
        fig_fields(a.vtk, a.times, a.out, a.tag, particle_z=a.particle_z,
                   dt=a.dt, u_scale=a.dx / a.dt)
        fig_multiphysics(a.vtk, a.times, a.out, a.tag, particle_z=a.particle_z,
                         dt=a.dt, u_scale=a.dx / a.dt)

    lines = [
        "ax 688K macro-TGA 锚点对照（判据同源 of_macro_tga_anchors.py）",
        f"m0: LBM={lbm['m0']:.4e} kg, OF=5.4261e-03 kg（各自归一化比较）",
        "",
        f"{'锚点':<28}{'LBM ax':>10}{of_label:>11}",
        f"{'te (wood<=0.10*m0) [s]':<28}{fmt(lbm['te_wood10']):>10}{fmt(of['te_wood10']):>11}",
        f"{'te (wood<=0.50*m0) [s]':<28}{fmt(lbm['te_wood50']):>10}{fmt(of['te_wood50']):>11}",
        f"{'te (Y_solid<=0.90) [s]':<28}{fmt(lbm['te_Ys90']):>10}{fmt(of['te_Ys90']):>11}",
        f"{'char_final (末时刻) [-]':<28}{lbm['char'][-1]:>10.4f}{of['char'][-1]:>11.4f}",
        f"{'TS_center 峰值 [K]':<28}{lbm['ts_c'].max():>10.1f}{of_probe['tsc'].max():>11.1f}",
        f"{'TS_surface 峰值 [K]':<28}{lbm['ts_s'].max():>10.1f}{of_probe['tss'].max():>11.1f}",
        f"{'Park char_final ≈ 0.27（实验）；仿真窗口 LBM {:+.0f}s / OF {:+.0f}s'.format(lbm['t'][-1], of['t'][-1])}",
    ]
    text = "\n".join(lines)
    print(text)
    with open(Path(a.out) / "readouts.txt", "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    main()
