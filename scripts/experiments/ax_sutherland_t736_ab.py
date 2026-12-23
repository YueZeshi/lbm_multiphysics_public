"""A/B：同一条 ax 热解腿，**黏度模型**换掉（constant -> Sutherland）前后的同判据对标。

为什么要有这个脚本
------------------
`bench_lbm_vs_of_macro_tga.py` 一次只印一条腿的表；「换黏度模型改变了什么」需要
**同一张表里并排两列 + 差值 + 相对 OF/exp 的比值**。本脚本复用 bench 的判据函数
（`load_lbm` / `lbm_anchors` / `crossing`，与 `scripts/cases/of_macro_tga_anchors.py`
同源），所以两腿的读数与 bench 的表**逐字一致**，不会各说各话。

判据口径（与 bench / OF 锚点同源）
  - te_* = 线性插值首穿越；Y_solid = (wood+intermediate+char)/m0（intermediate 必须计入）
  - te_char_090 = 穿越 0.90×该腿自身 char 末值（自参照判据，只看 char 曲线形状）
  - 峰值 = 探针列的最大值（不是末值）；OF 峰值取同一 1 s 探针文件
  - 出口气体账 = outlet_flux CSV 的 cumulative 列末值

发散判据（不是「跑完了就算」）
  1. 全部 sampling CSV 里的非有限值计数（NaN/Inf）
  2. prod log 里 `__LBM_PROGRESS__` 的 vmax / tmax 序列：末值、峰值、是否单调爆走
  3. t_end 是否真的走到 endTime（步数 = endTime/dt）

用法
----
    .venv/Scripts/python.exe scripts/experiments/ax_sutherland_t736_ab.py \
        --base runs/sampling_axT736_ngs_dh_nb \
        --new  runs/sampling_axT736_ngs_dh_nb_suth \
        --level 736 \
        --base-log runs/ngs_dh_nb_prod.log \
        --new-log  runs/axT736_ngs_dh_nb_suth_prod.log
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data"))

_spec = importlib.util.spec_from_file_location(
    "bench_lbm_vs_of_macro_tga", Path(__file__).with_name("bench_lbm_vs_of_macro_tga.py"))
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)

if hasattr(sys.stdout, "reconfigure"):  # Windows cp936 控制台下中文表格
    sys.stdout.reconfigure(encoding="utf-8")

PROG_RE = re.compile(r"__LBM_PROGRESS__\s+(\{.*\})")


# ---------------------------------------------------------------- 读表
def read_table(path: Path):
    """→ (meta 注释行, 表头 list|None, 数值数组)。

    bench 的 `read_csv` 对**多列** CSV（outlet_flux 有 3 列）会把第一行**数据**
    当表头并吃掉它 —— 本脚本自己读，规则是：首行字段全能转 float 就是数据，
    否则当表头。meta 行（`#,...`）单独取出做 provenance。
    """
    lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    meta = [l for l in lines if l.startswith("#")]
    body = [l for l in lines if not l.startswith("#")]
    if not body:
        return meta, None, np.zeros((0, 0))
    first = body[0].split(",")
    try:
        [float(v) for v in first]
        header, rows = None, body
    except ValueError:
        header = [v.strip().strip('"') for v in first]
        rows = body[1:]
    data = np.array([[float(v) for v in r.split(",")] for r in rows], dtype=float)
    return meta, header, data


def leg_meta(sampling_dir: Path) -> dict:
    """从 sampling CSV 的 meta 注释行取 provenance（腿名 + 网格 + dt/dx）。"""
    p = sampling_dir / "wood_S_global_integral.csv"
    if not p.exists():
        return {}
    meta = read_table(p)[0]
    if not meta:
        return {}
    text = meta[0].lstrip("#").strip().strip('"')
    out = {"meta_raw": meta[0]}
    m = re.search(r"LBM simulation:\s*([^,]+)", text)
    if m:
        out["sim_name"] = m.group(1).strip()
    for key in ("dx", "dt", "nx", "ny", "nz"):
        m = re.search(rf"{key}=([0-9.eE+-]+)", text)
        if m:
            out[key] = float(m.group(1))
    return out


def flux_table(sampling_dir: Path, name: str):
    """outlet_flux CSV → (t, rate kg/s, cumulative kg)。"""
    p = sampling_dir / f"{name}_outlet_outlet_flux.csv"
    if not p.exists():
        return None
    _, header, data = read_table(p)
    if data.size == 0:
        return None
    t = data[:, 0]
    rate = data[:, 1] if data.shape[1] > 1 else np.zeros_like(t)
    cum = data[:, 2] if data.shape[1] > 2 else np.zeros_like(t)
    return t, rate, cum


def species_final(sampling_dir: Path, name: str):
    """global_integral 物种 CSV 的末值（域内质量 kg）；文件不在则 None。"""
    p = sampling_dir / f"{name}_S_global_integral.csv"
    if not p.exists():
        return None
    _, _, data = read_table(p)
    if data.size == 0:
        return None
    return float(data[-1, -1])


def peak(t: np.ndarray, y: np.ndarray):
    """(峰值, 峰值时刻)。空序列返回 (None, None)。"""
    if len(y) == 0:
        return None, None
    i = int(np.argmax(y))
    return float(y[i]), float(t[i])


def nonfinite_count(sampling_dir: Path) -> tuple[int, int, float, float]:
    """(非有限值个数, 采样值总数, 最大值, 最小值) —— 跨该腿的全部 CSV。"""
    bad = total = 0
    hi, lo = -np.inf, np.inf
    for p in sorted(sampling_dir.glob("*.csv")):
        _, _, data = read_table(p)
        if data.size == 0:
            continue
        total += data.size
        finite = np.isfinite(data)
        bad += int((~finite).sum())
        if finite.any():
            hi = max(hi, float(data[finite].max()))
            lo = min(lo, float(data[finite].min()))
    return bad, total, hi, lo


def progress_series(log_path: Path | None):
    """prod log 里的 `__LBM_PROGRESS__` → (step, t, vmax, tmax) 数组。"""
    if log_path is None or not log_path.exists():
        return None
    rows = []
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = PROG_RE.search(line)
        if not m:
            continue
        try:
            d = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        rows.append((d.get("step"), d.get("t"), d.get("vmax"), d.get("tmax")))
    return rows


# ---------------------------------------------------------------- 表
def fmt(v, width=9, digits=1):
    return bench.fmt(v, width, digits)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", required=True, type=Path, help="基线腿 sampling 目录")
    ap.add_argument("--new", required=True, type=Path, help="新腿 sampling 目录")
    ap.add_argument("--level", type=int, default=736)
    ap.add_argument("--base-log", type=Path, default=None)
    ap.add_argument("--new-log", type=Path, default=None)
    args = ap.parse_args(argv)

    anchors = bench.load_park_macro_tga_anchors(level_k=args.level)
    if not anchors:
        raise SystemExit(f"锚点表里没有 {args.level} K")

    runs = {}
    for tag, d in (("base", args.base), ("new", args.new)):
        if not d.is_dir():
            raise SystemExit(f"{d} 不存在")
        run = bench.load_lbm(d)
        run["anchors"] = bench.lbm_anchors(run)
        run["meta"] = leg_meta(d)
        run["health"] = nonfinite_count(d)
        runs[tag] = run

    of = {s: bench.load_of(args.level, s) for s in ("of3d", "ofax")
          if (ROOT / "data" / "reference" / "park_macro_tga" / f"{args.level}K" / s).is_dir()}

    print("=" * 100)
    print(f"A/B 黏度模型：constant -> Sutherland   炉温 {args.level} K")
    print("目标 = Park 实验；OpenFOAM 只是参考（不是验收标准）")
    print("OF 参考数据口径（2026-10-22 更新）：")
    print("  ofax  = 上游 pjzuk/porousGasificationFoam @ a9da3e5 / OpenFOAM-v2606 六温度重跑"
          "（0→800 s 统一，替代 2026-09 构建的两个回归）")
    print("  of3d  = 仍是 2026-09 旧构建 ⇒ 陈旧；数据集 README 明令 of3d 不得与 ofax 同表比较")
    print("  ofax m0 = 4.451175e-05 kg（几何初始固相质量）⇒ 只有归一量 m/m0 可比，绝对 kg 不可比")
    for tag, d in (("base", args.base), ("new", args.new)):
        m = runs[tag]["meta"]
        h = runs[tag]["health"]
        a = runs[tag]["anchors"]
        print(f"  [{tag}] {d}")
        print(f"        腿名(meta) = {m.get('sim_name', '?')}")
        print(f"        dx={m.get('dx')} m  dt={m.get('dt')} s  网格 {m.get('nx')}x{m.get('ny')}x{m.get('nz')}"
              f"   t_end={a['t_end_s']:.1f} s   m0_solid={runs[tag]['m0_solid']:.6e} kg")
        print(f"        非有限采样值 = {h[0]} / {h[1]}   值域 [{h[3]:.6e}, {h[2]:.6e}]")

    # ---- 判据表：两腿 + OF + exp
    print("-" * 100)
    hdr = (f"{'判据':<22}{'base(常黏度)':>14}{'new(Sutherland)':>16}{'Δ':>10}"
           f"{'new/base':>10}{'of3d(旧)':>10}{'ofax(v26)':>10}{'exp':>10}")
    print(hdr)
    rows = [
        ("te_Ys_090", "Y_solid<=0.90 [s]", 1),
        ("te_Ys_075", "Y_solid<=0.75 [s]", 1),
        ("te_Ys_050", "Y_solid<=0.50 [s]", 1),
        ("te_Ys_025", "Y_solid<=0.25 [s]", 1),
        ("te_wood_050", "wood<=50%   [s]", 1),
        ("te_wood_010", "wood<=10%   [s]", 1),
        ("te_wood_001", "wood<=1%    [s]", 1),
        ("te_char_090", "char<=90%终值 [s]", 1),
        ("char_m0_end", "char/m0 终值", 4),
        ("y_solid_end", "Y_solid 终值", 4),
    ]
    for key, text, dg in rows:
        b = runs["base"]["anchors"].get(key)
        n = runs["new"]["anchors"].get(key)
        ofv = [anchors.get((args.level, s), {}).get(key) for s in ("of3d", "ofax", "experiment")]
        d = None if (b is None or n is None) else n - b
        ratio = None if (not b or n is None) else n / b
        print(f"{text:<22}{fmt(b, 14, dg)}{fmt(n, 16, dg)}{fmt(d, 10, dg)}"
              f"{fmt(ratio, 10, 3)}{fmt(ofv[0], 10, dg)}{fmt(ofv[1], 10, dg)}{fmt(ofv[2], 10, dg)}")
    # 转化率（OF/exp 侧由 anchors 的 Y_solid 终值反算，不写死常数）
    for tag in ("base", "new"):
        ys = runs[tag]["anchors"]["y_solid_end"]
        runs[tag]["X_end"] = 100.0 * (1.0 - ys) if ys is not None else None
    x_of = []
    for s in ("of3d", "ofax", "experiment"):
        ys = anchors.get((args.level, s), {}).get("y_solid_end")
        x_of.append(None if ys is None else 100.0 * (1.0 - ys))
    print(f"{'X_end 转化率 [%]':<22}{fmt(runs['base']['X_end'], 14, 3)}"
          f"{fmt(runs['new']['X_end'], 16, 3)}"
          f"{fmt(None if runs['base']['X_end'] is None else runs['new']['X_end'] - runs['base']['X_end'], 10, 3)}"
          f"{'':>10}{fmt(x_of[0], 10, 3)}{fmt(x_of[1], 10, 3)}{fmt(x_of[2], 10, 3)}"
          f"   ← of3d(旧)/ofax(v2606)/exp")

    # ---- 同刻轨迹对比
    print("-" * 100)
    print("同刻轨迹（两腿同一时刻；— = 该腿记录窗口外）")
    print(f"{'t[s]':>6}{'Ys_base':>10}{'Ys_new':>10}{'wood_b':>10}{'wood_n':>10}"
          f"{'Tsc_b':>10}{'Tsc_n':>10}{'Tss_b':>10}{'Tss_n':>10}{'dT_b':>9}{'dT_n':>9}")
    for tq in bench.TRAJ_TIMES:
        cells = []
        for tag in ("base", "new"):
            r = runs[tag]
            ys = r["solid"] / r["m0_solid"]
            wf = r["wood"] / r["m0_wood"]
            tc = r["probes"].get("TS_center")
            ts = r["probes"].get("TS_surface")
            tsc = bench.interp(*tc, tq) if tc else None
            tss = bench.interp(*ts, tq) if ts else None
            cells.append((bench.interp(r["t"], ys, tq), bench.interp(r["t"], wf, tq), tsc, tss))
        b, n = cells
        dTb = None if (b[3] is None or b[2] is None) else b[3] - b[2]
        dTn = None if (n[3] is None or n[2] is None) else n[3] - n[2]
        print(f"{tq:>6}{fmt(b[0], 10, 4)}{fmt(n[0], 10, 4)}{fmt(b[1], 10, 4)}{fmt(n[1], 10, 4)}"
              f"{fmt(b[2], 10, 2)}{fmt(n[2], 10, 2)}{fmt(b[3], 10, 2)}{fmt(n[3], 10, 2)}"
              f"{fmt(dTb, 9, 2)}{fmt(dTn, 9, 2)}")

    # ---- 峰值
    print("-" * 100)
    print(f"{'峰值':<22}{'base K @ s':>20}{'new K @ s':>20}{'ΔK':>10}   OF 峰值 (of3d 旧 / ofax v2606)")
    for label, key in (("TS_center", "TS_center"), ("TS_surface", "TS_surface"),
                       ("TF_center", "TF_center"), ("TF_surface", "TF_surface")):
        cells = []
        vals = []
        for tag in ("base", "new"):
            pr = runs[tag]["probes"].get(key)
            if pr is None:
                cells.append(None)
                vals.append(None)
            else:
                v, t = peak(pr[0], pr[1])
                cells.append((v, t))
                vals.append(v)
        ofpk = []
        # OF 1 s 探针有 6 列：T_gas_{center,mid,surface} / Ts_solid_{center,mid,surface}。
        # LBM 的 TS_* = 固体温度、TF_* = 气体温度 ⇒ 一一对应，不许拿 solid_surface 充数。
        of_col = {"TS_center": "Ts_solid_center_K", "TS_surface": "Ts_solid_surface_K",
                  "TF_center": "T_gas_center_K", "TF_surface": "T_gas_surface_K"}
        for s in ("of3d", "ofax"):
            seq = of.get(s, {}).get(of_col[label])
            ofpk.append(peak(*seq) if seq else (None, None))
        txt_b = "—" if cells[0] is None else f"{cells[0][0]:.2f} @ {cells[0][1]:.0f}"
        txt_n = "—" if cells[1] is None else f"{cells[1][0]:.2f} @ {cells[1][1]:.0f}"
        dv = None if (vals[0] is None or vals[1] is None) else vals[1] - vals[0]
        print(f"{label:<22}{txt_b:>20}{txt_n:>20}{fmt(dv, 10, 2)}   "
              f"{ofpk[0][0] if ofpk[0][0] is not None else '—'} @ {ofpk[0][1] if ofpk[0][1] else '—'} / "
              f"{ofpk[1][0] if ofpk[1][0] is not None else '—'} @ {ofpk[1][1] if ofpk[1][1] else '—'}")

    # ---- 出口气体账
    print("-" * 100)
    print(f"{'出口气体账':<22}{'base':>20}{'new':>20}{'Δ':>14}")
    for name in ("tar", "syngas"):
        cells = []
        for tag in ("base", "new"):
            f = flux_table(args.base if tag == "base" else args.new, name)
            cells.append(f)
        if cells[0] is None and cells[1] is None:
            continue
        cumb = None if cells[0] is None else float(cells[0][2][-1])
        cumn = None if cells[1] is None else float(cells[1][2][-1])
        rateb = None if cells[0] is None else float(cells[0][1].max())
        raten = None if cells[1] is None else float(cells[1][1].max())
        print(f"{name + ' 累计 (kg)':<22}{fmt(cumb, 20, 6)}{fmt(cumn, 20, 6)}"
              f"{fmt(None if (cumb is None or cumn is None) else cumn - cumb, 14, 6)}")
        print(f"{name + ' 最大速率 (kg/s)':<22}{fmt(rateb, 20, 6)}{fmt(raten, 20, 6)}"
              f"{fmt(None if (rateb is None or raten is None) else raten - rateb, 14, 6)}")
    for tag in ("base", "new"):
        r = runs[tag]
        loss = r["m0_solid"] - float(r["solid"][-1])
        tot = 0.0
        for name in ("tar", "syngas"):
            f = flux_table(args.base if tag == "base" else args.new, name)
            if f is not None:
                tot += float(f[2][-1])
        r["ledger_pct"] = 100.0 * tot / loss if loss > 0 else None
    print(f"{'固相失重 (kg)':<22}{fmt(runs['base']['m0_solid'] - float(runs['base']['solid'][-1]), 20, 6)}"
          f"{fmt(runs['new']['m0_solid'] - float(runs['new']['solid'][-1]), 20, 6)}")
    print(f"{'气账闭合率 [%]':<22}{fmt(runs['base']['ledger_pct'], 20, 1)}"
          f"{fmt(runs['new']['ledger_pct'], 20, 1)}   （出口 tar+syngas / 固相失重）")

    # ---- 域内物种质量 vs 出口累计（出口列可信性自证）
    print("-" * 100)
    print("域内物种质量（global_integral 末值, kg） —— 用来判「出口累计列」是不是真的质量账")
    print(f"{'物种':<22}{'base 域内':>20}{'new 域内':>20}{'base 出口累计':>20}{'new 出口累计':>20}")
    for name in ("wood", "intermediate", "char", "tar", "syngas"):
        row = []
        for tag in ("base", "new"):
            d = args.base if tag == "base" else args.new
            row.append(species_final(d, name))
        for tag in ("base", "new"):
            d = args.base if tag == "base" else args.new
            f = flux_table(d, name)
            row.append(None if f is None else float(f[2][-1]))
        print(f"{name:<22}{fmt(row[0], 20, 6)}{fmt(row[1], 20, 6)}"
              f"{fmt(row[2], 20, 6)}{fmt(row[3], 20, 6)}")
    for tag in ("base", "new"):
        d = args.base if tag == "base" else args.new
        for name in ("tar", "syngas"):
            inside = species_final(d, name)
            f = flux_table(d, name)
            if inside is None or f is None:
                continue
            out = float(f[2][-1])
            ratio = out / inside if inside > 0 else float("inf")
            verdict = "OK" if (inside <= 0 or ratio < 10.0) else "!! 出口累计 ≫ 域内存量 ⇒ 该列不是质量账"
            print(f"  [{tag}] {name}: 出口累计/域内存量 = {ratio:.3e}   {verdict}")

    # ---- 发散判据
    print("-" * 100)
    for tag, logp in (("base", args.base_log), ("new", args.new_log)):
        rows_ = progress_series(logp)
        if not rows_:
            print(f"  [{tag}] 无 `__LBM_PROGRESS__` 记录（log={logp}）—— 无法用 log 判发散")
            continue
        vm = np.array([r[2] for r in rows_ if r[2] is not None], dtype=float)
        tm = np.array([r[3] for r in rows_ if r[3] is not None], dtype=float)
        st = np.array([r[0] for r in rows_ if r[0] is not None], dtype=float)
        tt = np.array([r[1] for r in rows_ if r[1] is not None], dtype=float)
        nbad = int((~np.isfinite(vm)).sum() + (~np.isfinite(tm)).sum())
        print(f"  [{tag}] {logp}")
        print(f"        progress 记录 {len(rows_)} 条   step {st.min():.0f}..{st.max():.0f}"
              f"   t {tt.min():.1f}..{tt.max():.1f} s")
        print(f"        vmax: 末值 {vm[-1]:.6g}  峰值 {vm.max():.6g}  非有限 {nbad}"
              f"   （相对末值的最大回退 {100.0 * (vm.max() - vm[-1]) / max(vm.max(), 1e-30):.2f} %）")
        print(f"        tmax: 末值 {tm[-1]:.6g} K  峰值 {tm.max():.6g} K")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
