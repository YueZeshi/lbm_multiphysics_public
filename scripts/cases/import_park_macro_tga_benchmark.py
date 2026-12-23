"""Park macro-TGA 对标数据集提炼入库（纯后处理，无 JIT）。

用法:
    python scripts/cases/import_park_macro_tga_benchmark.py            # 生成
    python scripts/cases/import_park_macro_tga_benchmark.py --check    # 校验已入库文件可复现

源数据（未入库，63 MB；探针序列是自适应细时间步、每档 3-9 MB）:
    park_macroTGA_benchmark/          porousGasificationFoam @ OF8 的 of3d/ofax + Park 实验
产物（入库，约 0.3 MB）:
    data/reference/park_macro_tga/    失重/产率序列原样 + 探针重采样到均匀 1 s + 同判据锚点表 + 清单

锚点判据与 scripts/cases/of_macro_tga_anchors.py 逐字一致（crossing = 线性插值首穿越），
这样 LBM 侧各分析脚本的 te 口径（wood<=10 % / Y_solid 各档 / char 达终值 90 % /
OF 原生 wood<=0.1 %）能直接对表，不必再去碰 WSL 里的原始算例目录。
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):  # Windows cp936 控制台下中文输出
    sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parents[2]
SRC_DEFAULT = REPO / "park_macroTGA_benchmark"
OUT_DEFAULT = REPO / "data" / "reference" / "park_macro_tga"
PROBE_STRIDE_DEFAULT = 1.0  # s —— 比 mass_yields 原生 5 s 更细：温度瞬态
# （688K 中心过冲从升温到回落只 ~15 s 宽）在 5 s 网格上会丢掉峰形


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_csv(path: Path) -> dict[str, np.ndarray]:
    """读「列名写在 '#' 注释行里」的 CSV（本数据集全部如此）。

    注释行可能不止一行、且带逗号（如 m0 说明、探针位置），所以按开头 '#' 整行跳过，
    列名取第一行注释按逗号切分的前 ncols 个字段。
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    first = next(i for i, ln in enumerate(lines) if ln.strip() and not ln.startswith("#"))
    ncols = len(lines[first].split(","))
    header = next(ln for ln in lines[:first] if ln.startswith("#"))
    # 注释表头尾部常带括号说明（内含逗号），按逗号切后截到 '(' 前
    names = [c.split("(")[0].strip() for c in header.lstrip("#").split(",")][:ncols]
    # 显式按 UTF-8 解码喂给 loadtxt：Windows 下直接传路径会按 cp936 读、遇中文注释炸
    body = "\n".join(ln for ln in lines[first:] if ln.strip())
    data = np.loadtxt(io.StringIO(body), delimiter=",")
    return {n: np.asarray(data[:, k], dtype=float) for k, n in enumerate(names)}


def crossing(t: np.ndarray, y: np.ndarray, thr: float):
    """单调序列（升/降皆可）首次穿越 thr 的线性插值时刻；未穿越返回 None。

    与 scripts/cases/of_macro_tga_anchors.py::crossing 逐字相同——锚点判据必须同源。
    """
    for i in range(1, len(y)):
        a, b = y[i - 1], y[i]
        if (a >= thr > b) or (a < thr <= b):
            return float(t[i - 1] + (thr - a) / (b - a) * (t[i] - t[i - 1]))
    return None


def peak(t: np.ndarray, y: np.ndarray):
    """(极大值, 极大值时刻)；空序列给 (None, None)。"""
    if len(y) == 0:
        return None, None
    i = int(np.nanargmax(y))
    return float(y[i]), float(t[i])


# --------------------------------------------------------------------------
# 探针重采样
# --------------------------------------------------------------------------

def resample_probes(src: Path, stride: float) -> tuple[bytes, int, int]:
    """把自适应细时间步探针线性插值到均匀 stride 网格。

    返回 (内容, 源数据行数, 产物数据行数)。峰值/时刻类锚点仍从**全分辨率**源数据算
    （见 anchors_for_level），所以重采样只影响「任意时刻查表」的精度，
    不影响任何记进 anchors.csv 的数字。
    """
    lines = src.read_text(encoding="utf-8").splitlines()
    header = [ln for ln in lines if ln.startswith("#")]
    d = read_csv(src)
    t = d[next(iter(d))]
    cols = list(d.values())[1:]
    grid = np.arange(0.0, t[-1] + 0.5 * stride, stride)
    grid = grid[grid <= t[-1] + 1e-9]
    out = header + [
        f"# 重采样: 由源 {src.name}（自适应细时间步，{len(t)} 行）线性插值到均匀 "
        f"{stride:g} s 网格；峰值/时刻类锚点取自全分辨率源数据（见 anchors.csv）"
    ]
    for g in grid:
        out.append(f"{g:g}," + ",".join(f"{float(np.interp(g, t, c)):.4f}" for c in cols))
    return ("\n".join(out) + "\n").encode("utf-8"), len(t), len(grid)


# --------------------------------------------------------------------------
# 锚点
# --------------------------------------------------------------------------

ANCHOR_COLUMNS = [
    "level_K", "source", "m0_kg", "t_end_s", "y_solid_end", "char_m0_end",
    "te_Ys_090", "te_Ys_075", "te_Ys_050", "te_Ys_025",
    "te_wood_050", "te_wood_010", "te_wood_001", "te_wood_0001", "te_char_090",
    "Ts_avg_end_K", "Ts_center_peak_K", "Ts_center_peak_t_s",
    "Ts_surface_peak_K", "Tgas_center_peak_K",
]

ANCHOR_HEADER = [
    "# Park macro-TGA 同判据锚点表（porousGasificationFoam @ OF8 实跑 + Park 实验）",
    "# 判据同 scripts/cases/of_macro_tga_anchors.py（crossing = 线性插值首穿越）；"
    "空 = 该源没有这一列 / 记录窗口内未穿越",
    "# te_Ys_xxx  : Y_solid = m_total/m0 <= xxx（experiment 行只有这条，源 = massdrop m_over_m0）",
    "# te_wood_xxx: m_wood/m0 <= xxx；010 = LBM analyze_macro_sep 判据，0001 = OF 原生 te",
    "# te_char_090: m_char/m0 达终值 90 %（analyze_park_open te_90 口径）",
    "# *_peak_*   : 全分辨率温度探针（of3d/ofax）或 Park 温度曲线（experiment）的极大值与时刻",
    "# ofax 的广延量（kg）已乘 360/3 = 120 还原完整轴对称体；本表全是归一量与温度，与该缩放无关",
]

_SPECS = {"m0_kg": ".6e", "t_end_s": ".1f", "y_solid_end": ".6f", "char_m0_end": ".6f",
          "Ts_avg_end_K": ".1f", "Ts_center_peak_K": ".1f",
          "Ts_center_peak_t_s": ".1f", "Ts_surface_peak_K": ".1f",
          "Tgas_center_peak_K": ".1f"}


def render_anchors(rows: list[dict]) -> bytes:
    lines = ANCHOR_HEADER + [",".join(ANCHOR_COLUMNS)]
    for r in rows:
        cells = []
        for c in ANCHOR_COLUMNS:
            v = r.get(c)
            if c == "level_K":
                cells.append(f"{v:d}")
            elif c == "source":
                cells.append(v)
            elif c.startswith("te_"):
                cells.append("" if v is None else format(v, ".1f"))
            else:
                cells.append("" if v is None else format(v, _SPECS.get(c, ".6f")))
        lines.append(",".join(cells))
    return ("\n".join(lines) + "\n").encode("utf-8")


def anchors_for_level(level: int, src_dir: Path) -> list[dict]:
    """一个温度级别 × 三个数据源（experiment / of3d / ofax）的锚点行。"""
    rows: list[dict] = []

    exp = src_dir / "experiment" / f"massdrop_{level}K_column.csv"
    if exp.exists():
        d = read_csv(exp)
        t, y = d["time_s"], d["m_over_m0"]
        row = {"level_K": level, "source": "experiment", "m0_kg": None,
               "t_end_s": float(t[-1]), "y_solid_end": float(y[-1]),
               "te_Ys_090": crossing(t, y, 0.90), "te_Ys_075": crossing(t, y, 0.75),
               "te_Ys_050": crossing(t, y, 0.50), "te_Ys_025": crossing(t, y, 0.25)}
        tp = src_dir / "experiment" / "temperature_park.csv"
        if tp.exists():
            d2 = read_csv(tp)
            t2 = d2["time_s"]
            row["Ts_surface_peak_K"], _ = peak(t2, d2["T_surface_K"])
            row["Ts_center_peak_K"], row["Ts_center_peak_t_s"] = peak(t2, d2["T_center_K"])
        rows.append(row)

    for source in ("of3d", "ofax"):
        sdir = src_dir / source
        meta = json.loads((sdir / "meta.json").read_text(encoding="utf-8"))
        d = read_csv(sdir / "mass_yields.csv")
        t, y_solid = d["time_s"], d["m_total_m0"]
        wood, char = d["m_wood_m0"], d["m_char_m0"]
        row = {
            "level_K": level, "source": source, "m0_kg": meta["m0_kg"],
            "t_end_s": float(t[-1]), "y_solid_end": float(y_solid[-1]),
            "char_m0_end": float(char[-1]),
            "te_Ys_090": crossing(t, y_solid, 0.90),
            "te_Ys_075": crossing(t, y_solid, 0.75),
            "te_Ys_050": crossing(t, y_solid, 0.50),
            "te_Ys_025": crossing(t, y_solid, 0.25),
            "te_wood_050": crossing(t, wood, 0.50),
            "te_wood_010": crossing(t, wood, 0.10),
            "te_wood_001": crossing(t, wood, 0.01),
            "te_wood_0001": crossing(t, wood, 1e-3),
            "te_char_090": crossing(t, char, 0.90 * float(char[-1])),
            "Ts_avg_end_K": float(d["Ts_avg_K"][-1]),
        }
        probes = sdir / "temperature_probes.csv"
        if probes.exists():
            dp = read_csv(probes)
            tp = dp["time_s"]
            row["Tgas_center_peak_K"], _ = peak(tp, dp["T_gas_center_K"])
            row["Ts_center_peak_K"], row["Ts_center_peak_t_s"] = peak(tp, dp["Ts_solid_center_K"])
            row["Ts_surface_peak_K"], _ = peak(tp, dp["Ts_solid_surface_K"])
        rows.append(row)
    return rows


# --------------------------------------------------------------------------
# README / manifest
# --------------------------------------------------------------------------

DISTILL_NOTE = """\
<!--
本目录 = park_macroTGA_benchmark/（63 MB，未入库）的**提炼子集**，入库用于求解器对标：
  · experiment/ 与 mass_yields.csv / meta.json：逐字节原样拷贝
  · temperature_probes_1s.csv：由源的自适应细时间步（10 Hz 量级、每档 3-9 MB）线性
    插值到均匀 1 s 网格（1200 s 档 → 1201 行）；比产率序列的 5 s 原生间隔细，因为
    688K 中心温度过冲的整个升落只 ~15 s 宽，5 s 网格会丢峰形；
    峰值/时刻类锚点取自全分辨率源数据，故重采样不影响 anchors.csv 的任何数字
  · anchors.csv：按 scripts/cases/of_macro_tga_anchors.py 的判据（线性插值首穿越）
    从原样产率序列 + 全分辨率探针重算，LBM 侧分析脚本可直接对表
  · 三张 PNG 未入库（源目录仍在，REPORT.md §4 有内容索引）
重新生成 / 校验：python scripts/cases/import_park_macro_tga_benchmark.py [--check]

对源 README/REPORT 的一处勘误：其记载「633K 实验温度曲线仅末点一行」不成立，
源文件 633K/experiment/temperature_park.csv 是 20 s 间隔的完整序列（0→1200 s）。
-->

"""


def build(src: Path, stride: float) -> dict[str, bytes]:
    """返回 相对产物根目录的路径 -> 文件内容；不落盘，便于 --check 复用同一份逻辑。"""
    files: dict[str, bytes] = {}
    levels = sorted(int(p.name[:-1]) for p in src.glob("*K")
                    if p.is_dir() and re.fullmatch(r"\d+K", p.name))
    if not levels:
        raise SystemExit(f"源目录里没有 <温度>K 级别目录: {src}")

    anchor_rows: list[dict] = []
    manifest_levels: dict[str, dict] = {}

    for lv in levels:
        ldir = src / f"{lv}K"
        rel: dict[str, dict] = {}
        if (ldir / "experiment").is_dir():
            for p in sorted((ldir / "experiment").iterdir()):
                files[f"{lv}K/experiment/{p.name}"] = p.read_bytes()
                rel[p.name] = {"bytes": p.stat().st_size}
        of3d_meta = json.loads((ldir / "of3d" / "meta.json").read_text(encoding="utf-8"))
        for source in ("of3d", "ofax"):
            sdir = ldir / source
            if not sdir.is_dir():
                continue
            meta = json.loads((sdir / "meta.json").read_text(encoding="utf-8"))
            files[f"{lv}K/{source}/meta.json"] = (sdir / "meta.json").read_bytes()
            files[f"{lv}K/{source}/mass_yields.csv"] = (sdir / "mass_yields.csv").read_bytes()
            name = f"temperature_probes_{stride:g}s.csv"
            body, src_rows, out_rows = resample_probes(
                sdir / "temperature_probes.csv", stride)
            files[f"{lv}K/{source}/{name}"] = body
            rel[source] = {
                "n_cells": meta["n_cells"],
                "m0_kg": meta["m0_kg"],
                "theta_scale_for_extensive_quantities":
                    meta["theta_scale_for_extensive_quantities"],
                "wall_time_s": meta["wall_time_s"],
                "probe_rows_source": src_rows,
                "probe_rows_distilled": out_rows,
            }
        manifest_levels[str(lv)] = {
            "wall_temperature_K": of3d_meta["wall_temperature_K"],
            "endTime_s": of3d_meta["endTime_s"],
            "solver": of3d_meta["solver"],
            "files": rel,
        }
        anchor_rows.extend(anchors_for_level(lv, ldir))

    files["anchors.csv"] = render_anchors(anchor_rows)
    for doc in ("README.md", "REPORT.md"):
        p = src / doc
        if p.exists():
            files[doc] = (DISTILL_NOTE + p.read_text(encoding="utf-8")).encode("utf-8")
    if (src / "summary_yields.csv").exists():
        files["summary_yields.csv"] = (src / "summary_yields.csv").read_bytes()

    tarball = src.with_suffix(".tar.gz")
    has_tar = tarball.exists()
    manifest = {
        "dataset": "park_macro_tga",
        "description": "Park 25.4 mm 木球 macro-TGA 实验 + porousGasificationFoam "
                       "(OpenFOAM 8) 全 3D / 轴对称仿真的六温度（633-879 K）对标数据集"
                       "（提炼子集；全量在源目录）",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "generator": "scripts/cases/import_park_macro_tga_benchmark.py",
        "source_untracked": {
            "directory": f"{src.name}/",
            "tarball": tarball.name if has_tar else None,
            "tarball_sha256": sha256(tarball.read_bytes()) if has_tar else None,
            "tarball_bytes": tarball.stat().st_size if has_tar else None,
            "of_case_home": "~/dev/benchmarks/of8/macroTGA_<T>K-{3D,ax}/ （WSL，见 REPORT.md §7）",
        },
        "criteria_source": "scripts/cases/of_macro_tga_anchors.py（crossing = 线性插值首穿越）",
        "probe_resample_stride_s": stride,
        "levels": manifest_levels,
        "caveats": [
            "ofax 的广延量（kg）已乘 360/3 = 120 还原完整轴对称体；归一量与温度不受影响",
            "模型中心温度在热解段过冲远超炉温（688K ~1000 K @450 s），是该求解器成焦放热 + "
            "P1 辐射耦合的固有行为；以温度场对标时需知其存在",
            "仿真 t50 比实验快 10-25 %（低温端偏差更大）——新求解器先复现该偏差基线再评估改进",
            "根目录 massdrop_errors.txt 与主失重列数值不一致（疑为其他工况），未入库；"
            "按级别归档的 *_temperature_errors.dat 是温度误差，已保留",
            "实验记录不完整/偏短的级别（633K 温度与失重不同炉次；783K/831K 失重止于 320 s "
            "尚未走平）终点值只可作参考",
        ],
        "files": [{"path": k, "bytes": len(v), "sha256": sha256(v)}
                  for k, v in sorted(files.items())],
    }
    files["manifest.json"] = (json.dumps(manifest, indent=2, ensure_ascii=False)
                              + "\n").encode("utf-8")
    return files


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", type=Path, default=SRC_DEFAULT)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--probe-stride", type=float, default=PROBE_STRIDE_DEFAULT,
                    help="探针重采样间隔（秒），默认 1")
    ap.add_argument("--check", action="store_true",
                    help="不写盘，改为把重算结果与已入库文件逐一比对 sha256")
    args = ap.parse_args(argv)

    if not args.source.is_dir():
        print(f"源目录不存在: {args.source}\n"
              "（解压 park_macroTGA_benchmark.tar.gz 到仓库根即可重建）", file=sys.stderr)
        return 1

    files = build(args.source, args.probe_stride)
    # manifest 里的时间戳每次都变：比对时忽略 manifest.json 的时间字段差异
    total = sum(len(v) for k, v in files.items() if k != "manifest.json")
    print(f"{len(files)} 个文件, {total / 1024:.0f} KiB (不含 manifest 计时字段) -> {args.out}")

    if args.check:
        bad = []
        for rel, data in sorted(files.items()):
            p = args.out / rel
            if not p.exists():
                bad.append(f"缺失: {rel}")
                continue
            old = p.read_bytes()
            if rel == "manifest.json":
                if _strip_time(old) != _strip_time(data):
                    bad.append("不一致: manifest.json（除 generated_utc 外）")
            elif sha256(old) != sha256(data):
                bad.append(f"不一致: {rel}")
        tracked = {k for k in files}
        for p in sorted(args.out.rglob("*")):
            if p.is_file() and str(p.relative_to(args.out)).replace("\\", "/") not in tracked:
                bad.append(f"未登记于生成器: {p.relative_to(args.out)}")
        for b in bad:
            print("  " + b)
        print("校验: " + ("OK —— 已入库内容与源目录可复现一致" if not bad else f"{len(bad)} 处不符"))
        return 1 if bad else 0

    for rel, data in sorted(files.items()):
        p = args.out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        print(f"  wrote {rel} ({len(data) / 1024:.1f} KiB)")
    return 0


def _strip_time(raw: bytes) -> bytes:
    return re.sub(rb'"generated_utc": "[^"]*"', b'"generated_utc": ""', raw)


if __name__ == "__main__":
    raise SystemExit(main())
