"""Generate the six-temperature pyrolysis legs at the faithful inlet velocity .

User request : "按照当前参数计算所有温度的热解 把速度调成0.01".

Meaning of the three clauses, pinned here so the legs cannot drift:

  * 当前参数 = the CURRENT 736 K production recipe, i.e. the testbed the whole parity battle was fought on:
      configs/park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs_dh_nb.yaml
      (gas cp = constant 1000 K, fluid alpha = derived from kappa_eff(T), solid
      k/cp = per-species mixture on the Zuk paper values 2400/0.25 & 1500/0.2,
      darcy 2.5e6 / darcy-normal model, eps 0.4, Sutherland viscosity, eos
      compressible + gasState P0 = 101325, pyroMassSourceEnthalpy false,
      openZScalarBC true, 300 mm tube, 53 mm radius, DX 1e-3, DT 5e-3).
    NOT the older `configs/ax_ofcp_T*_suth.yaml` family: those carry the OF
    case's own solid Cp/k (1800/1054/1054, 0.341/0.156/0.156) and were run at
    05:20-06:51 today; the paper-value solid lane is the one the current
    baseline (and every parity leg) uses.
  * 所有温度 = the six Zuk/Park levels the OF reference case was swept at:
    633 / 688 / 736 / 783 / 831 / 879 K.  Each leg moves the THREE temperature
    setpoints together (right-wall thermalFluid, down-inlet thermalFluid,
    radiation Tambient) exactly as the kt family did, so "level" stays a
    single physical knob.
  * 0.01 = inlet velocity 0.005 -> 0.010 m/s (Zuk 2022 Table 10 measured; the
    parent 0.005 is half the measured value, registered debt P7).  In SI units
    the loader turns this into u_lu = v*DT/DX = 0.05.

Everything else -- including `endTime` -- is copied verbatim from the base; the
per-level endTime is the only other edit, and it is the OF window the reference
case itself ran (1500/1200/800/800/600/500 s for 633/688/736/783/831/879 K, see
`data/reference/park_macro_tga/anchors.csv` t_end_s).  Without it the low levels
would stop before char completion.

Text surgery only -- read / modify / write, never a YAML round-trip (AGENTS R50).

Usage:
    .venv/Scripts/python.exe scripts/experiments/ax_tscan_u01_leg_maker.py
    .venv/Scripts/python.exe scripts/experiments/ax_tscan_u01_leg_maker.py --check
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

BASE = REPO / "configs/park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs_dh_nb.yaml"
OUTDIR = REPO / "benchmarks/park3_ax/tscan_u01_2026-10-22"

# level_K -> (endTime [s], OF window of the same level)
LEVELS = {
    633: 1500.0,
    688: 1200.0,
    736: 800.0,
    783: 800.0,
    831: 600.0,
    879: 500.0,
}

INLET_SI = "0.010"          # Zuk 2022 Table 10 measured carrier-gas inlet [m/s]
INLET_LU = "0.05"           # 0.010 * DT/DX = 0.010 * 5e-3 / 1e-3

OLD_VEL_COMMENT = (
    "      # units: si ⇒ 本腿入口物理速度 0.005 m/s（DX=0.001, DT=0.005 ⇒ loader 换算 u_lu = u·dt/dx = 0.025）.\n"
    "      # 忠实值 = 实测入口风速 0.01 m/s（Zuk 2022 Table 10）；\n"
    "      # 本腿仍是实测值的一半 0.005 m/s：P5（2026-10-01 战役族迁移）未覆盖这批腿，忠实化属重跑义务（P7），此处只是不再谎称已改。\n"
    "      # 旧块讲的是本文件之外的口径或别的腿的读数——SI 单位制迁移（2026-09-27）与 P5（2026-10-01）之后没人回头改注释；现按本文件自己的 units/DX/DT 重写注释，velocity 数值一个没动。\n"
)

NEW_VEL_COMMENT = (
    "      # units: si ⇒ 本腿入口物理速度 0.010 m/s（DX=0.001, DT=0.005 ⇒ loader 换算 u_lu = u·dt/dx = 0.05）.\n"
    "      # 0.010 m/s = Zuk 2022 Table 10 的实测入口风速；父腿的 0.005 是它的一半（P7 重跑义务），\n"
    "      # 本族（tscan_u01_2026-10-22）按实测值统一取 0.010，六个温度档一致。\n"
    "      # 速度改大一倍 ⇒ 对流更快、te 提前；与父族（0.005）的差是单旋钮 A/B，见\n"
    "      # tests/docs/experiments/ax_tscan_u01_2026-10-22.md。\n"
)


def _replace_once(text: str, old: str, new: str, what: str, count: int = 1) -> str:
    n = text.count(old)
    if n != count:
        raise SystemExit(
            f"FAILED: expected exactly {count} occurrence(s) of {what}, found {n}\n"
            f"--- needle ---\n{old}\n"
        )
    return text.replace(old, new)


def _header(tag: str, level: int, end_time: float) -> str:
    return (
        f"# --- T-scan leg '{tag}' (2026-10-22) -------------------------------\n"
        f"# 唯一物理旋钮 = 炉温三设定点（right-wall thermalFluid / down-inlet\n"
        f"#   thermalFluid / radiationProperties.Tambient）= {level} K。\n"
        f"# 入口速度 = 0.010 m/s（Zuk Table 10 实测；父腿 0.005 的 P7 忠实化）。\n"
        f"# endTime = {end_time:.0f} s（OF 同档窗口，data/reference/park_macro_tga/anchors.csv）。\n"
        f"# 其余参数逐字来自当前 736 K 生产腿\n"
        f"#   configs/park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs_dh_nb.yaml\n"
        f"# 生成器 scripts/experiments/ax_tscan_u01_leg_maker.py；读数见\n"
        f"#   tests/docs/experiments/ax_tscan_u01_2026-10-22.md\n"
        f"# ------------------------------------------------------------------\n"
    )


def build_leg(text: str, level: int) -> str:
    tag = f"u01_T{level}"
    end_time = LEVELS[level]
    out = _header(tag, level, end_time) + text

    # 1. identity: name + four output trees
    out = _replace_once(
        out,
        "  name: park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs_dh_nb_suth\n",
        f"  name: park_macro_ax_m3_T{level}_asphere_dry_ofgeom_h300_kt_ngs_dh_nb_suth_{tag}\n",
        "basic.name",
    )
    for old, new, what in (
        ("runs/vtk_axT736_ngs_dh_nb_suth", f"runs/vtk_axT{level}_u01", "vtk path"),
        ("runs/ckpt_axT736_ngs_dh_nb_suth", f"runs/ckpt_axT{level}_u01", "ckpt path"),
        ("runs/snap_axT736_ngs_dh_nb_suth.yaml", f"runs/snap_axT{level}_u01.yaml", "snap path"),
        ("runs/sampling_axT736_ngs_dh_nb_suth", f"runs/sampling_axT{level}_u01", "sampling path"),
    ):
        out = _replace_once(out, old, new, what)

    # 2. the three temperature setpoints (right wall, down inlet, radiation ambient)
    out = _replace_once(out, "      value: 736.0\n", f"      value: {level}.0\n", "thermalFluid fixedValue", count=2)
    out = _replace_once(out, "  Tambient: 736.0\n", f"  Tambient: {level}.0\n", "radiation Tambient")

    # 3. inlet velocity 0.005 -> 0.010 (comment block + value)
    out = _replace_once(out, OLD_VEL_COMMENT, NEW_VEL_COMMENT, "inlet velocity comment block")
    out = _replace_once(out, "      - 0.005\n", f"      - {INLET_SI}\n", "inlet velocity value")

    # 4. per-level run window
    out = _replace_once(out, "  endTime: 800.0\n", f"  endTime: {end_time:.1f}\n", "timeControl.endTime")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default=str(BASE))
    ap.add_argument("--outdir", default=str(OUTDIR))
    ap.add_argument("--check", action="store_true", help="verify idempotence only")
    args = ap.parse_args()

    text = Path(args.base).read_text(encoding="utf-8")
    outdir = Path(args.outdir)

    if args.check:
        ok = True
        for level in LEVELS:
            p = outdir / f"ax_T{level}_u01.yaml"
            if not p.exists():
                print(f"MISSING {p}")
                ok = False
                continue
            same = build_leg(text, level) == p.read_text(encoding="utf-8")
            print(f"{'OK  ' if same else 'DIFF'} {p.relative_to(REPO)}")
            ok = ok and same
        return 0 if ok else 1

    outdir.mkdir(parents=True, exist_ok=True)
    for level in LEVELS:
        out = build_leg(text, level)
        p = outdir / f"ax_T{level}_u01.yaml"
        p.write_text(out, encoding="utf-8", newline="\n")
        import yaml  # noqa: PLC0415  (local import keeps the module import-light)

        yaml.safe_load(out)
        print(f"wrote {p.relative_to(REPO)}  ({len(out.splitlines())} lines, LF)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
