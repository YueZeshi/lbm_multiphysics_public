#!/usr/bin/env python3
"""Role: 重跑结局对照工具并刷新 park6 3D-vs-ax 的证据表与 README §7 表格。

Callers: 跑完 `run_park6_3d_campaign.py --tag w50d7b` 之后由 agent 调用一次；
        输出全部落在 `tests/docs/experiments/park6_3d_2026-11-01/`。

步骤（每一步都是无 Taichi 的子进程，只读采样 CSV）：
  1. `compare_3d_vs_ax_park6.py`（原战役 ax 根）→ `park6_3d_vs_ax_{summary,curves_T*}.csv|report.md`
  2. `compare_3d_vs_ax_park6.py`（阻力匹配 ax 根）→ `matched_dar1e7/…`
  3. `compare_park6_heating_parity.py` → `park6_3d_vs_ax_heating_parity.{csv,md}`
  4. `plot_3d_vs_ax_park6.py` → `park6_3d_vs_ax_{curves,summary}.png`（两套 ax 根各一份）
  5. 用上面生成的 CSV **现算** 并替换 README 的 `<!-- FINALIZE:… -->` 标记块

判据（R62/R68）：表里每个数字都必须由脚本从采样 CSV 算出；缺腿时默认拒绝写表
（`--allow-partial` 只用于中途检查，写出来的表会带 `⚠` 标记）。
"""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EVID_DEFAULT = REPO / "tests/docs/experiments/park6_3d_2026-11-01"
README_DEFAULT = EVID_DEFAULT / "README.md"
D3_DEFAULT = REPO / "runs/park6_3d_2026-11-01_w50d7b"
AX_MATCHED = REPO / "runs/park6_ax_2026-11-02_dar1e7"
AX_CAMPAIGN_DEFAULT = (
    "runs/park6_ofaligned_2026-10-29,"
    "runs/park6_rerun_2026-10-31,"
    "runs/park6_lead_2026-10-30"
)
TEMPS = (633, 688, 736, 783, 831, 879)


def run(cmd: list[str], allow_fail: bool = False) -> int:
    """Run one subprocess from the repo root and echo its tail."""
    print(f"$ {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(REPO), text=True, encoding="utf-8",
                          errors="replace", capture_output=True)
    tail = (proc.stdout + proc.stderr).strip().splitlines()[-6:]
    for line in tail:
        print(f"  {line}")
    if proc.returncode != 0 and not allow_fail:
        raise SystemExit(f"failed ({proc.returncode}): {' '.join(cmd)}")
    return proc.returncode


def read_csv(path: Path) -> list[dict[str, str]]:
    """Decode a sampling/evidence CSV tolerating NUL holes from killed writers."""
    if not path.is_file():
        return []
    raw = path.read_bytes().decode("utf-8", errors="replace").replace("\x00", "")
    rows = []
    for row in csv.DictReader(raw.splitlines()):
        rows.append({k: (v or "").strip() for k, v in row.items() if k is not None})
    return rows


def num(value: str) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out and abs(out) != float("inf") else None


def _fmt_pct(pct: float | None) -> str:
    """Percent value → compact string (keeps "≈0" for numerical zeros)."""
    if pct is None:
        return "—"
    if abs(pct) < 5e-4:
        return "≈0"
    if abs(pct) < 0.01:
        return f"{pct:.4g}"
    return f"{pct:.3f}"


def fmt_x_fraction(fraction: float | None) -> str:
    """`compare_3d_vs_ax_park6.py` summary stores mass-loss FRACTION, not percent."""
    return _fmt_pct(None if fraction is None else 100.0 * fraction)


def fmt_x_pct(pct: float | None) -> str:
    """`compare_park6_heating_parity.py` already stores percent."""
    return _fmt_pct(pct)


def fmt_t(value: float | None) -> str:
    return "—" if value is None else f"{value:.1f}"


def fmt_d(value: float | None) -> str:
    return "—" if value is None else f"{value:+.2f}"


def fill_marker(text: str, key: str, body: list[str]) -> str:
    """Replace whatever sits between the FINALIZE markers of ``key``."""
    pattern = re.compile(
        rf"(<!-- FINALIZE:{re.escape(key)} -->\n).*?(<!-- /FINALIZE:{re.escape(key)} -->)",
        re.S,
    )
    replacement = r"\g<1>" + "\n".join(body) + ("\n" if body else "") + r"\g<2>"
    new_text, count = pattern.subn(replacement, text)
    if count != 1:
        raise SystemExit(f"README marker {key!r} matched {count} times (want 1)")
    return new_text


def table_3d_vs_ax(rows: list[dict[str, str]], end: float, allow_partial: bool) -> list[str]:
    """Main §7 table: 3D vs the ORIGINAL 6e10 campaign ax legs."""
    by_temp = {}
    for row in rows:
        temp = num(row.get("T_K", ""))
        if temp is not None:
            by_temp[int(temp)] = row
    out = [
        "| T [K] | X_ax @50 s [%] | X_3d @50 s [%] | ΔX [pp] | TS_c ax [K] | TS_c 3d [K] "
        "| ΔTS_c [K] | TS_s ax [K] | TS_s 3d [K] |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    missing = []
    for temp in TEMPS:
        row = by_temp.get(temp)
        common = None if row is None else num(row.get("common_end", ""))
        if common is None or common < end - 1e-9 or num(row.get("d3_X@50s", "")) is None:
            missing.append(temp)
            if not allow_partial:
                continue
            out.append(f"| {temp} | [缺腿] | [缺腿] | [缺腿] | [缺腿] | [缺腿] | [缺腿] | [缺腿] | [缺腿] |")
            continue
        ax_x = num(row.get("ax_X@50s", ""))
        d3_x = num(row.get("d3_X@50s", ""))
        ax_c = num(row.get("ax_TSc@50s", ""))
        d3_c = num(row.get("d3_TSc@50s", ""))
        ax_s = num(row.get("ax_TS_surface_end", ""))
        d3_s = num(row.get("d3_TS_surface_end", ""))
        d_x = None if (ax_x is None or d3_x is None) else 100.0 * (d3_x - ax_x)
        d_c = None if (ax_c is None or d3_c is None) else d3_c - ax_c
        out.append(
            f"| {temp} | {fmt_x_fraction(ax_x)} | {fmt_x_fraction(d3_x)} | {fmt_d(d_x)} | "
            f"{fmt_t(ax_c)} | {fmt_t(d3_c)} | {fmt_d(d_c)} | {fmt_t(ax_s)} | {fmt_t(d3_s)} |"
        )
    if missing and not allow_partial:
        raise SystemExit(f"3D legs missing/too short: {missing} (pass --allow-partial to write a [缺腿] table)")
    return out


PARITY_LEG_LABEL = {
    "3D": "lbm3D",
    "ax_matched_1e7": "ax 匹配 1e7",
    "ax_campaign_6e10": "ax 战役 6e10",
}


def table_parity(rows: list[dict[str, str]], end: float, allow_partial: bool) -> list[str]:
    """§7.1 table: 3D / drag-matched ax / campaign ax at the same 50 s window."""
    by_key = {}
    for row in rows:
        temp = num(row.get("T_K", ""))
        leg = row.get("leg", "")
        if temp is not None and leg:
            by_key[(int(temp), leg)] = row
    out = [
        "| T [K] | 腿 | X@50s [%] | TS_surface@50s [K] | TS_center@50s [K] |",
        "|---|---|---|---|---|",
    ]
    missing = []
    for temp in TEMPS:
        for leg in ("3D", "ax_matched_1e7", "ax_campaign_6e10"):
            row = by_key.get((temp, leg))
            t_end = None if row is None else num(row.get("t_end", ""))
            took = None if row is None else num(row.get("X@50s", ""))
            if took is None or t_end is None or t_end < end - 1e-9:
                missing.append(f"{temp}/{leg}")
                if not allow_partial:
                    continue
                out.append(f"| {temp} | {PARITY_LEG_LABEL[leg]} | [缺腿] | [缺腿] | [缺腿] |")
                continue
            out.append(
                f"| {temp} | {PARITY_LEG_LABEL[leg]} | {fmt_x_pct(took)} | "
                f"{fmt_t(num(row.get('TSs@50s', '')))} | {fmt_t(num(row.get('TSc@50s', '')))} |"
            )
    if missing and not allow_partial:
        raise SystemExit(f"parity rows missing/too short: {missing} (pass --allow-partial to write a [缺腿] table)")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--d3-root", default=str(D3_DEFAULT))
    ap.add_argument("--end", type=float, default=50.0)
    ap.add_argument("--evid", default=str(EVID_DEFAULT))
    ap.add_argument("--readme", default=str(README_DEFAULT))
    ap.add_argument(
        "--ax-campaign",
        default=AX_CAMPAIGN_DEFAULT,
        help="原战役（darcy=6e10）ax 腿根，逗号分隔可给多个回退根；"
        "仓库内归档副本在 tests/docs/experiments/park6_3d_2026-11-01/raw_sampling/ax_campaign_6e10",
    )
    ap.add_argument(
        "--ax-matched",
        default=str(AX_MATCHED),
        help="阻力匹配（darcy=1e7）ax 腿根；归档副本在 "
        "tests/docs/experiments/park6_3d_2026-11-01/raw_sampling/ax_matched_1e7",
    )
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--skip-tools", action="store_true", help="只重填 README（不重跑对照工具）")
    args = ap.parse_args()

    evid = Path(args.evid)
    ax_campaign_roots = [Path(p.strip()) for p in args.ax_campaign.split(",") if p.strip()]
    if not ax_campaign_roots:
        print("--ax-campaign 为空：需要至少一个 ax 战役腿根目录")
        return 2
    py = sys.executable
    end_arg = f"{args.end:g}"
    cmp_script = "scripts/experiments/compare_3d_vs_ax_park6.py"

    if not args.skip_tools:
        main_cmd = [py, cmp_script, "--d3-root", args.d3_root, "--end", end_arg,
                    "--out-dir", str(evid)]
        for root in ax_campaign_roots:
            main_cmd += ["--ax-root", str(root)]
        run(main_cmd, allow_fail=True)
        run([py, cmp_script, "--d3-root", args.d3_root, "--end", end_arg,
             "--ax-root", args.ax_matched, "--out-dir", str(evid / "matched_dar1e7")],
            allow_fail=True)
        run([py, "scripts/experiments/compare_park6_heating_parity.py",
             "--d3-root", args.d3_root, "--ax-matched", args.ax_matched,
             "--ax-campaign", str(ax_campaign_roots[0]), "--out-dir", str(evid)],
            allow_fail=True)
        run([py, "scripts/experiments/plot_3d_vs_ax_park6.py", "--dir", str(evid)], allow_fail=True)
        run([py, "scripts/experiments/plot_3d_vs_ax_park6.py",
             "--dir", str(evid / "matched_dar1e7")], allow_fail=True)

    summary = read_csv(evid / "park6_3d_vs_ax_summary.csv")
    parity = read_csv(evid / "park6_3d_vs_ax_heating_parity.csv")
    table_main = table_3d_vs_ax(summary, args.end, args.allow_partial)
    table_par = table_parity(parity, args.end, args.allow_partial)

    readme = Path(args.readme)
    if not readme.is_file():
        print(f"README not found: {readme} — point --readme at an existing README "
              f"(use a copy for dry runs)")
        return 2
    text = readme.read_text(encoding="utf-8")
    text = fill_marker(text, "3D_VS_AX", table_main)
    text = fill_marker(text, "PARITY", table_par)
    readme.write_text(text, encoding="utf-8", newline="\n")

    print(f"README refreshed: {readme}")
    print(f"  main table rows: {len(table_main)}, parity rows: {len(table_par)}")
    if args.allow_partial:
        print("  WARNING partial mode: table cells may carry missing-leg markers")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
