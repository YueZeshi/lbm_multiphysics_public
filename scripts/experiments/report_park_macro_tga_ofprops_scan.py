"""Print the markdown tables of the three-arm OF-property scan report.

Role:
    Read-only table generator for
    ````.  It
    (a) recomputes the gas transport properties of the three arms at 736 K
    from the benchmark YAML files, (b) reads the reference long table produced
    by ``build_park_macro_tga_reference.py``, and (c) reads the per-arm
    ``metrics.csv`` written by ``compare_park_macro_tga_scan.py``.  Every number
    that appears in the report can therefore be regenerated instead of copied
    by hand (CONTRIBUTING.md R68).

Callers:
    Manual: ``.venv/Scripts/python.exe scripts/experiments/report_park_macro_tga_ofprops_scan.py``
    (from the repository root).  stdout is the markdown; redirect it to
    ```` to
    refresh the provenance copy.

Contract notes:
    * The three arms are: ``baseline`` (the pre-alignment 736 K leg
      ``ax_T736_park3_v1``), ``oflatt`` (arm A, lattice-basis polynomial fit)
      and ``ofeucken`` (arm B, tree-route in-kernel Eucken / NASA7).
    * Arms whose run directory has not produced ``metrics.csv`` yet are
      reported as ``missing`` instead of silently skipped.
    * The OF reference is recomputed here from the OpenFOAM constants
      (dynamic Sutherland As/Ts, NASA7 N2 rows, Eucken kappa, ideal gas rho) so
      the ratios do not depend on any hand-copied number.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
FIG_ROOT = ROOT / "tests" / "docs" / "experiments" / "figs" / "park_macro_tga_3way"
REF_CSV = ROOT / "tests" / "docs" / "experiments" / "data" / "park_macro_tga_reference.csv"

ARM_ORDER = ("baseline", "oflatt", "ofeucken")
# Table 4 lists both 736 K baselines (current config vs archived old solid set); the archive leg
# is not an arm of the scan, so it is kept out of ARM_ORDER / the "missing arms" bookkeeping.
ARM_TABLE_ORDER = ("baseline", "baseline_archive", "oflatt", "ofeucken")
# figure directory per logical arm; the archived pre-alignment leg is kept separate on purpose
# (devlog e--1: it ran a different solid property set, 2400/1500/1500 vs 1800/1054/1054).
ARM_DIRS = {
    "baseline": "baseline_current",
    "baseline_archive": "baseline_archive",
    "oflatt": "oflatt",
    "ofeucken": "ofeucken",
}
ARM_LABEL = {
    "baseline": "基线 h2_mu1（当前配置，固相 species 导出）",
    "baseline_archive": "历史归档 v1（旧固相 2400/1500/1500）",
    "oflatt": "臂 A oflatt（lattice 多项式拟合）",
    "ofeucken": "臂 B ofeucken（in-kernel Eucken/NASA7）",
}
ARM_YAML = {
    "baseline": ROOT / "benchmarks" / "park3_ax" / "ax_T736_park3.yaml",
    "oflatt": ROOT / "benchmarks" / "park3_ax" / "tscan_oflatt_2026-10-20" / "ax_T736_park3_oflatt.yaml",
    "ofeucken": (
        ROOT / "benchmarks" / "park3_ax" / "tscan_ofeucken_2026-10-20" / "ax_T736_park3_ofeucken.yaml"
    ),
}
# solid property sets of the two 736 K baselines (devlog docs/devlog//.md e--1)
SOLID_SETS = {
    "baseline": (
        "species 导出：wood/intermediate/char cp 1800/1054/1054、k 0.341/0.156/0.156",
        "当前配置 `benchmarks/park3_ax/ax_T736_park3.yaml`，腿 `runs/benchmarks/park3_ax/transfer_visc_sweep/h2_mu1/`",
    ),
    "baseline_archive": (
        "旧 `solidCp/solidCond`：cp 2400/1500/1500、k 0.25/0.20/0.20",
        "归档腿 `runs/benchmarks/park3_ax/ax_T736_park3_v1/`",
    ),
}
REF_ROOT = ROOT / "data" / "reference" / "park_macro_tga"
TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

TEMPERATURES = (633, 688, 736, 783, 831, 879)
PROP_T = 736.0
PROP_T_INT = 736
DX = 1.0e-3
DT = 5.0e-3

# Attribution controls (sensitivity experiments, not physical conclusions; yaml + logs live in
# _tmp/controls and are not committed). Figures/metrics come from compare_park_macro_tga_scan.py.
CONTROL_LEGS = (
    ("C2", "臂 A 物性 + 基线 μ（Sutherland As 1.3376e-06 / Ts 170，运动学）", FIG_ROOT / "controls" / "C2_armA_basemu"),
    (
        "C5",
        "臂 A + 气相 κ 改回常数 0.0258（cp 多项式保留）",
        FIG_ROOT / "controls" / "C5_constk",
    ),
    (
        "C6",
        "臂 A + 气相 cp 改回常数 1000（κ 多项式保留）",
        FIG_ROOT / "controls" / "C6_constcp",
    ),
    (
        "C7",
        "臂 A + OF 等效边界发射率 ε=0.237（1−exp(−180·1.5e−3)，替代 UDF 0.7+0.22·ramp(T)）",
        FIG_ROOT / "controls" / "C7_eps_of",
    ),
)
# Controls that were planned but deliberately not run (kept for provenance; currently empty).
CONTROL_NOT_RUN: tuple[tuple[str, str, str], ...] = ()

# OpenFOAM porousGasificationFoam gas constants (docs/of/of_reference_case_parameters.yaml):
# nitrogen, dynamic Sutherland mu = As*T^1.5/(T+Ts) [Pa s], ideal gas at P0.
P0_PA = 101325.0
M_N2 = 28.0134  # kg/kmol
R_S = 8.314462618e3 / M_N2  # 296.802... J/(kg K)
AS = 1.67212e-06
TS = 170.672
R_UNIVERSAL = 8.314462618


# --------------------------------------------------------------------------- helpers


def _f(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _nm(value: float | None, digits: int = 2, suffix: str = "") -> str:
    if value is None:
        return "-"
    return f"{value:.{digits}f}{suffix}"


def _sci(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "-"
    return f"{value:.{digits}e}"


def load_reference(path: Path) -> dict[tuple[int, str, str], float | None]:
    if not path.is_file():
        raise SystemExit(f"REPORT FAILED: reference CSV not found: {path}")
    table: dict[tuple[int, str, str], float | None] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (int(row["T_furnace_K"]), row["source"], row["metric"])
            table[key] = _f(row["value"])
    if not table:
        raise SystemExit(f"REPORT FAILED: reference CSV is empty: {path}")
    return table


def ref(table: dict[tuple[int, str, str], float | None], t: int, source: str, metric: str) -> float | None:
    return table.get((t, source, metric))


def load_arm(arm: str) -> dict[tuple[int, str], float | None] | None:
    """Return {(T, quantity): lbm value} from the arm's compare metrics.csv."""
    return load_metrics(FIG_ROOT / ARM_DIRS[arm] / "metrics.csv")


def load_metrics(path: Path) -> dict[tuple[int, str], float | None] | None:
    if not path.is_file():
        return None
    out: dict[tuple[int, str], float | None] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            out[(int(row["T_furnace_K"]), row["quantity"])] = _f(row.get("lbm"))
    return out


def load_t_end(folder: Path | str) -> dict[int, float]:
    """{T: t_end_s} from a compare summary.json (controls are run per temperature)."""
    path = (folder if isinstance(folder, Path) else FIG_ROOT / folder) / "summary.json"
    if not path.is_file():
        return {}
    legs = json.loads(path.read_text(encoding="utf-8")).get("legs", {})
    return {
        int(t): float(leg["t_end_s"]) for t, leg in legs.items() if leg.get("t_end_s") is not None
    }


def arm_temperatures(rows: dict[tuple[int, str], float | None] | None) -> set[int]:
    return {t for (t, _) in rows} if rows else set()


# --------------------------------------------------------------------------- arm physics


def _poly(coef: list[float], t: float) -> float:
    return sum(c * t**i for i, c in enumerate(coef))


def _nasa7_cp_mass(rows: list[list[float]], t: float) -> float:
    """OpenFOAM janaf rows are molar (J/(kmol K)); the YAML stores them / M_N2."""
    low, high = rows
    coef = low if t < 1000.0 else high
    return sum(coef[i] * t**i for i in range(5)) * R_UNIVERSAL


def _sutherland_dynamic(t: float) -> float:
    return AS * t**1.5 / (t + TS)


def _eucken(mu: float, t: float) -> float:
    cv = _nasa7_cp_mass(_load_of_nasa(), t) - R_S
    return mu * cv * (1.32 + 1.77 * R_S / cv)


def _load_of_nasa() -> list[list[float]]:
    data = yaml.safe_load(ARM_YAML["ofeucken"].read_text(encoding="utf-8"))
    return data["thermalPropertiesFluid"]["capacity"]["data"]


def _of_props(t: float) -> dict[str, float]:
    mu = _sutherland_dynamic(t)
    rho = P0_PA / (R_S * t)
    cp = _nasa7_cp_mass(_load_of_nasa(), t)
    kappa = _eucken(mu, t)
    alpha = kappa / (rho * cp)
    return {"mu": mu, "cp": cp, "kappa": kappa, "alpha": alpha, "nu": mu / rho, "rho": rho}


def _arm_a_props(t: float) -> dict[str, float]:
    data = yaml.safe_load(ARM_YAML["oflatt"].read_text(encoding="utf-8"))
    fluid = data["thermalPropertiesFluid"]
    cp = _poly(fluid["capacity"]["data"], t)
    k_eff = _poly(fluid["conductivity"]["data"], t)  # = kappa(T)*T/(P0/Rs), lattice effective
    nu = AS * t**1.5 / (t + TS)  # standalone sutherland -> KINEMATIC, As fitted to OF mu
    rho = P0_PA / (R_S * t)
    return {"mu": nu * rho, "cp": cp, "kappa": k_eff, "alpha": k_eff / cp, "nu": nu, "rho": rho}


def _baseline_props(t: float) -> dict[str, float]:
    """Pre-alignment leg: lattice constants (constant thermalDiff / capacity / conductivity)."""
    data = yaml.safe_load(ARM_YAML["baseline"].read_text(encoding="utf-8"))
    visc = data["flowProperties"]["viscosity"]
    nu = float(visc["As"]) * t**1.5 / (t + float(visc["Ts"]))
    fluid = data["thermalPropertiesFluid"]
    cp = float(fluid["capacity"]["value"])
    kappa = float(fluid["conductivity"]["value"])
    diff = fluid["thermalDiff"]
    alpha = float(diff["value"]) if diff["type"] == "constant" else kappa / cp
    rho = P0_PA / (R_S * t)
    return {
        "mu": nu * rho,
        "cp": cp,
        "kappa": kappa,
        "alpha": alpha,
        "nu": nu,
        "rho": rho,
        "kappa_used": float(diff["type"] != "constant"),
    }


def _arm_b_props(t: float) -> dict[str, float]:
    """Arm B is by construction the OF tree route (dynamic mixture + Eucken)."""
    return _of_props(t)


def _substeps(alpha_band_max: float) -> int:
    """Host radial-FV substep count: m = ceil(4 * d_lu_max) (transport doc section 3).

    The 1e-9 guard keeps an exact integer (e.g. d_lu = 0.5 -> 2.0000000000000004 in
    floating point) from rounding up to the next substep.
    """
    return int(math.ceil(4.0 * alpha_band_max * DT / DX**2 - 1e-9))


def _band_max_alpha(arm: str) -> tuple[float, int]:
    top = {"baseline": 2300.0, "oflatt": 950.0, "ofeucken": 1200.0}[arm]
    if arm == "baseline":
        alpha = _baseline_props(top)["alpha"]
    elif arm == "oflatt":
        alpha = _arm_a_props(top)["alpha"]
    else:
        alpha = _of_props(top)["alpha"]
    return top, _substeps(alpha)


def property_table() -> str:
    of = _of_props(PROP_T)
    base = _baseline_props(PROP_T)
    a = _arm_a_props(PROP_T)
    b = _arm_b_props(PROP_T)
    band_a, m_a = _band_max_alpha("oflatt")
    band_b, m_b = _band_max_alpha("ofeucken")
    _, m_base = _band_max_alpha("baseline")
    d_lu = DT / DX**2

    def ratio(value: float, reference: float) -> str:
        return f"{value / reference:.5f}"

    rows = [
        ("μ [Pa·s]", _sci(of["mu"]), _sci(base["mu"]) + "（等效）", ratio(base["mu"], of["mu"]),
         "n/a（运动学契约）", "-", _sci(b["mu"]), ratio(b["mu"], of["mu"])),
        ("cp [J/(kg·K)]", _nm(of["cp"], 3), _nm(base["cp"], 3), ratio(base["cp"], of["cp"]),
         _nm(a["cp"], 3), ratio(a["cp"], of["cp"]), _nm(b["cp"], 3), ratio(b["cp"], of["cp"])),
        ("κ [W/(m·K)]", _sci(of["kappa"], 6),
         _sci(base["kappa"], 6) + ("（参与 α）" if base["kappa_used"] else "（不参与 α）"),
         ratio(base["kappa"], of["kappa"]), _sci(a["kappa"], 6), ratio(a["kappa"], of["kappa"]),
         _sci(b["kappa"], 6), ratio(b["kappa"], of["kappa"])),
        ("α [m²/s]", _sci(of["alpha"], 6), _sci(base["alpha"], 6), ratio(base["alpha"], of["alpha"]),
         _sci(a["alpha"], 6), ratio(a["alpha"], of["alpha"]), _sci(b["alpha"], 6),
         ratio(b["alpha"], of["alpha"])),
        ("ν [m²/s]", _sci(of["nu"], 6), _sci(base["nu"], 6), ratio(base["nu"], of["nu"]),
         _sci(a["nu"], 6), ratio(a["nu"], of["nu"]), _sci(b["nu"], 6), ratio(b["nu"], of["nu"])),
        ("ρ 基准 [-]", _nm(of["rho"], 5) + " kg/m³（物理）", "ρ_lu≈1（格子）", "-",
         "ρ_lu≈1（格子）", "-", _nm(b["rho"], 5) + " kg/m³（物理）", "-"),
        ("物种 D [m²/s]", "-", "1e-5", "-", "1e-5", "-", f"{of['nu'] / 0.694:.4e}", "-"),
        (f"d_lu = α·dt/dx² @{PROP_T:.0f} K [-]", _nm(of["alpha"] * d_lu, 4),
         _nm(base["alpha"] * d_lu, 4), ratio(base["alpha"], of["alpha"]),
         _nm(a["alpha"] * d_lu, 4), ratio(a["alpha"], of["alpha"]),
         _nm(b["alpha"] * d_lu, 4), ratio(b["alpha"], of["alpha"])),
        ("TV 子步 m [-]", "-", f"{m_base}（常数 α）", "-", f"{m_a}（带顶 {band_a:.0f} K）", "-",
         f"{m_b}（带顶 {band_b:.0f} K）", "-"),
    ]
    lines = [
        f"| 物理量 @ {PROP_T:.0f} K | OpenFOAM 口径（复算） | 基线 h2_mu1（当前配置气相 lattice 口径） | 基线 / OF "
        "| 臂 A oflatt | A / OF | 臂 B ofeucken | B / OF |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    lines += [f"| {r[0]} | " + " | ".join(r[1:]) + " |" for r in rows]
    lines += [
        "",
        "**基线列的口径更正（重要）**：表里基线列的**气相**物性是当前配置 "
        "`benchmarks/park3_ax/ax_T736_park3.yaml` 的 lattice 常数口径（与 h2_mu1 腿的 yaml 同值）；"
        "但**固相**物性只有一个版本能用——h2_mu1 腿用的是当前 species 导出（wood/intermediate/char "
        "cp 1800/1054/1054、k 0.341/0.156/0.156），归档腿 `ax_T736_park3_v1` 用的是旧 "
        "`solidCp/solidCond`（2400/1500/1500、0.25/0.20/0.20），两者峰值差 43 K / 95 s。"
        "本报告的「基线」一律指 h2_mu1；归档腿只作历史对照单列在表 5b（根因与自证见 "
        "`docs/devlog/2026-10/2026-10-20.md` 的 e-2026-10-20-1 条目、"
        "`tests/docs/experiments/ax_T736_transfer_visc_sweep_2026-10-19.md` §3.0 勘误）。",
        "",
        "基线气相（`benchmarks/park3_ax/ax_T736_park3.yaml`）是 lattice 常数口径：`thermalDiff: constant 1e-4`"
        "（所以 α = 1e-4 常数，`conductivity: 0.0258` **不参与** α）、`capacity: constant 1000`、"
        f"`viscosity: sutherland As=1.3376e-06 Ts=170`（运动学 → ν = {_sci(base['nu'])} m²/s）、"
        "物种 D 常数 1e-5。它的 α 是 OF 的 "
        f"{base['alpha'] / of['alpha']:.3f}×、ν 是 {base['nu'] / of['nu']:.3f}×：既没有 OF 动力 μ 的对齐，"
        "也没有 cp(T)/κ(T)。",
        "",
        "臂 A 的 `viscosity: {type: sutherland}` 没有 `dynamic: true`，按 `src/LBM/LBM_ax/_core.py` 的契约走"
        "**运动学** ν = As·T^1.5/(T+Ts)；而 As/Ts 是从 OF 的**动力** μ 拟合来的，所以 A 的 ν = 0.464 × OF，"
        "μ 的比值没有物理含义（表里按「n/a」处理，等效 μ_eff = ν·ρ_phys = "
        f"{_sci(a['mu'])} Pa·s = {a['mu'] / of['mu']:.4f} × OF）。",
        "",
        "臂 A 的 κ 是**格子等效** κ_eff = κ(T)·T/(P0/Rs)（P0/Rs = "
        f"{P0_PA / R_S:.3f} K·kg/m³），是按 ρ_lu≈1 放大的值；与 ρ_phys 的 α 因此抵消，α 与 OF 一致到 "
        f"{a['alpha'] / of['alpha']:.5f}。臂 B 用 `fluidDiffusivityDensityBasis: physical`，κ/α 直接是物理量。",
        "",
        "物种扩散系数：基线/臂 A `diffusitivity: {type: constant, value: 1e-5}`；臂 B "
        f"`Schmidt Sc=0.694, Tref=736` → D = ν(736)/0.694 = {of['nu'] / 0.694:.4e} m²/s"
        f"（{of['nu'] / 0.694 / 1e-5:.1f}× 基线/臂 A）。",
        "",
        f"**A/B 的差同时含三件事**：动量 ν（B/A = {b['nu'] / a['nu']:.4f}×）、κ/cp 的求值路径"
        f"（多项式拟合 vs 树内 Eucken/NASA7，α 相同但 κ 相差 {a['kappa'] / b['kappa']:.4f}×）、"
        f"物种 D（{of['nu'] / 0.694 / 1e-5:.1f}×）。**不是**「只换了 k」的对拍。",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- reference tables


def reference_mass_table(table: dict[tuple[int, str, str], float | None]) -> str:
    lines = [
        "| T [K] | X_exp 末 [%] | X_ofax 末 [%] | X_of3d 末 [%] | char_frac ofax | char_frac of3d "
        "| te_Ys_050 exp [s] | te_Ys_050 ofax [s] | te_Ys_050 of3d [s] |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for t in TEMPERATURES:
        lines.append(
            "| {t} | {xe} | {xa} | {xd} | {ca} | {cd} | {ee} | {ea} | {ed} |".format(
                t=t,
                xe=_nm(ref(table, t, "exp_mass", "conversion_end_pct")),
                xa=_nm(ref(table, t, "ofax", "conversion_end_pct")),
                xd=_nm(ref(table, t, "of3d", "conversion_end_pct")),
                ca=_nm(ref(table, t, "ofax", "char_frac_end"), 6),
                cd=_nm(ref(table, t, "of3d", "char_frac_end"), 6),
                ee=_nm(ref(table, t, "exp_mass", "te_Ys_050"), 1),
                ea=_nm(ref(table, t, "ofax", "te_Ys_050"), 1),
                ed=_nm(ref(table, t, "of3d", "te_Ys_050"), 1),
            )
        )
    return "\n".join(lines)


def reference_temp_table(table: dict[tuple[int, str, str], float | None]) -> str:
    lines = [
        "| T [K] | Tc fig3 峰 [K] @ t [s] | Tc ofax 峰 [K] @ t [s] | Tc of3d 峰 [K] @ t [s] "
        "| Ts fig3 峰 [K] @ t [s] | Ts ofax 峰 [K] @ t [s] | Ts of3d 峰 [K] @ t [s] "
        "| 平台起点 ofax/of3d [s] |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for t in TEMPERATURES:
        def pair(source: str, peak: str, when: str) -> str:
            value = ref(table, t, source, peak)
            time = ref(table, t, source, when)
            if value is None:
                return "-"
            return f"{value:.1f} @ {time:.0f}"

        lines.append(
            f"| {t} | {pair('fig3_center', 'T_center_peak_K', 'T_center_peak_t_s')} "
            f"| {pair('ofax', 'T_center_peak_K', 'T_center_peak_t_s')} "
            f"| {pair('of3d', 'T_center_peak_K', 'T_center_peak_t_s')} "
            f"| {pair('fig3_surface', 'T_surface_peak_K', 'T_surface_peak_t_s')} "
            f"| {pair('ofax', 'T_surface_peak_K', 'T_surface_peak_t_s')} "
            f"| {pair('of3d', 'T_surface_peak_K', 'T_surface_peak_t_s')} "
            f"| {_nm(ref(table, t, 'ofax', 'probe_plateau_start_s'), 0)} / "
            f"{_nm(ref(table, t, 'of3d', 'probe_plateau_start_s'), 0)} |"
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------- LBM arm tables

ARM_QUANTITIES = (
    ("conversion_end_pct", "X 末 [%]", 2),
    ("char_frac_end", "char_frac 末", 4),
    ("te_Ys_050", "te_Ys_050 [s]", 1),
    ("T_center_peak_K", "Tc 峰 [K]", 1),
    ("T_center_peak_t_s", "t(Tc 峰) [s]", 0),
    ("T_surface_peak_K", "Ts 峰 [K]", 1),
    ("T_surface_peak_t_s", "t(Ts 峰) [s]", 0),
    ("Tgas_center_peak_K", "Tgas 峰 [K]", 1),
)


def arm_legs(arm: str) -> dict[int, dict[str, float]]:
    """{T: {t_end_s, expected_end_s, samples, truncated}} from the arm's compare summary.json."""
    path = FIG_ROOT / ARM_DIRS[arm] / "summary.json"
    if not path.is_file():
        return {}
    legs = json.loads(path.read_text(encoding="utf-8")).get("legs", {})
    out: dict[int, dict[str, float]] = {}
    for level, leg in legs.items():
        if leg.get("t_end_s") is None:
            continue  # invalid (diverged) legs carry t_end_s=None and no readings
        out[int(level)] = {
            "t_end_s": float(leg["t_end_s"]),
            "expected_end_s": float(leg["expected_end_s"]),
            "samples": float(leg["samples"]),
            "truncated": 1.0 if leg.get("truncated") else 0.0,
        }
    return out


def arm_invalid(arm: str) -> dict[int, str]:
    """{T: reason} for legs that exist but diverged (NaN/Inf), from the compare summary.json."""
    path = FIG_ROOT / ARM_DIRS[arm] / "summary.json"
    if not path.is_file():
        return {}
    legs = json.loads(path.read_text(encoding="utf-8")).get("legs", {})
    out: dict[int, str] = {}
    for level, leg in legs.items():
        if leg.get("origin") == "invalid":
            reason = str(leg.get("error") or "invalid")
            out[int(level)] = "非有限样本：" + reason.split(": ", 1)[-1]
    return out


def _leg_cell(info: dict[str, float] | None) -> str:
    if not info:
        return "-"
    if info["truncated"]:
        return f"{info['t_end_s']:.0f}（truncated，预期 {info['expected_end_s']:.0f}）"
    return f"{info['t_end_s']:.0f}"


def arm_table(
    arm: str, rows: dict[tuple[int, str], float | None] | None, refs: dict[tuple[int, str, str], float | None]
) -> str:
    head = "| T [K] | " + " | ".join(label for _, label, _ in ARM_QUANTITIES) + " | 数据到 [s] |"
    lines = [
        f"**{ARM_LABEL[arm]}**",
        "",
        head,
        "| --- | " + " | ".join("---" for _ in ARM_QUANTITIES) + " | --- |",
    ]
    present = arm_temperatures(rows)
    legs = arm_legs(arm)
    invalid = arm_invalid(arm)
    for t in TEMPERATURES:
        if t in invalid:
            lines.append(f"| {t} | invalid (diverged)" + " |" * len(ARM_QUANTITIES) + f" | {invalid[t]} |")
            continue
        if t not in present:
            lines.append(f"| {t} | missing" + " |" * len(ARM_QUANTITIES) + " | - |")
            continue
        cells = []
        for quantity, _, digits in ARM_QUANTITIES:
            value = rows.get((t, quantity)) if rows else None
            cells.append("-" if value is None else f"{value:.{digits}f}")
        lines.append(f"| {t} | " + " | ".join(cells) + f" | {_leg_cell(legs.get(t))} |")
    return "\n".join(lines)


DELTA_PAIRS = (
    ("X 末 [%]", "conversion_end_pct", "ofax"),
    ("char_frac 末", "char_frac_end", "ofax"),
    ("te_Ys_050 [s]", "te_Ys_050", "ofax"),
    ("Tc 峰 [K]", "T_center_peak_K", "ofax"),
    ("t(Tc 峰) [s]", "T_center_peak_t_s", "ofax"),
    ("Ts 峰 [K]", "T_surface_peak_K", "ofax"),
    ("Tgas 峰 [K]", "Tgas_center_peak_K", "ofax"),
)


def delta_table(arm_rows: dict[str, dict[tuple[int, str], float | None] | None], t: int) -> str:
    lines = [
        f"| 指标 @ {t} K | 基线 h2_mu1 | 臂 A oflatt | 臂 B ofeucken | OF ofax | OF of3d | 实验 | Fig.3 |"
        " 臂 A − ofax | 臂 A − of3d |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    metric_digits = {
        "conversion_end_pct": 2,
        "char_frac_end": 4,
        "te_Ys_050": 1,
        "T_center_peak_K": 1,
        "T_center_peak_t_s": 0,
        "T_surface_peak_K": 1,
        "Tgas_center_peak_K": 1,
    }
    ref_table = load_reference(REF_CSV)
    for label, quantity, _ in DELTA_PAIRS:
        digits = metric_digits[quantity]
        cells = []
        arm_values: dict[str, float | None] = {}
        for arm in ARM_ORDER:
            rows = arm_rows.get(arm)
            value = rows.get((t, quantity)) if rows else None
            arm_values[arm] = value
            cells.append("-" if value is None else f"{value:.{digits}f}")
        ofax = ref(ref_table, t, "ofax", quantity)
        of3d = ref(ref_table, t, "of3d", quantity)
        exp_value = ref(ref_table, t, "exp_mass", quantity)
        fig3 = ref(ref_table, t, "fig3_center", quantity)
        cells += [
            "-" if ofax is None else f"{ofax:.{digits}f}",
            "-" if of3d is None else f"{of3d:.{digits}f}",
            "-" if exp_value is None else f"{exp_value:.{digits}f}",
            "-" if fig3 is None else f"{fig3:.{digits}f}",
        ]
        for target in (ofax, of3d):
            value = arm_values["oflatt"]
            cells.append("-" if (value is None or target is None) else f"{value - target:+.{digits}f}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- raw series readers
# The new report sections (early conversion, radial profiles) need values that are not in the
# reference long table; they are recomputed here from the read-only source CSVs, so every number
# stays traceable to a file path (R68).


def _cell_token(cell: str) -> str:
    match = TOKEN.search(cell)
    return match.group(0) if match else ""


def _read_columns(path: Path) -> dict[str, list[float]]:
    """Read a CSV whose header may sit in a '#' line; keys are the first identifier of each header cell."""
    if not path.is_file():
        raise SystemExit(f"REPORT FAILED: missing input file: {path}")
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    data_start = None
    for index, line in enumerate(lines):
        cell = line.split(",")[0].strip()
        try:
            float(cell)
        except ValueError:
            continue
        data_start = index
        break
    if data_start is None:
        raise SystemExit(f"REPORT FAILED: no numeric rows in {path}")
    width = len(lines[data_start].split(","))
    header: list[str] | None = None
    for index in range(data_start - 1, -1, -1):
        tokens = [_cell_token(cell) for cell in lines[index].split(",")[:width]]
        if len(tokens) == width and all(tokens):
            header = tokens
            break
    if header is None:
        raise SystemExit(f"REPORT FAILED: no header with {width} columns in {path}")
    columns: dict[str, list[float]] = {name: [] for name in header}
    for line in lines[data_start:]:
        cells = line.split(",")
        if len(cells) < width:
            continue
        for name, cell in zip(header, cells[:width]):
            columns[name].append(float(cell))
    return columns


def _interp(t: list[float], y: list[float], query: float) -> float | None:
    if not t or query < t[0] - 1e-9 or query > t[-1] + 1e-9:
        return None
    for index in range(1, len(t)):
        if t[index] >= query - 1e-12:
            span = t[index] - t[index - 1]
            if span <= 0.0:
                return y[index]
            weight = (query - t[index - 1]) / span
            return y[index - 1] + weight * (y[index] - y[index - 1])
    return y[-1]


def _first_value_column(columns: dict[str, list[float]]) -> list[float]:
    for name, values in columns.items():
        if name not in ("t", "time_s"):
            return values
    raise SystemExit("REPORT FAILED: series without a value column")


def _ref_conversion(source: str, level: int, query: float) -> float | None:
    """X [%] at t = query from the raw reference CSV of one source (independent of the long table)."""
    if source == "exp_mass":
        path = REF_ROOT / f"{level}K" / "experiment" / f"massdrop_{level}K_column.csv"
        columns = _read_columns(path)
        return _interp(columns["time_s"], [100.0 * (1.0 - m) for m in columns["m_over_m0"]], query)
    columns = _read_columns(REF_ROOT / f"{level}K" / source / "mass_yields.csv")
    m0 = columns["m_total_kg"][0]
    conversion = [
        100.0 * (1.0 - (wood + char1 + char) / m0)
        for wood, char1, char in zip(columns["m_wood_kg"], columns["m_char1_kg"], columns["m_char_kg"])
    ]
    return _interp(columns["time_s"], conversion, query)


def _arm_sampling(arm: str, level: int = PROP_T_INT) -> Path | None:
    path = FIG_ROOT / ARM_DIRS[arm] / "summary.json"
    if not path.is_file():
        return None
    legs = json.loads(path.read_text(encoding="utf-8")).get("legs", {})
    leg = legs.get(str(level))
    if leg is None:
        return None
    return ROOT / leg["sampling_dir"]


def _arm_series(arm: str, filename: str, query: float, level: int = PROP_T_INT) -> float | None:
    sampling = _arm_sampling(arm, level)
    if sampling is None or not (sampling / filename).is_file():
        return None
    columns = _read_columns(sampling / filename)
    return _interp(columns["t"], _first_value_column(columns), query)


# --------------------------------------------------------------------------- new scan sections


def solid_props_table(t: int, arm_rows: dict[str, dict[tuple[int, str], float | None] | None]) -> str:
    """Table 5b: the two 736 K baselines differ in the solid property set (devlog e--1)."""
    quantities = (
        ("T_center_peak_K", "Tc 峰 [K]", 1),
        ("T_center_peak_t_s", "t(Tc 峰) [s]", 0),
        ("T_surface_peak_K", "Ts 峰 [K]", 1),
        ("T_surface_peak_t_s", "t(Ts 峰) [s]", 0),
        ("conversion_end_pct", "X 末 [%]", 2),
        ("conversion_at_200s", "X@200 s [%]", 2),
        ("char_frac_end", "char_frac 末", 4),
    )
    lines = [
        f"| {t} K 基线腿 | 固相物性集 | " + " | ".join(label for _, label, _ in quantities) + " |",
        "| --- | --- | " + " | ".join("---" for _ in quantities) + " |",
    ]
    values: dict[str, dict[str, float | None]] = {}
    for arm in ("baseline", "baseline_archive"):
        rows = arm_rows.get(arm) or {}
        values[arm] = {quantity: rows.get((t, quantity)) for quantity, _, _ in quantities}
        cells = [
            _nm(values[arm][quantity], digits) for quantity, _, digits in quantities
        ]
        lines.append(f"| {ARM_LABEL[arm]} | {SOLID_SETS[arm][0]} | " + " | ".join(cells) + " |")
    if all(values["baseline"][q] is not None and values["baseline_archive"][q] is not None
           for q, _, _ in quantities):
        delta_cells = []
        for quantity, _, digits in quantities:
            delta = values["baseline"][quantity] - values["baseline_archive"][quantity]  # type: ignore[operator]
            delta_cells.append(f"{delta:+.{digits}f}")
        lines.append("| 差（当前 − 历史归档） | 固相比热差 1800/2400 = 0.75 | " + " | ".join(delta_cells) + " |")
    lines += [
        "",
        "根因与自证：`docs/devlog/2026-10/2026-10-20.md` e-2026-10-20-1（120 s 升温斜率比 0.734 与 "
        "cp 比 0.75 在 2 % 内吻合）；勘误后的扫描报告 `tests/docs/experiments/"
        "ax_T736_transfer_visc_sweep_2026-10-19.md` §3.0。**本报告其余各表的「基线」一律指 "
        f"h2_mu1（`{SOLID_SETS['baseline'][1]}`），不再引用归档腿**。",
    ]
    return "\n".join(lines)


def early_conversion_table(t: int, arm_rows: dict[str, dict[tuple[int, str], float | None] | None]) -> str:
    """Table 7: early conversion X@200/300 s, the largest mismatch of the whole scan."""
    columns = (
        ("实验", lambda q: _ref_conversion("exp_mass", t, q)),
        ("OF ofax", lambda q: _ref_conversion("ofax", t, q)),
        ("OF of3d", lambda q: _ref_conversion("of3d", t, q)),
        ("基线 h2_mu1", lambda q: (arm_rows.get("baseline") or {}).get((t, f"conversion_at_{int(q)}s"))),
        ("历史归档", lambda q: (arm_rows.get("baseline_archive") or {}).get((t, f"conversion_at_{int(q)}s"))),
        ("臂 A oflatt", lambda q: (arm_rows.get("oflatt") or {}).get((t, f"conversion_at_{int(q)}s"))),
        ("臂 B ofeucken", lambda q: (arm_rows.get("ofeucken") or {}).get((t, f"conversion_at_{int(q)}s"))),
    )
    lines = [
        f"| {t} K 转化率 X [%] | " + " | ".join(label for label, _ in columns) + " |",
        "| --- | " + " | ".join("---" for _ in columns) + " |",
    ]
    for query in (200.0, 300.0):
        cells = []
        for _, get in columns:
            value = get(query)
            cells.append("-" if value is None else f"{value:.2f}")
        lines.append(f"| t = {query:.0f} s | " + " | ".join(cells) + " |")
    def ratios(query: float) -> str:
        experiment = _ref_conversion("exp_mass", t, query)
        parts = []
        for label, get in columns[1:]:
            value = get(query)
            if value is not None and experiment:
                parts.append(f"{label} {value / experiment:.2f}×")
        return "；".join(parts)

    lines += [
        "",
        f"对实验的倍数（t = 200 s）：{ratios(200.0)}。",
        f"对实验的倍数（t = 300 s）：{ratios(300.0)}。",
        "",
        "数据源：实验 `data/reference/park_macro_tga/{T}K/experiment/massdrop_{T}K_column.csv`（X = 1 − m/m0），"
        "OF `data/reference/park_macro_tga/{T}K/{ofax,of3d}/mass_yields.csv`（X = 1 − (wood+intermediate+char)/m0），"
        "LBM = 各腿 `metrics.csv` 的 `conversion_at_200s/300s` 行（由 `compare_park_macro_tga_scan.py` 从 "
        "`*_S_global_integral.csv` 积分重算）。",
    ]
    return "\n".join(lines)


def radial_table(t: int) -> str:
    """Table 8: solid radial temperature profile (centre / r=6.25 mm / r=12.2 mm)."""
    of = _read_columns(REF_ROOT / f"{t}K" / "ofax" / "temperature_probes_1s.csv")
    blocks = [
        (
            "OF ofax",
            of["time_s"],
            of["Ts_solid_center_K"],
            of["Ts_solid_mid_K"],
            of["Ts_solid_surface_K"],
        ),
        ("基线 h2_mu1", *_lbm_profile("baseline")),
        ("臂 A oflatt", *_lbm_profile("oflatt")),
    ]
    lines = [
        f"| {t} K 固相温度 [K] | OF ofax 中心 | OF r=6.25 mm | OF r=12.2 mm | "
        "基线 中心 | 基线 r=6.25 mm | 基线 r=12.2 mm | 臂 A 中心 | 臂 A r=6.25 mm | 臂 A r=12.2 mm |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for query in (100.0, 150.0, 200.0, 250.0, 300.0):
        cells: list[str] = []
        for _, time, center, mid, surface in blocks:
            cells += [
                _nm(_interp(time, center, query), 1),
                _nm(_interp(time, mid, query), 1),
                _nm(_interp(time, surface, query), 1),
            ]
        lines.append(f"| t = {query:.0f} s | " + " | ".join(cells) + " |")
    lines += [
        "",
        "数据源：OF `data/reference/park_macro_tga/{T}K/ofax/temperature_probes_1s.csv` 的 "
        "`Ts_solid_center_K / Ts_solid_mid_K / Ts_solid_surface_K`；LBM 各腿 `sampling/TS_center_point.csv`、"
        "`TS_ofm_point.csv`、`TS_ofs_point.csv`（`TS_ofm` = r=6.25 mm、`TS_ofs` = r=12.20 mm，赤道 z=0.15，"
        "见 `benchmarks/park3_ax/ax_T736_park3.yaml` sampling 段注释）。OF 探针在平台起点前均有效"
        "（736 K 起点 384 s，见 task-2 报告 §3.1），因此 100–300 s 的读数不受填充尾影响。",
    ]
    return "\n".join(lines)


def _lbm_profile(arm: str) -> tuple[list[float], list[float], list[float], list[float]]:
    """(time, centre, r=6.25 mm, r=12.2 mm) series of one arm; empty lists when the leg is missing."""
    sampling = _arm_sampling(arm)
    if sampling is None:
        return ([], [], [], [])
    center: list[float] = []
    mid: list[float] = []
    surface: list[float] = []
    time: list[float] = []
    for filename, target in (
        ("TS_center_point.csv", center),
        ("TS_ofm_point.csv", mid),
        ("TS_ofs_point.csv", surface),
    ):
        columns = _read_columns(sampling / filename)
        time = columns["t"]
        target.extend(_first_value_column(columns))
    return (time, center, mid, surface)


# --------------------------------------------------------------------------- control legs


def controls_table(
    arm_rows: dict[str, dict[tuple[int, str], float | None] | None],
    refs: dict[tuple[int, str, str], float | None],
    t: int,
) -> str:
    """Attribution controls for the 736 K peak shift (sensitivity only, see report section 6.5)."""
    columns = (
        ("conversion_end_pct", "X 末 [%]", 2),
        ("char_frac_end", "char_frac 末", 4),
        ("te_Ys_050", "te_Ys_050 [s]", 1),
        ("T_center_peak_K", "Tc 峰 [K]", 1),
        ("T_center_peak_t_s", "t(Tc 峰) [s]", 0),
        ("T_surface_peak_K", "Ts 峰 [K]", 1),
        ("T_surface_peak_t_s", "t(Ts 峰) [s]", 0),
    )
    lines = [
        "| 腿 | " + " | ".join(label for _, label, _ in columns) + " | 数据到 [s] |",
        "| --- | " + " | ".join("---" for _ in columns) + " | --- |",
    ]

    def row(label: str, rows: dict[tuple[int, str], float | None] | None, t_end: float | None) -> str:
        cells = []
        for quantity, _, digits in columns:
            value = rows.get((t, quantity)) if rows else None
            cells.append("-" if value is None else f"{value:.{digits}f}")
        cells.append("-" if t_end is None else f"{t_end:.0f}")
        return f"| {label} | " + " | ".join(cells) + " |"

    for label, ofax_key in (("OF ofax（参考）", "ofax"), ("OF of3d（参考）", "of3d")):
        lines.append(row(label, {(t, q): refs.get((t, ofax_key, q)) for q, _, _ in columns}, None))
    lines.append(row("实验（宏观 TGA 失重）", {(t, q): refs.get((t, "exp_mass", q)) for q, _, _ in columns}, None))
    lines.append(
        row(
            "Fig.3 中心温度（数字化）",
            {(t, q): refs.get((t, "fig3_center", q)) for q, _, _ in columns},
            None,
        )
    )
    lines.append(row("基线 h2_mu1（当前配置固相）", arm_rows.get("baseline"), None))
    lines.append(row("历史归档 v1（旧固相 2400/1500/1500）", arm_rows.get("baseline_archive"), None))
    lines.append(
        row(
            "臂 A oflatt（κ 多项式 + cp 多项式 + OF μ）",
            arm_rows.get("oflatt"),
            load_t_end("oflatt").get(t),
        )
    )
    for tag, label, folder in CONTROL_LEGS:
        lines.append(row(f"{tag} {label}", load_metrics(folder / "metrics.csv"), load_t_end(folder).get(t)))
    for tag, label, reason in CONTROL_NOT_RUN:
        lines.append(f"| {tag} {label} | " + " | ".join("-" for _ in columns) + f" | {reason} |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print the three-arm scan report tables (markdown).")
    parser.add_argument("--reference", type=Path, default=REF_CSV)
    parser.add_argument("--temperature", type=int, default=736, help="temperature for the delta table")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "tests" / "docs" / "experiments" / "data" / "park_macro_tga_ofprops_scan_tables.md",
        help="markdown output path (written as UTF-8; the GBK console is never used for physics text)",
    )
    args = parser.parse_args(argv)

    ref_table = load_reference(args.reference)
    arm_rows = {arm: load_arm(arm) for arm in ARM_ORDER}
    arm_rows["baseline_archive"] = load_arm("baseline_archive")
    missing = [arm for arm in ARM_ORDER if arm_rows[arm] is None]

    blocks = [
        "## 表 1 三臂物性对照（736 K，对 OF 的比值）",
        "",
        property_table(),
        "",
        "## 表 2 参考侧：转化率与炭收率",
        "",
        reference_mass_table(ref_table),
        "",
        "## 表 3 参考侧：中心/表面温度峰与峰时",
        "",
        reference_temp_table(ref_table),
        "",
        "## 表 4 LBM 各臂读数",
        "",
    ]
    for arm in ARM_TABLE_ORDER:
        blocks += [arm_table(arm, arm_rows[arm], ref_table), ""]
    blocks += [
        f"## 表 5 {args.temperature} K 三方差值",
        "",
        delta_table(arm_rows, args.temperature),
        "",
        f"## 表 5b {args.temperature} K 基线固相物性集对照（当前配置 vs 历史归档）",
        "",
        solid_props_table(args.temperature, arm_rows),
        "",
        f"## 表 7 早期转化率（{args.temperature} K，X@200/300 s）",
        "",
        early_conversion_table(args.temperature, arm_rows),
        "",
        f"## 表 8 径向固相温度剖面（{args.temperature} K）",
        "",
        radial_table(args.temperature),
        "",
        f"## 表 6 归因控制腿（{args.temperature} K，敏感性实验）",
        "",
        controls_table(arm_rows, ref_table, args.temperature),
        "",
    ]
    text = "\n".join(blocks)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {len(text.splitlines())} lines to {args.out}")
    print(f"missing arms: {', '.join(missing) if missing else 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
