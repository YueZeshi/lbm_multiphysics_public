"""Probe: LBM2D darcy-high x chemistry compatibility (2026-11-29).

Role:
    Reproduces the compatibility matrix behind
    ``tests/docs/experiments/lbm2d_darcy_high_chemistry_compat_2026-11-29.md``.
    Every leg is the shipped 2D gasifier case (``configs/studies/
    biomass_gasifier_2d.yaml``) with ONE text edit: the porous model spelling on
    one of its two config paths, the Darcy coefficient, the chemistry switch, or
    the run length. The full matrix is generated here, so each row of the report
    can be refuted by re-running this command.

Callers:
    Human/agent evidence runs. Not imported by src/ or tests/.

What the legs establish
-----------------------
1. ``solid-darcy-high``  ``initialCondition.solid.<zone>.porousModel``:
   refused by ``app._load_poro_solid`` -- AFTER chemistry and geometry load,
   BEFORE the first step. Chemistry presence is irrelevant to the refusal.
2. ``porous-darcy-high``  ``porousMedia.model``: refused by
   ``config._config_loader.load_porous_config`` -- BEFORE chemistry loads.
3. ``explicit-2.5e6``: the compatible lane (chemistry + explicit Darcy,
   beta = 0.0075) runs 200 steps finite.
4. ``explicit-beta1``: darcy = 3.33e8 puts eps*beta at the explicit-stability
   edge (m = 1 - beta = 0).
5. ``explicit-6e10``: the ax/3D production coefficient on the 2D explicit lane
   (beta = 180): the drag advisory fires and the chemistry run reaches an
   absurd Tmax while still exiting 0.
6/7. controls: the same 10-step windows with chemistry off (6) and with the
   production coefficient (7), to show which ingredient drives leg 5.

Exit codes: 0 = matrix produced (individual legs may refuse by design),
2 = the script could not read its base config or produced no rows.

Usage::

    .venv\\Scripts\\python.exe scripts/experiments/lbm2d_darcy_high_chem_compat_probe.py
    ... --out _tmp/compat.md          # also write the markdown table
    ... --only solid-darcy-high       # repeat one leg
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
BASE = ROOT / "configs" / "studies" / "biomass_gasifier_2d.yaml"

# scripts/ is not a package on sys.path when this file runs as a script
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from workspace_tmp import scratch_dir  # noqa: E402  (no 0o700 dirs)

PROGRESS_RE = re.compile(r"__LBM_PROGRESS__ (\{.*\})")
BETA_UPPER_RE = re.compile(r"upper-bound drag rate beta = nu_lu\*dc_lu ~= ([0-9.e+-]+)")
BETA_KERNEL_RE = re.compile(
    r"porous drag exceeds the explicit-stability edge.*?beta = eps\*nu_lu\*coefDarcy_lu = ([0-9.e+-]+)"
)

# name, solid.porousModel, darcy [m^-2], chemistry, endTime [s], porousMedia model
LEGS = [
    ("solid-darcy-high", "darcy-high", "2.5e6", True, "0.0", None),
    ("porous-darcy-high", "darcy", "2.5e6", True, "0.0", "darcy-high"),
    ("explicit-2.5e6", "darcy", "2.5e6", True, "0.1", None),
    ("explicit-beta1", "darcy", "3.33e8", True, "0.02", None),
    ("explicit-6e10", "darcy", "6e10", True, "0.005", None),
    ("control-nochem-6e10", "darcy", "6e10", False, "0.005", None),
    ("control-chem-2.5e6-10st", "darcy", "2.5e6", True, "0.005", None),
]


def _surgery(text: str, old: str, new: str) -> str:
    """Single-occurrence text replacement that fails loudly when the anchor moved."""
    if text.count(old) != 1:
        raise SystemExit(
            f"[probe] anchor {old!r} occurs {text.count(old)}x in {BASE.name}; "
            "the base config moved -- update this probe (never guess)"
        )
    return text.replace(old, new)


def _make_config(scratch: pathlib.Path, name, porous_model, darcy, chemistry, end_time, pm_model):
    text = BASE.read_text(encoding="utf-8")
    text = _surgery(text, "      porousModel: darcy\n",
                    f"      porousModel: {porous_model}\n")
    text = _surgery(text, "      darcy: 2.5e6\n", f"      darcy: {darcy}\n")
    text = _surgery(text, "  endTime   : 60.0", f"  endTime   : {end_time}")
    text = _surgery(text, "  chemistry    : true\n",
                    f"  chemistry    : {'true' if chemistry else 'false'}\n")
    # no field output, no checkpoint, one final progress line
    text = _surgery(text, "    interval: 20.0\n", "    interval: 1e9\n")
    text = _surgery(text, "    clear: true\n", "    clear: false\n")
    text = _surgery(text, "    interval: 20\n", "    interval: 1e9\n")
    text = _surgery(text, "  interval: 2.0\n", "  interval: 1e9\n")
    if pm_model is not None:
        text += f"\nporousMedia:\n  model: {pm_model}\n  darcy: 1.0\n"
    path = scratch / f"{name}.yaml"
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def _run(cfg: pathlib.Path) -> dict:
    proc = subprocess.run(
        [sys.executable, "-m", "cli", "-c", str(cfg), "--skip-preflight"],
        cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
        errors="replace",
    )
    out = proc.stdout + "\n" + proc.stderr
    progress = None
    matches = PROGRESS_RE.findall(out)
    if matches:
        progress = json.loads(matches[-1])
    vb = BETA_UPPER_RE.search(out)
    vk = BETA_KERNEL_RE.search(out)
    value_error = None
    for line in out.splitlines():
        if line.startswith("ValueError:"):
            value_error = line
    return {
        "rc": proc.returncode,
        "vmax": (progress or {}).get("vmax"),
        "tmax": (progress or {}).get("tmax"),
        "step": (progress or {}).get("step"),
        "beta_upper": float(vb.group(1)) if vb else None,
        "beta_kernel": float(vk.group(1)) if vk else None,
        "value_error": value_error,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=str, default=None, help="markdown file to write")
    ap.add_argument("--only", type=str, default=None, help="run one leg by name")
    args = ap.parse_args()
    if not BASE.exists():
        print(f"[probe] missing base config {BASE}", file=sys.stderr)
        return 2

    scratch = scratch_dir("dh2d-compat")
    rows = []
    for name, pm, darcy, chem, end_t, pm_model in LEGS:
        if args.only and args.only != name:
            continue
        cfg = _make_config(scratch, name, pm, darcy, chem, end_t, pm_model)
        print(f"[probe] {name}: {darcy} m^-2 chemistry={chem} t_end={end_t} ...",
              flush=True)
        rows.append((name, _run(cfg)))
    if not rows:
        print("[probe] no leg ran (--only matched nothing)", file=sys.stderr)
        return 2

    def _fmt(v, spec="{:.4g}"):
        return "--" if v is None else spec.format(v)

    lines = [
        "| leg | rc | beta_upper | beta_kernel | steps | vmax | tmax [K] | refusal / note |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, r in rows:
        note = ""
        if r["value_error"]:
            note = r["value_error"].replace("|", "/")
        elif r["beta_kernel"] is not None:
            note = f"advisory fires (beta_kernel={r['beta_kernel']:.4g})"
        lines.append(
            f"| {name} | {r['rc']} | {_fmt(r['beta_upper'])} | "
            f"{_fmt(r['beta_kernel'])} | {_fmt(r['step'], '{:.0f}')} | "
            f"{_fmt(r['vmax'])} | {_fmt(r['tmax'])} | {note} |"
        )
    table = "\n".join(lines)
    print("\n" + table)
    print("\nscratch configs: " + str(scratch))
    if args.out:
        out = pathlib.Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(table + "\n", encoding="utf-8", newline="\n")
        print(f"[probe] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
