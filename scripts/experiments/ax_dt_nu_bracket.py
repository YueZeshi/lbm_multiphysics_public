"""Bracket the axis x inlet-corner instability in nu_lu, one arm per process.

Role: judgement instrument (bracket a stability threshold on a real leg).
Callers: run by hand; the readings are transcribed into
````.

Why this exists as a script and not as a shell loop ( measured):
the published table of this bracket was first transcribed by eye from four
separate logs, and three of its four rows were wrong -- nu_lu 0.030/0.050/0.075
were written as GROWTH at steps 1363/226/420 while the logs say ``CLEAN through
1500 steps``.  The misread flipped the section's conclusion ("nu_lu is not the
control variable") and thereby destroyed the grid window that TDW acceptance
needs.  So the arithmetic lives here: the instrument parses the verdict lines,
sorts by nu_lu, and REFUSES to print a threshold unless the failures sit below
the clean arms.  A non-monotone bracket is a loud ``NON-MONOTONE`` + exit 1,
never a table someone can misread again.

Fixed knobs: DT = 1e-3, DX = 1e-3 (so dt/dx^2 = 1e3 for every arm) and the only
variable is ``flowProperties.viscosity.value``, which the child probe rewrites.
nu_phys = nu_lu * dx^2 / dt.  Keeping dt/dx^2 fixed is what makes the reading a
statement about nu_lu rather than about the time step -- the two are confounded
along the ``vary DT at fixed nu_phys`` ray, and the earlier DT arms (1.25e-3,
1.2e-3) move both at once.

The ``--steps`` axis is a second, independent question: a clean arm only means
"no failure inside its own budget".  Arms that share a nu_lu but not a budget
are reported as a window check, and a verdict that changes with the budget is
printed as such instead of being averaged away.

Usage:

    .venv/Scripts/python.exe scripts/experiments/ax_dt_nu_bracket.py
    .venv/Scripts/python.exe scripts/experiments/ax_dt_nu_bracket.py \
        --arms 0.0225:1500,0.030:6000
    .venv/Scripts/python.exe scripts/experiments/ax_dt_nu_bracket.py --dry-run
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from os import environ
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROBE = ROOT / "scripts" / "experiments" / "ax_dt_blowup_probe.py"
CASE = ROOT / "scripts" / "experiments" / "cases" / "t879_dt1e3_cur.yaml"
LOG_DIR = ROOT / "_tmp" / "nu_bracket"

DT = 1e-3
DX = 1e-3

# (nu_lu, steps).  The 0.015 anchor is already measured (FAILED at step 407); it
# is re-run here so a single command reproduces the whole published bracket.
DEFAULT_ARMS = [
    (0.015, 1500),
    (0.01875, 1500),
    (0.0225, 1500),
    (0.02625, 1500),
    (0.030, 1500),
    (0.0225, 6000),
    (0.030, 6000),
    (0.075, 6000),
]

FAILED_RE = re.compile(r"FAILED at step (\d+) \(t = ([0-9.eE+-]+) s\)")
CLEAN_RE = re.compile(r"CLEAN through (\d+) steps")
NURE_RE = re.compile(r"nu_lu=([0-9.]+)\s+omega=1/\(3nu\+0\.5\)=([0-9.]+)")


def run_arm(nu_lu: float, steps: int, *, cfg: Path, tag: str) -> dict:
    """One child process per arm (Taichi: never two solvers in one process)."""
    nu_phys = nu_lu * DX**2 / DT
    cmd = [
        sys.executable, "-u", str(PROBE),
        "--config", str(cfg),
        "--dt", f"{DT:g}",
        "--dx", f"{DX:g}",
        "--viscosity", repr(nu_phys),
        "--steps", str(steps),
        "--every", "150",
        "--corner",
        "--tag", tag,
    ]
    proc = subprocess.run(
        cmd, cwd=str(ROOT), capture_output=True, text=True, check=False,
        encoding="utf-8", errors="replace",
        env=_child_env(),
    )
    out = proc.stdout + proc.stderr
    (LOG_DIR).mkdir(parents=True, exist_ok=True)
    (LOG_DIR / f"{tag}.log").write_text(out, encoding="utf-8")
    arm = {"nu_lu": nu_lu, "steps": steps, "tag": tag, "rc": proc.returncode,
           "nu_lu_read": None, "omega": None, "verdict": None,
           "fail_step": None, "fail_t": None}
    m = NURE_RE.search(out)
    if m:
        arm["nu_lu_read"] = float(m.group(1))
        arm["omega"] = float(m.group(2))
    fm = FAILED_RE.search(out)
    cm = CLEAN_RE.search(out)
    if fm:
        arm["verdict"] = "FAILED"
        arm["fail_step"] = int(fm.group(1))
        arm["fail_t"] = float(fm.group(2))
    elif cm:
        arm["verdict"] = "CLEAN"
        arm["fail_step"] = int(cm.group(1))
    else:
        arm["verdict"] = "NO-VERDICT"
    return arm


def _child_env() -> dict:
    e = dict(environ)
    e["PYTHONPATH"] = str(ROOT / "src")
    e["OMP_NUM_THREADS"] = "1"
    e["MKL_NUM_THREADS"] = "1"
    e["OPENBLAS_NUM_THREADS"] = "1"
    e["TI_CPU_MULTI_THREAD"] = "0"
    e["PYTHONIOENCODING"] = "utf-8"
    return e


def parse_arms(text: str) -> list[tuple[float, int]]:
    out = []
    for chunk in text.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        nu, _, steps = chunk.partition(":")
        out.append((float(nu), int(steps) if steps else 1500))
    return out


def bracket(arms: list[dict]) -> tuple[str, int]:
    """Group by budget, then require failures to sit BELOW clean arms in nu_lu."""
    budgets = sorted({a["steps"] for a in arms})
    lines: list[str] = []
    rc = 0
    for budget in budgets:
        group = sorted((a for a in arms if a["steps"] == budget),
                       key=lambda a: a["nu_lu"])
        failed = [a for a in group if a["verdict"] == "FAILED"]
        clean = [a for a in group if a["verdict"] == "CLEAN"]
        other = [a for a in group if a["verdict"] not in ("FAILED", "CLEAN")]
        if other:
            names = ", ".join(f"{a['nu_lu']}@{a['tag']}" for a in other)
            lines.append(f"  budget {budget}: NO-VERDICT arms ({names}) "
                         f"-> that arm produced no reading; it is NOT clean")
            rc = 1
            continue
        if not failed or not clean:
            # Written wrong in the first version ("all FAILED" when in fact no arm
            # failed), which is the same sin this instrument exists to prevent: a
            # label that says the opposite of the data.  Branch on what is missing.
            if not failed:
                lines.append(f"  budget {budget}: all CLEAN -- NO BRACKET, this "
                             f"budget needs a failed arm inside it")
            else:
                lines.append(f"  budget {budget}: all FAILED -- NO BRACKET, this "
                             f"budget needs a clean arm inside it")
            rc = 1
            continue
        nu_hi_fail = max(a["nu_lu"] for a in failed)
        nu_lo_clean = min(a["nu_lu"] for a in clean)
        above = [a for a in clean if a["nu_lu"] < nu_hi_fail]
        if above:
            lines.append(
                f"  budget {budget}: NON-MONOTONE -- clean at "
                f"{[a['nu_lu'] for a in above]} but failed at {nu_hi_fail}. "
                f"nu_lu is not the sole control variable; do not derive a grid "
                f"window from this group.")
            rc = 1
            continue
        lines.append(
            f"  budget {budget}: nu_min in ({nu_hi_fail}, {nu_lo_clean}] "
            f"-> dx_max = 0.1*cs*nu_phys/(u*nu_min) with nu_min = {nu_lo_clean:g}"
            f"  =>  {_dx_max(nu_lo_clean):.3f} mm")
    # window check: same nu_lu, different budgets
    by_nu: dict[float, list[dict]] = {}
    for a in arms:
        by_nu.setdefault(a["nu_lu"], []).append(a)
    for nu_lu, group in sorted(by_nu.items()):
        if len({a["steps"] for a in group}) < 2:
            continue
        verdicts = {a["verdict"] for a in group}
        head = (f"  window at nu_lu={nu_lu}: "
                + ", ".join(f"{a['steps']} steps -> {a['verdict']}"
                            for a in sorted(group, key=lambda x: x["steps"])))
        lines.append(head + ("  (window does not move the verdict)"
                             if len(verdicts) == 1 else
                             "  !! budget-dependent: the short window is NOT "
                             "evidence of stability"))
    return "\n".join(lines), rc


def _dx_max(nu_min: float, cs: float = 1.0 / (3.0 ** 0.5),
            nu_phys: float = 1.5e-5, u: float = 0.057) -> float:
    """Largest DX admitting both Ma <= 0.1 and nu_lu >= nu_min.

    nu_lu = nu_phys*dt/dx^2 >= nu_min  ->  dt >= nu_min*dx^2/nu_phys
    Ma = u*dt/(cs*dx) <= 0.1           ->  dt <= 0.1*cs*dx/u
    feasible iff dx <= 0.1*cs*nu_phys/(u*nu_min).
    """
    return 0.1 * cs * nu_phys / (u * nu_min) * 1e3  # mm


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arms", default=None,
                    help="comma list nu_lu:steps (default: the published bracket)")
    ap.add_argument("--config", default=str(CASE))
    ap.add_argument("--dry-run", action="store_true",
                    help="print the plan without launching children")
    args = ap.parse_args()

    arms_spec = DEFAULT_ARMS if not args.arms else parse_arms(args.arms)
    cfg = Path(args.config)
    if not cfg.is_file():
        print(f"[bracket] MISSING leg yaml {cfg} -- refusing to run (a bracket "
              f"against a config that does not exist has no reading)")
        return 2

    print(f"[bracket] cfg={cfg.name} DT={DT:g} DX={DX:g} dt/dx^2={DT / DX ** 2:.3e}")
    if args.dry_run:
        for nu_lu, steps in arms_spec:
            print(f"  arm nu_lu={nu_lu} steps={steps} nu_phys="
                  f"{nu_lu * DX ** 2 / DT:.6g}")
        return 0

    results = []
    for nu_lu, steps in arms_spec:
        tag = f"nu{nu_lu:g}_s{steps}"
        print(f"[bracket] === {tag} (nu_phys={nu_lu * DX ** 2 / DT:.6g}) ...",
              flush=True)
        arm = run_arm(nu_lu, steps, cfg=cfg, tag=tag)
        if arm["nu_lu_read"] is not None and abs(arm["nu_lu_read"] - nu_lu) > 1e-6:
            print(f"[bracket] !! {tag} requested nu_lu={nu_lu} but the child "
                  f"computed {arm['nu_lu_read']} -- the override did not land")
            return 2
        results.append(arm)
        print(f"[bracket]     {arm['verdict']} omega={arm['omega']} "
              f"fail_step={arm['fail_step']} log={LOG_DIR / (tag + '.log')}",
              flush=True)

    print("\n[bracket] nu_lu    omega    steps  verdict  fail_step  t_fail(s)")
    for a in sorted(results, key=lambda x: (x["steps"], x["nu_lu"])):
        print(f"[bracket] {a['nu_lu']:<8g} {a['omega']!s:<8} {a['steps']:<6} "
              f"{a['verdict']!s:<8} {a['fail_step']!s:<10} {a['fail_t']}")

    text, rc = bracket(results)
    print("\n[bracket] BRACKET:")
    print(text)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
