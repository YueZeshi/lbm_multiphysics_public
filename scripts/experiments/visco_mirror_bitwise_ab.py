"""Bitwise A/B for the 3D SLBM visco host-mirror (before vs after tree).

Role:
    Run `visco_mirror_probe.py` twice — once with the before-ref's src extracted
    via `git archive`, once with the current tree src — and compare rho/v field
    bytes. A pure `build_report` refuses empty/missing arms so a vacuous pass is
    impossible.

Callers:
    tests/misc/test_visco_mirror_bitwise_ab.py (gate + teeth), manual audits.
"""
import argparse
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PROBE = REPO / "scripts/experiments/visco_mirror_probe.py"
PY = REPO / ".venv/Scripts/python.exe" if (REPO / ".venv/Scripts/python.exe").exists() \
    else REPO / ".venv/bin/python"
DEFAULT_BEFORE = "56e6b35da"  # parent commit of the visco host-mirror change

FIELDS = ("rho", "v")


def extract_src(ref, scratch: Path) -> Path:
    dest = scratch / "src"
    dest.mkdir(parents=True, exist_ok=True)
    # git archive outputs a tar with a top-level src/ dir; extract into scratch.
    with tempfile.NamedTemporaryFile(suffix=".tar", delete=False) as tf:
        tar_path = tf.name
    try:
        with open(tar_path, "wb") as fh:
            subprocess.run(["git", "-C", str(REPO), "archive", ref, "src"],
                           stdout=fh, check=True)
        with tarfile.open(tar_path) as tar:
            try:
                tar.extractall(scratch, filter="data")
            except TypeError:  # Python < 3.12 has no filter kwarg
                tar.extractall(scratch)
    finally:
        os.unlink(tar_path)
    src = scratch / "src"
    assert (src / "LBM/__init__.py").exists(), "git archive produced no src/LBM"
    return src


def run_probe(src: Path, out: Path) -> dict:
    env = dict(os.environ)
    env["LBM_PROBE_SRC"] = str(src)
    env["PYTHONIOENCODING"] = "utf-8"
    env["OMP_NUM_THREADS"] = "1"
    env["TI_CPU_MULTI_THREAD"] = "0"
    subprocess.run([str(PY), str(PROBE), "--out", str(out)],
                   check=True, env=env, cwd=str(REPO),
                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return json.loads(out.read_text(encoding="utf-8"))


def build_report(before: dict, after: dict, before_ref: str) -> dict:
    per_field = {}
    all_bitwise = True
    for fld in FIELDS:
        a = before.get(fld)
        b = after.get(fld)
        if a is None or b is None:
            return {"verdict": "NO", "reason": f"missing field {fld}"}
        eq = a == b  # JSON floats: exact equality = bitwise for these values

        def flat(x):
            if isinstance(x, list):
                out = []
                for it in x:
                    out.extend(flat(it))
                return out
            return [x]

        fa, fb = flat(a), flat(b)
        max_diff = max((abs(x - y) for x, y in zip(fa, fb)), default=0.0)
        per_field[fld] = {"bitwise_equal": eq, "max_abs_diff": max_diff}
        all_bitwise = all_bitwise and eq
    liveness = (before.get("nu_used_lu") and after.get("nu_used_lu")
                and before["nu_requested_lu"] == after["nu_requested_lu"])
    return {
        "verdict": "BITWISE_IDENTICAL" if (all_bitwise and liveness) else "NO",
        "before_ref": before_ref,
        "fields": per_field,
        "nu_used_before": before.get("nu_used_lu"),
        "nu_used_after": after.get("nu_used_lu"),
        "liveness": bool(liveness),
        "note": "rho/v bitwise equal between before/after tree; constant-viscosity "
                "SLBM probe with a real (nonzero) gradient seed; no GPU timing.",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", default=DEFAULT_BEFORE)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-arms", action="store_true")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="visco_mirror_ab_") as td:
        scratch = Path(td)
        before_src = extract_src(args.before, scratch)
        b_out = scratch / "before.json"
        a_out = scratch / "after.json"
        before = run_probe(before_src, b_out)
        after = run_probe(REPO / "src", a_out)
        report = build_report(before, after, args.before)
        if args.keep_arms:
            (Path(args.out).parent / "visco_before_arm.json").write_text(
                json.dumps(before), encoding="utf-8")
            (Path(args.out).parent / "visco_after_arm.json").write_text(
                json.dumps(after), encoding="utf-8")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["verdict"] == "BITWISE_IDENTICAL" else 1


if __name__ == "__main__":
    sys.exit(main())
