"""Gate: the step-perf probe's liveness seed must stay finite under wall BC.

The probe seeds a nonzero velocity before timing so the R70 liveness gate
(``finite and peak_u>0``) can fire. The original linear seed injected nonzero
wall-normal velocity into NEE wall rows; over the 50+3x200 steps a repeat probe
runs it diverged to NaN, so a ``--bc nee-box`` A/B failed liveness even on an
idle GPU. This gate runs the real probe on CPU with the wall BC mode and
asserts a finite, nonzero liveness field. No GPU / no CUDA context (R67/R70).
"""

import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PY = REPO / ".venv" / "Scripts" / "python.exe"
PROBE = REPO / "scripts" / "bench" / "lbm_step_perf_probe.py"


def _run(bc, tmp_path, steps=120, warmup=10, repeats=1):
    out = tmp_path / f"live_{bc}.json"
    cmd = [str(PY), str(PROBE), "--format", "2d", "--arch", "cpu",
           "--nx", "64", "--ny", "32", "--streaming", "ab", "--bc", bc,
           "--steps", str(steps), "--warmup", str(warmup),
           "--repeats", str(repeats), "--seed-gradient", "--out", str(out)]
    r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=600)
    assert r.returncode == 0, (r.stdout + r.stderr)[-800:]
    return json.loads(out.read_text(encoding="utf-8"))


def test_nee_box_seed_stays_finite(tmp_path):
    """nee-box (x periodic, y NEE wall) must give a finite, nonzero field."""
    j = _run("nee-box", tmp_path)
    live = j["liveness"]
    assert live["finite"] is True, f"nee-box seed diverged: {live}"
    assert live["peak_u"] > 0.0, f"seed produced no live gradient: {live}"


def test_periodic_seed_still_live(tmp_path):
    """The wall-compatible seed must not break the periodic liveness case."""
    j = _run("periodic", tmp_path)
    live = j["liveness"]
    assert live["finite"] is True and live["peak_u"] > 0.0, live


def test_seed_kernel_has_no_wall_normal_injection():
    """Static backstop: the seed must not write a (j+1)/ny wall-normal v_y."""
    src = PROBE.read_text(encoding="utf-8")
    assert "v[i, j, 0][1] = 0.005 * (j + 1) / nyi" not in src, (
        "linear wall-normal seed would diverge under NEE wall BC")
    assert "v[i, j, 0][1] = 0.0" in src, "wall-normal component must be zeroed"
