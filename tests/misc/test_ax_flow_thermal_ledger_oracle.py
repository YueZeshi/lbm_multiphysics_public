"""Resident gate for the ax flow/thermal correctness oracle.

The oracle itself is `scripts/experiments/ax_flow_thermal_ledger_oracle.py`
(pure numpy, zero JIT, zero field allocation).  This test only runs it as a
subprocess and asserts the exit code, so the algebra cannot silently rot: the
doc `` cites its
numbers, and a green citation whose instrument no longer reproduces is the
exact failure mode this repo keeps paying for.
"""

import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ORACLE = os.path.join(REPO, "scripts", "experiments", "ax_flow_thermal_ledger_oracle.py")


def test_oracle_script_exists():
    assert os.path.isfile(ORACLE), (
        f"{ORACLE} missing -- the derivation cites its numbers; without it the "
        f"document is quoting a machine that no longer exists"
    )


def test_oracle_is_green():
    proc = subprocess.run(
        [sys.executable, ORACLE],
        cwd=REPO,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.returncode == 0, "the flow/thermal ledger oracle is RED:\n" + proc.stdout[-4000:]
    assert "ORACLE GREEN" in proc.stdout


def test_oracle_proves_it_read_something():
    """A green verdict must carry its denominator (the standing repo rule)."""
    proc = subprocess.run(
        [sys.executable, ORACLE],
        cwd=REPO,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.stdout.count("[PASS]") >= 5, (
        "the oracle reported green without proving it evaluated the identities; "
        "count the PASS lines, they are the instrument's liveness"
    )


def test_oracle_has_teeth():
    """Break one exact identity and the oracle must go red.

    Without this the oracle could be a printer.  The mutation is textual and
    local to a temporary copy, so the shipped script is never touched.
    """
    with open(ORACLE, encoding="utf-8") as fh:
        text = fh.read()
    mutated = text.replace(
        "W9 = np.array([4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9,",
        "W9 = np.array([4 / 9, 1 / 9, 1 / 9, 1 / 9, 2 / 9,",
    )
    assert mutated != text, "mutation did not apply -- the teeth test is decorative"

    base = os.path.join(REPO, "_tmp", "pytest-oracle")
    os.makedirs(base, exist_ok=True)
    path = os.path.join(base, "mutated_oracle.py")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(mutated)
    proc = subprocess.run(
        [sys.executable, path],
        cwd=REPO,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.returncode == 1, (
        "breaking sum(e_x w9) did not turn the oracle red -- it has no teeth"
    )
