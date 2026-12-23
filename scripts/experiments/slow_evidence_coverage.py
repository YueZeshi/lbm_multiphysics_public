"""Role: prove the authoritative slow-lane evidence covers the latest kernel edit.

Callers: tests/misc/test_slow_evidence_coverage.py (no GPU, pure git + JSON).

R65 requires that a kernel-adjacent change be re-verified on the slow lane. The
consolidated fast-gate evidence carries a ``slow_lane_spot_check`` pointer; the
authoritative slow run is ``slow_gate_r65_reverification_2026-12-06.json``. This
module resolves the newest evidence tree for the slow lane and asserts that the
last commit touching kernel source (``src/LBM``) is an ancestor of that tree.
If a kernel edit lands without a subsequent slow run, coverage breaks (red).
No Taichi import, no CUDA context.
"""

import json
import pathlib
import re
import subprocess

REPO = pathlib.Path(__file__).resolve().parents[2]
CONSOLIDATED = REPO / "tests/docs/experiments/session_kernel_gates_consolidated_2026-12-06.json"
SLOW_EVIDENCE = REPO / "tests/docs/experiments/slow_gate_r65_reverification_2026-12-06.json"


def git(*args):
    r = subprocess.run(["git", *args], cwd=str(REPO), capture_output=True,
                       text=True, encoding="utf-8")
    if r.returncode != 0:
        raise RuntimeError(f"git {args} failed: {r.stderr.strip()}")
    return r.stdout.strip()


def short_sha(ref):
    return git("rev-parse", "--short", ref)


def is_ancestor(older, newer):
    r = subprocess.run(["git", "merge-base", "--is-ancestor", older, newer],
                       cwd=str(REPO))
    return r.returncode == 0


def tree_commit(text):
    """Extract the first 7+ hex sha from an evidence ``tree`` string."""
    m = re.search(r"\b([0-9a-f]{7,40})\b", text)
    return m.group(1) if m else None


def last_kernel_commit():
    return git("log", "-1", "--format=%H", "--", "src/LBM").split()[0]


def check():
    consolidated = json.loads(CONSOLIDATED.read_text(encoding="utf-8"))
    slow = json.loads(SLOW_EVIDENCE.read_text(encoding="utf-8"))

    # The consolidated pointer must name the authoritative slow evidence file.
    pointer = consolidated.get("slow_lane_spot_check", {}).get("evidence", "")
    points_to_slow = pointer.endswith(SLOW_EVIDENCE.name)

    slow_tree = tree_commit(slow.get("tree", ""))
    if not slow_tree:
        raise RuntimeError("NO TEETH: slow evidence tree is not parseable")

    last_kernel = last_kernel_commit()
    covers = is_ancestor(last_kernel, slow_tree)

    return {
        "pointer": pointer,
        "points_to_slow_evidence": points_to_slow,
        "slow_tree": slow_tree,
        "last_kernel_commit": short_sha(last_kernel),
        "covers_last_kernel": covers,
        "slow_verdict": slow.get("verdict", ""),
        "slow_modules": len(slow.get("modules", [])),
        "covered": bool(points_to_slow and covers),
    }


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
