"""Role: audit that every landed GPU optimization has a PASS bitwise A/B gate and a targeted numeric gate.

Callers: human reviewers and the final GPU optimization report (run manually with .venv python).
The expected-file list is the teeth: missing files, missing PASS verdicts, or a gate without
an equal-hash two-arm comparison all fail loudly (R62). It does NOT measure GPU performance.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_EVIDENCE = REPO / "tests" / "docs" / "experiments"
EVIDENCE = DEFAULT_EVIDENCE

BITWISE = (
    "lbm2d_block_dim_bitwise_ab_20261204.json",
    "lbm_ax_block_dim_bitwise_ab_20261204.json",
    "lbm3d_slbm_block_dim_bitwise_ab_20261204.json",
    "lbm3d_ab_block_dim_bitwise_ab_20261204.json",
    "lbm3d_aa_block_dim_bitwise_ab_20261204.json",
    "lbm2d_step_sync_bitwise_ab_20261204.json",
    "lbm3d_slbm_step_sync_bitwise_ab_20261205.json",
    "lbm3d_ab_step_sync_bitwise_ab_20261205.json",
    "lbm3d_aa_step_sync_bitwise_ab_20261205.json",
)

NUMERIC = (
    "lbm2d_block_dim_test_evidence_2026-12-04.json",
    "block_dim_port_test_evidence_2026-12-04.json",
    "lbm2d_sync0_gate_evidence_2026-12-04.json",
    "lbm_ax_sync_removal_test_evidence_2026-12-04.json",
    "lbm3d_block_dim64_smoke_2026-12-04.json",
    "lbm3d_sync0_conservation_2026-12-05.json",
)

PASSED = re.compile(r"(\d+)\s+passed")


def _load(name: str) -> dict:
    path = EVIDENCE / name
    if not path.is_file():
        raise ValueError(f"missing evidence file: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{name}: expected a JSON object")
    return data


def audit_bitwise(name: str) -> tuple[int, str]:
    data = _load(name)
    if data.get("verdict") != "PASS":
        raise ValueError(f"{name}: verdict is {data.get('verdict')!r}, expected PASS")
    if not data.get("bitwise_identical"):
        raise ValueError(f"{name}: bitwise_identical is not true")
    commit = str(data.get("commit", ""))
    if len(commit) < 8:
        raise ValueError(f"{name}: no bound commit")
    arms = data.get("arms")
    if not isinstance(arms, list) or len(arms) < 2:
        raise ValueError(f"{name}: fewer than two arms")
    hashes = [str(arm.get("sha256", "")) for arm in arms]
    if len(set(hashes)) != 1 or len(hashes[0]) != 64:
        raise ValueError(f"{name}: arm hashes differ or are not SHA-256")
    for i, arm in enumerate(arms):
        if not arm.get("finite") or int(arm.get("fields", 0)) < 2:
            raise ValueError(f"{name}: arm {i} is dead (finite/fields R70)")
        if float(arm.get("peak_u", 0.0)) <= 0.0:
            raise ValueError(f"{name}: arm {i} has no velocity gradient (R70)")
    return len(arms), f"{name}: PASS commit={commit} hash={hashes[0][:12]} arms={len(arms)}"


def audit_numeric(name: str) -> tuple[int, str]:
    data = _load(name)
    runs = data.get("runs")
    if isinstance(runs, list):
        if not runs:
            raise ValueError(f"{name}: runs list is empty")
        for run in runs:
            if int(run.get("exit_code", -1)) != 0:
                raise ValueError(f"{name}: a run has non-zero exit code")
            text = str(run.get("result", ""))
            match = PASSED.search(text)
            if not match or int(match.group(1)) <= 0:
                raise ValueError(f"{name}: no positive 'passed' count in {text!r}")
        count = len(runs)
        summary = "; ".join(str(r.get("result", "")) for r in runs)
    else:
        text = str(data.get("result", ""))
        match = PASSED.search(text)
        if not match or int(match.group(1)) <= 0:
            raise ValueError(f"{name}: no positive 'passed' count in {text!r}")
        count = 1
        summary = text
    return count, f"{name}: {summary}"


def main() -> int:
    global EVIDENCE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect-bitwise", type=int, default=len(BITWISE))
    parser.add_argument("--expect-numeric", type=int, default=len(NUMERIC))
    parser.add_argument("--evidence-dir", default=None, help="override evidence dir (mutation test only)")
    args = parser.parse_args()
    if args.expect_bitwise <= 0 or args.expect_numeric <= 0:
        parser.error("expected counts must be positive")
    if args.evidence_dir:
        EVIDENCE = Path(args.evidence_dir).resolve()

    bw = [audit_bitwise(name) for name in BITWISE]
    nu = [audit_numeric(name) for name in NUMERIC]
    total = len(bw) + len(nu)
    if len(bw) < args.expect_bitwise or len(nu) < args.expect_numeric:
        print(f"NO TEETH: bitwise={len(bw)} numeric={len(nu)} below expectation", flush=True)
        return 1
    print(f"bitwise gates: {len(bw)} / {len(BITWISE)}, numeric gates: {len(nu)} / {len(NUMERIC)}")
    for _, line in bw + nu:
        print("  " + line)
    print(f"verdict=PASS files={total} bitwise={len(bw)} numeric={len(nu)}")
    print("note: CPU evidence only; GPU benefit requires on-site sweep (report §16), never extrapolated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
