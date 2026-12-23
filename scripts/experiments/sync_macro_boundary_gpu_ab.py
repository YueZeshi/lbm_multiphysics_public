"""GPU A/B timing: `sync_macro_from_f` full sweep (old) vs boundary planes (new), 2D and 3D.

Applies the OLD implementation textually for the "before" arm, restores the committed
file, then runs the "after" arm, and verifies the restore by SHA-256 before writing the
verdict. The "before" body is the pre-2026-12-05 sweep (`for i in ti.grouped(self._sparse_iter)`
+ per-cell recompute), so this is a real before/after, not an estimate.

Usage (from repo root, GPU must be free):
  python scripts/experiments/sync_macro_boundary_gpu_ab.py --format 2d --nx 1024 --ny 512 \
      --steps 200 --warmup 50 --repeats 3 \
      --out tests/docs/experiments/gpu_onsite_2d_sync_macro_boundary_ab_2026-12-05.json
  python scripts/experiments/sync_macro_boundary_gpu_ab.py --format 3d --nx 128 --ny 64 --nz 64 \
      --steps 100 --warmup 20 --repeats 3 \
      --out tests/docs/experiments/gpu_onsite_3d_sync_macro_boundary_ab_2026-12-05.json
"""

import argparse
import hashlib
import json
import pathlib
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
FLOW_2D = REPO / "src" / "LBM" / "LBM2D" / "_flow.py"
EVO_3D = REPO / "src" / "LBM" / "LBM3D" / "_evolution.py"

OLD_2D = """@ti.kernel
    def sync_macro_from_f(self, f_cur: ti.template()):
        \"\"\"Recompute rho/v from f_comp (post-BC) — OLD full sweep (A/B reference arm).\"\"\"
        for i in ti.grouped(self.LBM._sparse_iter):
            if i[0] >= self.LBM.nx or i[1] >= self.LBM.ny or i[2] >= self.LBM.nz:
                continue
            self._sync_macro_cell(i, f_cur)
"""

OLD_3D = """@ti.func
    def sync_macro_from_f(self):
        \"\"\"Recompute rho/v from f_comp — OLD full sweep (A/B reference arm).\"\"\"
        for i in ti.grouped(self._sparse_iter):
            if i[0] >= self.nx or i[1] >= self.ny or i[2] >= self.nz:
                continue
            self._sync_macro_cell_3d(i)
"""


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def install_old(path: pathlib.Path, old_body: str) -> None:
    original = path.read_text(encoding="utf-8")
    sig = ("    def sync_macro_from_f(self, f_cur: ti.template()):"
           if path is FLOW_2D else "    def sync_macro_from_f(self):")
    start = original.index((("@ti.kernel\n" if path is FLOW_2D else "@ti.func\n") + sig))
    end = original.index("\n    @ti.", start)
    path.write_text(original[:start] + old_body + original[end + 1 :], encoding="utf-8", newline="\n")


def run_probe(args, out: pathlib.Path) -> dict:
    cmd = [
        sys.executable,
        str(REPO / "scripts" / "bench" / "lbm_step_perf_probe.py"),
        "--format", args.format, "--arch", "cuda",
        "--nx", str(args.nx), "--ny", str(args.ny), "--nz", str(args.nz),
        "--streaming", "ab", "--seed-gradient",
        "--steps", str(args.steps), "--warmup", str(args.warmup),
        "--repeats", str(args.repeats),
        "--out", str(out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise SystemExit(f"probe failed ({proc.returncode}):\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}")
    return json.loads(out.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", choices=("2d", "3d"), default="2d")
    ap.add_argument("--nx", type=int, default=1024)
    ap.add_argument("--ny", type=int, default=512)
    ap.add_argument("--nz", type=int, default=1)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--keep-arms", action="store_true")
    args = ap.parse_args()

    path = FLOW_2D if args.format == "2d" else EVO_3D
    old_body = OLD_2D if args.format == "2d" else OLD_3D
    cells = args.nx * args.ny * (1 if args.format == "2d" else args.nz)

    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    before_json = out.with_name(out.stem + "_arm_before.json")
    after_json = out.with_name(out.stem + "_arm_after.json")

    original = path.read_text(encoding="utf-8")
    new_hash = sha_bytes(original.encode("utf-8"))

    verdict = {"kind": "sync_macro_boundary_gpu_ab", "format": args.format,
               "grid": [args.nx, args.ny, args.nz], "cells": cells,
               "steps": args.steps, "warmup": args.warmup, "repeats": args.repeats,
               "file_sha256_new": new_hash, "arms": {}}

    print("[ab] arm before: installing OLD full sweep", flush=True)
    install_old(path, old_body)
    try:
        before = run_probe(args, before_json)
    finally:
        path.write_text(original, encoding="utf-8", newline="\n")
    restored = sha_bytes(path.read_bytes())
    if restored != new_hash:
        raise SystemExit(f"restore FAILED: {restored} != {new_hash}")
    print("[ab] restored committed file (sha256 ok)", flush=True)

    print("[ab] arm after: boundary planes", flush=True)
    after = run_probe(args, after_json)

    verdict["arms"]["before_full_sweep"] = {
        "mlups_median": float(before["mlups_median"]),
        "ms_per_step": cells / (float(before["mlups_median"]) * 1e3),
        "thermal": before.get("thermal", {}).get("verdict"),
    }
    verdict["arms"]["after_boundary_only"] = {
        "mlups_median": float(after["mlups_median"]),
        "ms_per_step": cells / (float(after["mlups_median"]) * 1e3),
        "thermal": after.get("thermal", {}).get("verdict"),
    }
    verdict["speedup_x"] = verdict["arms"]["after_boundary_only"]["mlups_median"] / \
        verdict["arms"]["before_full_sweep"]["mlups_median"]
    verdict["verdict"] = "GPU_ONSITE_EVIDENCE"
    out.write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    if not args.keep_arms:
        before_json.unlink(missing_ok=True)
        after_json.unlink(missing_ok=True)
    print(json.dumps(verdict, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
