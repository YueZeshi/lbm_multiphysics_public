# -*- coding: utf-8 -*-
"""G0 on-site GPU probe for the DEM backend acceptance (2026-12-02).

Emits machine-readable fields only:
    nvidia_smi, ti_arch_requested, ti_arch_resolved, gpu_available, reason

A bare ``ti.init(arch=ti.cuda)`` returns normally on a driver-less host and
silently resolves to ``Arch.x64``; therefore availability is decided by a real
CUDA kernel probe AND the resolved arch string, never by the return code alone
(acceptance G0/G2, design §0). This script never emits any ``ms_per_frame``.
Could be run with --probe-only; JSON is written to --out when given.

Exit: 0 = probe completed, GPU available; 1 = probe completed, GPU unavailable
(same convention as scripts/detect_arch.py); 2 = probe itself errored.
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def nvidia_probe():
    """Return the first nvidia-smi GPU line, or None when unavailable."""
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader"],
            capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=15,
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip().splitlines()[0]
    except Exception:
        return None
    return None


def taichi_cuda_probe():
    """Run a real CUDA kernel in a temp .py; report the resolved arch.

    A temp FILE is required (Taichi inspects source via ``inspect``; -c/stdin
    yields a false-negative "Cannot find source code").
    """
    code = "\n".join([
        "import taichi as ti",
        "ti.init(arch=ti.cuda)",
        "print('resolved=' + str(ti.cfg.arch))",
        "x = ti.field(ti.f32, shape=8)",
        "@ti.kernel",
        "def k():",
        "    for i in x:",
        "        x[i] = i * 2.0",
        "k()",
        "assert x.to_numpy()[7] == 14.0",
    ])
    tmp = Path(tempfile.gettempdir()) / "_dem_cuda_probe_2026_12_02.py"
    tmp.write_text(code, encoding="utf-8", newline="\n")
    try:
        r = subprocess.run(
            [sys.executable, str(tmp)], capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=180,
        )
    except Exception as exc:  # noqa: BLE001 - probe reports, never fakes
        return {"returncode": -1, "resolved": None,
                "stderr": f"probe error: {exc!r}"}
    finally:
        tmp.unlink(missing_ok=True)
    resolved = None
    for line in r.stdout.splitlines():
        if line.startswith("resolved="):
            resolved = line.split("=", 1)[1].strip()
    return {"returncode": r.returncode, "resolved": resolved,
            "stderr": r.stderr.strip()[-800:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-only", action="store_true",
                    help="run only the GPU probe (no capacity ladder)")
    ap.add_argument("--out", default=None, help="optional JSON output path")
    args = ap.parse_args()

    gpu = nvidia_probe()
    probe = taichi_cuda_probe()
    resolved = probe["resolved"]
    kernel_ok = probe["returncode"] == 0 and resolved is not None \
        and "cuda" in resolved.lower()
    available = gpu is not None and kernel_ok
    if gpu is None:
        reason = "nvidia-smi not present; no NVIDIA GPU"
    elif not kernel_ok:
        reason = (f"ti.cuda kernel probe failed or fell back "
                  f"(resolved={resolved!r}, rc={probe['returncode']})")
    else:
        reason = "nvidia-smi present and ti.cuda kernel probe passed"
    payload = {
        "nvidia_smi": gpu,
        "ti_arch_requested": "cuda",
        "ti_arch_resolved": resolved,
        "gpu_available": available,
        "reason": reason,
        "probe_detail": probe,
    }
    if args.out:
        path = Path(args.out)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8", newline="\n")
        print("wrote", path)
    print(json.dumps(payload, ensure_ascii=False))
    return 0 if available else 1


if __name__ == "__main__":
    sys.exit(main())
