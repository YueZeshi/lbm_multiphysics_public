"""Measure this GPU's achievable copy bandwidth and FP32 FMA throughput.

The solver's per-cell traffic is estimated from the kernel structure (9 directions
read + written twice per AB step) and compared against these ceilings, so the
"we are at X % of peak" claim has a measured denominator instead of a spec sheet.

Usage:
    .venv/Scripts/python.exe scripts/bench/gpu_roofline.py --out _tmp/roofline.json
"""

import argparse
import json
import os
import subprocess
import sys
import time

if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import taichi as ti  # noqa: E402

# RTX 4060 Laptop (AD107, 3072 CUDA cores, 128-bit GDDR6). Spec-sheet ceilings;
# the measured numbers below are what matter.
SPEC = {
    "cuda_cores": 3072,
    "memory_bus_bits": 128,
    "memory_gbps": 16.0,  # 8 GB GDDR6 at 16 Gbps/pin
    "boost_clock_ghz": 2.25,
}

N = 64 * 1024 * 1024  # 64 Mi floats = 256 MB per array


def _timeit(fn, n):
    fn()
    ti.sync()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    ti.sync()
    return (time.perf_counter() - t0) / n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", default="cuda")
    args = ap.parse_args()

    ti.init(arch=getattr(ti, args.arch), default_fp=ti.f32)
    a = ti.field(dtype=ti.f32, shape=N)
    b = ti.field(dtype=ti.f32, shape=N)

    @ti.kernel
    def fill():
        for i in a:
            a[i] = 1.0

    @ti.kernel
    def copy():
        for i in a:
            b[i] = a[i]

    @ti.kernel
    def fma_loop():
        """8 independent chains of a*x+b per element — register-resident."""
        for i in a:
            x = a[i]
            for _ in ti.static(range(32)):
                x = x * 1.0000001 + 0.5
                x = x * 0.9999999 - 0.25
                x = x * 1.0000002 + 0.125
                x = x * 0.9999998 - 0.0625
            b[i] = x

    fill()
    t_copy = _timeit(copy, 20)
    copy_gbs = 2 * N * 4 / t_copy / 1e9
    t_fill = _timeit(fill, 20)
    fill_gbs = N * 4 / t_fill / 1e9

    ITERS = 32
    t_fma = _timeit(fma_loop, 10)
    # 4 multiply-adds per iteration, 2 FLOP each.
    fma_gflops = N * ITERS * 4 * 2 / t_fma / 1e9

    clock = None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.max.sm", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, encoding="utf-8", timeout=10,
        )
        if out.returncode == 0:
            clock = float(out.stdout.strip().splitlines()[0])
    except Exception:
        pass

    clock_ghz = (clock / 1e3) if clock else SPEC["boost_clock_ghz"]
    peak_gbs = SPEC["memory_bus_bits"] / 8 * SPEC["memory_gbps"]
    peak_tflops = SPEC["cuda_cores"] * 2 * clock_ghz / 1e3

    report = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "arch": args.arch,
        "taichi_version": ti.__version__,
        "spec": {**SPEC, "peak_bandwidth_gbs": round(peak_gbs, 1),
                 "peak_fp32_tflops": round(peak_tflops, 2)},
        "measured": {
            "copy_gbs": round(copy_gbs, 1),
            "fill_gbs": round(fill_gbs, 1),
            "fma_gflops": round(fma_gflops, 1),
            "sm_clock_mhz": clock,
        },
        "fraction_of_peak": {
            "copy": round(copy_gbs / peak_gbs, 3),
            "fma": round(fma_gflops / (peak_tflops * 1e3), 3),
        },
        "note": "fill = pure write stream; copy = 1 read + 1 write; fma = 8-chain register loop.",
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")
    print(
        f"peak {peak_gbs:.0f} GB/s / {peak_tflops:.1f} TFLOPS | "
        f"copy {copy_gbs:.0f} GB/s ({copy_gbs / peak_gbs:.0%}) | "
        f"fill {fill_gbs:.0f} GB/s | fma {fma_gflops:.0f} GFLOP/s "
        f"({fma_gflops / (peak_tflops * 1e3):.0%} of peak)"
    )
    print(f"evidence: {os.path.normpath(args.out)}")


if __name__ == "__main__":
    main()

