"""Memory/crash-risk preflight detector (Linux, WSL, and Windows aware).

Pure-Python — deliberately does NOT import taichi or build a solver, so it runs standalone
with zero side effects (no JIT, no field allocation), answering "is it safe to start this
run on this device right now?" before the expensive solver is constructed.

Platform: Linux/WSL reads ``/proc/meminfo`` (+ the Windows ``.wslconfig`` cap when inside
WSL); native Windows reads physical memory via ``GlobalMemoryStatusEx`` (no commit-limit
counter, so those checks are skipped); other platforms get a permissive snapshot so
preflight never blocks a port. The estimator weights BOTH the cell-driven field memory and
the cumulative Taichi JIT budget (shape-agnostic, so a tiny grid can OOM on many kernels).

Usage: ``python -m LBM.run.preflight --config case.yaml`` (exit 0 safe / 1 warn / 2 block);
library entry points are ``assess_case`` / ``assess_case_from_args``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path

# ``util.flag`` is a leaf module (imports only ``enum``), so pulling in the shared
# precision aliases does NOT break the "no taichi, no side effects" contract.
from ..util.flag import normalize_precision

# per-cell field memory (bytes), from the actual `_core.py` allocations:
# LBM3D D3Q19 base flow = 84 floats/cell (336 B f32 / 672 B f64); LBM2D / LBM_ax D2Q9
# = 8 + 4*9 = 44 floats/cell (176 B f32 / 352 B f64).
_BYTES_PER_CELL = {2: 176, 3: 336}
_Q_BY_DIM = {2: 9, 3: 19}

# Physics module add-ons, in floats per cell (D2Q5/D3Q7 scalar + species): thermal
# g+g_comp+S+TS ≈ 16-18, chemistry adds species fields, porous adds coefDarcy/Forchheimer.
_FLOATS_THERMAL = {2: 18, 3: 20}
_FLOATS_POROUS = 2
_FLOATS_PER_SPECIES = 2

# cumulative Taichi JIT + overhead budget (GB) per dimension, first-compile: LBM3D JIT is
# 190-900 s/combo and the shape-agnostic kernel pool is what pushes a run to global_oom.
_JIT_BUDGET_GB = {2: 0.6, 3: 1.6}

# soft thresholds (relative to current device memory): BLOCK when Committed_AS would
# exceed ~92% of CommitLimit (guaranteed global_oom on the next JIT spike); WARN when
# Committed_AS + estimate passes ~70%, or field memory alone exceeds MemAvailable.
_BLOCK_COMMIT_FRAC = 0.92
_WARN_COMMIT_FRAC = 0.70
# Field allocation must fit MemAvailable (not just virtual commit).
_FIELD_AVAIL_FRAC = 0.85

_MEMINFO_PATH = "/proc/meminfo"


class Verdict(IntEnum):

    PASS = 0
    WARN = 1
    BLOCK = 2


@dataclass
class MemorySnapshot:
    mem_total_b: int
    mem_available_b: int
    commit_limit_b: int
    committed_as_b: int
    swap_total_b: int
    wslconfig_memory_ok: bool | None = None  # None = could not determine

    @property
    def headroom_b(self) -> int:
        """Virtual-memory headroom: how far Committed_AS is from CommitLimit."""
        return max(0, self.commit_limit_b - self.committed_as_b)


@dataclass
class Estimate:
    cells: int
    bytes_per_cell: int
    field_bytes: int
    jit_budget_bytes: int
    total_peak_bytes: int
    breakdown: dict[str, int] = field(default_factory=dict)


@dataclass
class AssessResult:
    verdict: Verdict
    message: str
    snapshot: MemorySnapshot
    estimate: Estimate
    reasons: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)

    @property
    def exit_code(self) -> int:
        return int(self.verdict)




def is_wsl() -> bool:
    if os.name != "posix":
        return False
    for marker_path in ("/proc/version", "/proc/sys/kernel/osrelease"):
        try:
            with open(marker_path, encoding="utf-8", errors="ignore") as f:
                text = f.read().lower()
            if "microsoft" in text or "wsl" in text:
                return True
        except OSError:
            continue
    return False


def _read_linux_meminfo(path: str = _MEMINFO_PATH) -> MemorySnapshot | None:
    """Parse /proc/meminfo into a MemorySnapshot. None if unavailable."""
    if not os.path.exists(path):
        return None
    vals: dict[str, int] = {}
    try:
        with open(path) as f:
            for line in f:
                if ":" not in line:
                    continue
                key, rest = line.split(":", 1)
                parts = rest.split()
                if not parts:
                    continue
                num = int(parts[0])
                # /proc/meminfo values are kB
                num_bytes = num * 1024
                vals[key.strip()] = num_bytes
    except (OSError, ValueError):
        return None
    need = {"MemTotal", "MemAvailable", "CommitLimit", "Committed_AS", "SwapTotal"}
    if not need.issubset(vals):
        return None
    return MemorySnapshot(
        mem_total_b=vals["MemTotal"],
        mem_available_b=vals["MemAvailable"],
        commit_limit_b=vals["CommitLimit"],
        committed_as_b=vals["Committed_AS"],
        swap_total_b=vals["SwapTotal"],
    )


def _read_windows_memory() -> MemorySnapshot | None:
    """Read physical memory on native Windows via GlobalMemoryStatusEx; Windows exposes no
    CommitLimit/Committed_AS equivalent, so those fields are 0 and the ratio checks skip."""
    if os.name != "nt":
        return None
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return None
        return MemorySnapshot(
            mem_total_b=int(stat.ullTotalPhys),
            mem_available_b=int(stat.ullAvailPhys),
            commit_limit_b=0,
            committed_as_b=0,
            swap_total_b=int(stat.ullTotalPageFile),
        )
    except Exception:
        return None


def read_meminfo(path: str = _MEMINFO_PATH) -> MemorySnapshot | None:
    """Memory snapshot for the current platform: Linux ``/proc/meminfo`` (also WSL), then
    native Windows APIs. None only when no supported reader is available."""
    return _read_linux_meminfo(path) or _read_windows_memory()


def check_wslconfig_memory() -> bool | None:
    """Verify the WSL .wslconfig memory cap is actually applied (WSL only): read the
    ``memory=`` *value*, never the comment (it has claimed a revert while the value stayed
    at 6GB). None when not inside WSL or when .wslconfig is missing."""
    if not is_wsl():
        return None
    try:
        import subprocess

        up = subprocess.run(
            ["cmd.exe", "/c", "echo %USERPROFILE%"],
            capture_output=True, text=True, timeout=10,
        )
        win_home = up.stdout.strip().replace("\r", "").replace("\n", "")
        if not win_home:
            return None
        # %USERPROFILE% is a Windows path (C:\Users\...) — translate to /mnt/c for Linux.
        wp = subprocess.run(
            ["wslpath", win_home], capture_output=True, text=True, timeout=10,
        )
        linux_home = wp.stdout.strip()
        if not linux_home:
            return None
        cfg = os.path.join(linux_home, ".wslconfig")
    except Exception:
        return None
    if not os.path.exists(cfg):
        return None
    try:
        with open(cfg) as f:
            text = f.read()
    except OSError:
        return None
    lines = [ln.split("#", 1)[0].strip() for ln in text.splitlines()]
    for ln in lines:
        if ln.lower().replace(" ", "").startswith("memory="):
            val = ln.split("=", 1)[1].strip()
            try:
                n = int(float(val))
            except ValueError:
                return None
            # cap present if explicitly set to the known-safe 4GB value
            return n == 4096000000 or 4_000_000_000 <= n <= 4_200_000_000
    return False  # no memory= line at all -> not capped




def estimate_fields(
    dim: int,
    nx: int,
    ny: int,
    nz: int,
    thermal: bool = False,
    porous: bool = False,
    n_species: int = 0,
    precision_bytes: int = 4,
) -> Estimate:
    """Estimate field + JIT peak memory for a grid: field = per-cell float count * precision
    bytes * cell count; the JIT budget is additive and dimension-dependent."""
    q = _Q_BY_DIM.get(dim, _Q_BY_DIM[2])
    base_floats = 8 + 4 * q  # rho,drho,solid,rhos,rhos0(5) + v(3) + 4*q dist/force
    extra = 0
    if thermal:
        extra += _FLOATS_THERMAL.get(dim, _FLOATS_THERMAL[2])
    if porous:
        extra += _FLOATS_POROUS
    extra += _FLOATS_PER_SPECIES * max(0, n_species)
    bytes_per_cell = (base_floats + extra) * precision_bytes
    cells = max(1, nx) * max(1, ny) * max(1, nz)
    field_bytes = cells * bytes_per_cell
    jit_budget = int(_JIT_BUDGET_GB.get(dim, _JIT_BUDGET_GB[2]) * 1024**3)
    return Estimate(
        cells=cells,
        bytes_per_cell=bytes_per_cell,
        field_bytes=field_bytes,
        jit_budget_bytes=jit_budget,
        total_peak_bytes=field_bytes + jit_budget,
        breakdown={
            "base": (8 + 4 * q) * precision_bytes * cells,
            "thermal": _FLOATS_THERMAL.get(dim, _FLOATS_THERMAL[2]) * precision_bytes * cells if thermal else 0,
            "porous": _FLOATS_POROUS * precision_bytes * cells if porous else 0,
            "species": _FLOATS_PER_SPECIES * max(0, n_species) * precision_bytes * cells,
            "jit_budget": jit_budget,
        },
    )


def _gb(n: int) -> float:
    return n / 1024**3




def _parse_config(config: dict) -> dict:
    """Pull grid dims + module flags + precision from a raw yaml dict."""
    basic = config.get("basic", {}) or {}
    dim = int(basic.get("dimension", 2))
    try:
        precision = normalize_precision(basic.get("precision", "f32"))
    except ValueError:
        # Preflight is a pure estimator and must never block a port; the loader is the
        # authority and raises for an unknown precision — estimate the larger (8-byte) size.
        precision = "f64"
    prec_bytes = 8 if precision == "f64" else 4

    space = config.get("spaceControl", {}) or {}
    geo = space.get("geometry") or [0.0, 0.0, 0.0]
    dx = space.get("DX")
    nx = round(geo[0] / dx) if dx and geo[0] else 0
    ny = round(geo[1] / dx) if dx and geo[1] else 0
    nz = round(geo[2] / dx) if dx and len(geo) > 2 and geo[2] else 1

    module = config.get("module", {}) or {}
    thermal = bool(module.get("temperature", False))
    porous = bool(module.get("porous_media", False))
    chemical = bool(module.get("chemistry", False))
    n_species = 0
    if chemical:
        species = config.get("chemicalProperties", {}).get("species", [])
        n_species = len(species) if isinstance(species, (list, tuple)) else 0

    return {
        "dim": dim,
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "thermal": thermal,
        "porous": porous,
        "n_species": n_species,
        "precision_bytes": prec_bytes,
    }


def assess(
    *,
    dim: int = 2,
    nx: int = 0,
    ny: int = 0,
    nz: int = 1,
    thermal: bool = False,
    porous: bool = False,
    n_species: int = 0,
    precision_bytes: int = 4,
    snapshot: MemorySnapshot | None = None,
) -> AssessResult:
    """Core assessment given explicit grid/module inputs (no yaml needed)."""
    snapshot = snapshot or read_meminfo() or _fallback_snapshot()
    est = estimate_fields(
        dim, nx, ny, nz,
        thermal=thermal, porous=porous, n_species=n_species,
        precision_bytes=precision_bytes,
    )

    reasons: list[str] = []
    suggestions: list[str] = []
    verdict = Verdict.PASS

    has_commit = snapshot.commit_limit_b > 0
    # On Windows we only have physical availability, not a virtual-commit limit.
    headroom = snapshot.headroom_b if has_commit else snapshot.mem_available_b
    # total virtual that WOULD be committed once fields are allocated + kernels JIT
    projected_commit = snapshot.committed_as_b + est.total_peak_bytes

    if has_commit and projected_commit > snapshot.commit_limit_b * _BLOCK_COMMIT_FRAC:
        verdict = Verdict.BLOCK
        reasons.append(
            f"projected Committed_AS {_gb(projected_commit):.2f}GB would exceed "
            f"{_BLOCK_COMMIT_FRAC * 100:.0f}% of CommitLimit "
            f"({_gb(snapshot.commit_limit_b):.2f}GB) — near-certain global_oom"
        )
        suggestions.append("shrink grid (keep physical size by enlarging DX) and/or disable thermal/chem modules")

    if snapshot.mem_available_b > 0 and est.field_bytes > snapshot.mem_available_b * _FIELD_AVAIL_FRAC:
        verdict = Verdict.BLOCK
        reasons.append(
            f"field allocation {_gb(est.field_bytes):.2f}GB exceeds "
            f"{_FIELD_AVAIL_FRAC * 100:.0f}% of MemAvailable "
            f"({_gb(snapshot.mem_available_b):.2f}GB)"
        )
        suggestions.append("this grid will OOM at field-allocation time — reduce nx/ny/nz")

    if has_commit and projected_commit > snapshot.commit_limit_b * _WARN_COMMIT_FRAC:
        if verdict == Verdict.PASS:
            verdict = Verdict.WARN
        reasons.append(
            f"projected Committed_AS {_gb(projected_commit):.2f}GB already > "
            f"{_WARN_COMMIT_FRAC * 100:.0f}% of CommitLimit"
        )

    # WSL-only mechanism (A): confirm the host cap is applied
    if snapshot.wslconfig_memory_ok is False:
        if verdict == Verdict.PASS:
            verdict = Verdict.WARN
        reasons.append(".wslconfig `memory=` is NOT the safe 4096000000 (host-OOM risk, mechanism A)")
        suggestions.append("revert .wslconfig memory to 4096000000 and reboot WSL (grep the VALUE, not the comment)")

    if not reasons:
        if has_commit:
            reasons.append(
                f"projected {_gb(est.total_peak_bytes):.2f}GB (fields {_gb(est.field_bytes):.2f}GB + "
                f"JIT {_gb(est.jit_budget_bytes):.2f}GB) fits headroom "
                f"{_gb(headroom):.2f}GB"
            )
        else:
            reasons.append(
                f"projected {_gb(est.total_peak_bytes):.2f}GB (fields {_gb(est.field_bytes):.2f}GB + "
                f"JIT {_gb(est.jit_budget_bytes):.2f}GB) fits available memory "
                f"{_gb(headroom):.2f}GB"
            )

    msg = f"{verdict.name}: grid={nx}x{ny}x{nz} ({est.cells} cells, "
    msg += f"{est.bytes_per_cell}B/cell), fields={_gb(est.field_bytes):.2f}GB, "
    msg += f"JIT={_gb(est.jit_budget_bytes):.2f}GB"
    if has_commit:
        msg += f", Committed_AS={_gb(snapshot.committed_as_b):.2f}/{_gb(snapshot.commit_limit_b):.2f}GB"
        msg += f", headroom={_gb(headroom):.2f}GB"
    else:
        msg += f", Available={_gb(snapshot.mem_available_b):.2f}/{_gb(snapshot.mem_total_b):.2f}GB"

    return AssessResult(
        verdict=verdict,
        message=msg,
        snapshot=snapshot,
        estimate=est,
        reasons=reasons,
        suggestions=suggestions,
    )


def assess_case(config: dict, snapshot: MemorySnapshot | None = None) -> AssessResult:
    return assess(snapshot=snapshot, **_parse_config(config))


def assess_case_from_args(
    nx: int,
    ny: int,
    nz: int = 1,
    dim: int = 2,
    thermal: bool = False,
    porous: bool = False,
    n_species: int = 0,
    precision_bytes: int = 4,
    snapshot: MemorySnapshot | None = None,
) -> AssessResult:
    return assess(
        dim=dim, nx=nx, ny=ny, nz=nz,
        thermal=thermal, porous=porous, n_species=n_species,
        precision_bytes=precision_bytes, snapshot=snapshot,
    )


def _fallback_snapshot() -> MemorySnapshot:
    """Unknown-platform fallback: permissive so preflight never blocks a port."""
    return MemorySnapshot(
        mem_total_b=64 * 1024**3,
        mem_available_b=16 * 1024**3,
        commit_limit_b=96 * 1024**3,
        committed_as_b=0,
        swap_total_b=8 * 1024**3,
        wslconfig_memory_ok=None,
    )




def _cli() -> int:
    import argparse
    import json
    import sys

    ap = argparse.ArgumentParser(
        description="Memory/crash-risk preflight: detect run risk BEFORE starting.",
    )
    ap.add_argument("--config", "-c", help="path to a yaml case config (preferred)")
    ap.add_argument("--nx", type=int, default=0)
    ap.add_argument("--ny", type=int, default=0)
    ap.add_argument("--nz", type=int, default=1)
    ap.add_argument("--dim", type=int, default=2, choices=(2, 3))
    ap.add_argument("--thermal", action="store_true")
    ap.add_argument("--porous", action="store_true")
    ap.add_argument("--species", type=int, default=0)
    ap.add_argument("--precision", default="f32")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument("--skip-wslconfig", action="store_true", help="skip WSL .wslconfig cap check (ignored outside WSL)")
    ap.add_argument(
        "--no-thermal", action="store_true",
        help="skip the GPU/CPU temperature and load gate (default ON: hot hardware blocks a leg)",
    )
    args = ap.parse_args()

    snap = read_meminfo()
    if snap is not None and not args.skip_wslconfig:
        snap.wslconfig_memory_ok = check_wslconfig_memory()

    if args.config:
        from ruamel.yaml import YAML

        cfg_path = Path(args.config)
        if not cfg_path.exists():
            print(f"ERROR: config not found: {args.config}", file=sys.stderr)
            return 2
        data = YAML().load(open(cfg_path, encoding="utf-8"))
        res = assess_case(data, snapshot=snap)
    else:
        prec_bytes = 8 if args.precision.lower() in ("f64", "double", "float64") else 4
        res = assess(
            dim=args.dim, nx=args.nx, ny=args.ny, nz=args.nz,
            thermal=args.thermal, porous=args.porous, n_species=args.species,
            precision_bytes=prec_bytes, snapshot=snap,
        )

    thermal_reading = None
    thermal_reasons: list[str] = []
    thermal_suggestions: list[str] = []
    thermal_code = 0
    if not args.no_thermal:
        from LBM.run.thermal_guard import read_reading, thermal_verdict

        thermal_reading = read_reading()
        thermal_code, thermal_reasons, thermal_suggestions = thermal_verdict(thermal_reading)
        if thermal_code > res.exit_code:
            res.verdict = Verdict(thermal_code)
        res.reasons.extend(thermal_reasons)
        res.suggestions.extend(thermal_suggestions)

    if args.json:
        payload = {
            "verdict": res.verdict.name,
            "exit_code": max(res.exit_code, thermal_code),
            "message": res.message,
            "reasons": res.reasons,
            "suggestions": res.suggestions,
            "estimate": {
                "cells": res.estimate.cells,
                "bytes_per_cell": res.estimate.bytes_per_cell,
                "field_bytes": res.estimate.field_bytes,
                "jit_budget_bytes": res.estimate.jit_budget_bytes,
                "total_peak_bytes": res.estimate.total_peak_bytes,
            },
        }
        if thermal_reading is not None:
            payload["thermal"] = {
                "gpu_temp_c": thermal_reading.gpu_temp_c,
                "gpu_util_pct": thermal_reading.gpu_util_pct,
                "cpu_load_pct": thermal_reading.cpu_load_pct,
                "cpu_temp_c": thermal_reading.cpu_temp_c,
                "verdict": Verdict(thermal_code).name,
            }
        print(json.dumps(payload, indent=2))
        return max(res.exit_code, thermal_code)

    print(res.message)
    for r in res.reasons:
        print(f"  - {r}")
    for s in res.suggestions:
        print(f"    SUGGEST: {s}")
    print(f"Verdict: {res.verdict.name}  (exit {max(res.exit_code, thermal_code)})")
    return max(res.exit_code, thermal_code)


if __name__ == "__main__":
    raise SystemExit(_cli())
