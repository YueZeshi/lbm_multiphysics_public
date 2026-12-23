"""Arch-selection gates for the DEM Taichi backend (default lane live + negative controls).

Role:
    Pin the strict ``arch`` contract of ``DEM._backend`` / ``DEMSystem``: the
    CPU default is bit-compatible, illegal values raise name-first, and a
    requested GPU that silently resolves to x64 is rejected (acceptance G1/G2).
    The GPU-success leg lives in a subprocess probe, not in this default lane.
Callers:
    pytest (default lane), tests/dem/run_benchmarks.py
"""

import subprocess
import sys

import pytest

from DEM._backend import (
    ARCH_CHOICES,
    _expected_in_resolved,
    check_runtime_arch,
    resolve_arch,
)


def test_resolve_arch_strict_set():
    assert resolve_arch(None) is None
    assert resolve_arch("") is None
    for token in ARCH_CHOICES:
        assert resolve_arch(token) is not None
    assert resolve_arch("CPU") is not None  # case-insensitive token


@pytest.mark.parametrize("bad", ["Arch.CUDA", "turing", "archX", 7])
def test_unknown_arch_named(bad):
    with pytest.raises(ValueError) as exc:
        resolve_arch(bad)
    assert "arch" in str(exc.value)
    for token in ARCH_CHOICES:
        assert token in str(exc.value)


def test_fallback_predicate_rejects_x64():
    """Pure, host-independent: a requested GPU resolving to x64 is a fallback."""
    assert _expected_in_resolved("cuda", "Arch.x64") is False
    assert _expected_in_resolved("gpu", "Arch.x64") is False
    assert _expected_in_resolved("cpu", "Arch.x64") is True
    assert _expected_in_resolved("cuda", "Arch.cuda") is True


def test_silent_cuda_fallback_blocked_on_cpu_host():
    """On this host cuda resolves to x64; that must raise, not pass."""
    import taichi as ti

    if "cuda" in str(ti.cfg.arch).lower():
        pytest.skip("host actually has a CUDA runtime")
    with pytest.raises(ValueError) as exc:
        check_runtime_arch("cuda")
    msg = str(exc.value)
    assert "cuda" in msg and "x64" in msg and "GPU" in msg and "unavailable" in msg


def test_cpu_request_accepted():
    assert "x64" in check_runtime_arch("cpu").lower()


def test_subprocess_cpu_request_runs_a_step():
    """A strict CPU request constructs a DEMSystem and advances >=1 step."""
    code = (
        "from DEM import DEMSystem\n"
        "s = DEMSystem(max_particles=4, arch='cpu')\n"
        "s.set_domain([0.0, 0.0], [1.0, 1.0])\n"
        "s.step(1)\n"
        "print('OK', s.time[None])\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, encoding="utf-8",
    )
    assert out.returncode == 0, out.stderr
    assert "OK" in out.stdout


def test_subprocess_cuda_request_blocked_on_cpu_host():
    import taichi as ti

    if "cuda" in str(ti.cfg.arch).lower():
        pytest.skip("host actually has a CUDA runtime")
    code = "from DEM import DEMSystem\nDEMSystem(max_particles=4, arch='cuda')\n"
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
    )
    assert out.returncode != 0
    err = out.stderr.decode("utf-8", errors="replace")
    assert "cuda" in err and "x64" in err
