"""Taichi backend selection for the DEM sub-system (no physics, no fields).

Role:
    Defines ``ARCH_CHOICES``, ``resolve_arch``, ``check_runtime_arch`` and the
    ``ensure_taichi`` initializer. The requested arch is a strict closed set;
    a silent CUDA-to-CPU fallback is rejected name-first instead of being run
    as if the GPU path had been exercised. No Taichi field is allocated here.
Callers:
    DEM._core, tests.dem._gates, DEM.__main__, LBM.config._dem_loader
"""

import taichi as ti

ARCH_CHOICES = ("cpu", "cuda", "gpu", "vulkan")
_ARCH_TO_TI = {
    "cpu": ti.cpu,
    "cuda": ti.cuda,
    "gpu": ti.gpu,
    "vulkan": ti.vulkan,
}
def resolve_arch(arch):
    """Map a strict arch token to a Taichi arch enum (``None`` means inherit)."""
    if arch is None or arch == "":
        return None
    if not isinstance(arch, str):
        raise ValueError(
            f"DEM arch must be one of {ARCH_CHOICES} or None, "
            f"got {arch!r}; pass a lowercase string"
        )
    token = arch.strip().lower()
    if token not in _ARCH_TO_TI:
        raise ValueError(
            f"unknown DEM arch {arch!r}; valid values: {ARCH_CHOICES} "
            "(set basic.arch in the case file, or pass arch= to DEMSystem)"
        )
    return _ARCH_TO_TI[token]


def current_arch_name():
    """The arch Taichi actually resolved to, e.g. ``Arch.x64``."""
    return str(ti.cfg.arch)


def _expected_in_resolved(token, resolved):
    low = resolved.lower()
    if token == "cuda":
        return "cuda" in low
    if token == "vulkan":
        return "vulkan" in low
    if token == "cpu":
        return "x64" in low or "cpu" in low
    # ``gpu`` is a request for any hardware backend; x64 means it fell back.
    return not ("x64" in low or "cpu" in low)


def check_runtime_arch(arch):
    """Fail loudly when a requested GPU backend silently resolved to CPU.

    ``ti.init(arch=ti.cuda)`` returns normally on a machine without a driver,
    so checking the return value is not enough (acceptance G2).
    """
    if arch is None:
        return current_arch_name()
    token = arch.strip().lower() if isinstance(arch, str) else str(arch)
    resolved = current_arch_name()
    if not _expected_in_resolved(token, resolved):
        raise ValueError(
            f"DEM arch request {token} was not honoured: "
            f"requested={token}, resolved={resolved}; GPU unavailable "
            "(GPU backend requested but Taichi silently fell back to CPU; "
            "refusing to run the physics as if the GPU path had been "
            "exercised). Check the driver with scripts/detect_arch.py or "
            "use basic.arch: cpu"
        )
    return resolved


def ensure_taichi(arch=None):
    """Initialise Taichi when the process has none, honouring ``arch``.

    An existing runtime is never re-initialised or replaced: an embedding LBM
    solver owns the backend through ``basic.arch``. An explicit mismatching
    request is rejected (G2) instead of being silently ignored.
    """
    requested = resolve_arch(arch)
    if ti.lang.impl.get_runtime().prog is None:
        if requested is None:
            ti.init(arch=ti.cpu)
        else:
            ti.init(arch=requested)
    return check_runtime_arch(arch)
