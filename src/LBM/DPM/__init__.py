"""DPM — Discrete Phase Model (Lagrangian particle tracking): DPM2D (wired into the YAML
runner via ``dpmModel``) and DPM3D (Python-API only; see docs/dev/dpm-experimental-decision.md).
"""

from LBM.DPM._dpm2d import DPM2D  # noqa: F401
from LBM.DPM._dpm3d import DPM3D  # noqa: F401

__all__ = ["DPM2D", "DPM3D"]
