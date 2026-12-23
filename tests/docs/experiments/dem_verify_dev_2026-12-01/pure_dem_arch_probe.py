# -*- coding: utf-8 -*-
"""Verify the resolved Taichi arch on the pure-DEM CLI construction path."""
import taichi as ti

from DEM.__main__ import build_from_case
from LBM.config import load_config

doc = load_config("configs/dem_freefall_2d.yaml", plain=True)
system, cfg = build_from_case(doc)
a0 = str(ti.lang.impl.current_cfg().arch)
system.step(1)
a1 = str(ti.lang.impl.current_cfg().arch)
print(
    "requested_arch", doc["basic"]["arch"],
    "resolved_before", a0,
    "resolved_after", a1,
    "particles", int(system.n_active[None]),
)
