# -*- coding: utf-8 -*-
"""Build a short 736 K case whose sampling carries source integrals.

The rationale: the outlet 'distribution-ledger' column is not a physical mass
flux (it is labelled differently for that reason), so the mass balance has to be
closed on the chemistry side.  `source_integral` samples integrate the species
source term itself, which is the quantity the gas-density injection uses.
"""
from __future__ import annotations

import copy
import io
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE = os.path.join(ROOT, "configs", "sup_2026-11-04", "e1b_736.yaml")
OUT = os.path.join(ROOT, "configs", "sup_2026-11-04", "src_736.yaml")

cfg = yaml.safe_load(io.open(BASE, encoding="utf-8"))
cfg = copy.deepcopy(cfg)
cfg["basic"]["name"] = "src_736"
cfg["timeControl"]["endTime"] = 300
cfg["outputControl"]["vtk"]["interval"] = 1000000000
cfg["outputControl"]["checkpoint"]["enabled"] = False
cfg["sampling"]["output_dir"] = "runs/sup_2026-11-04/src_736_samp"

items = list(cfg["sampling"]["items"])
items.append({"type": "source_integral", "field": "tar", "name": "tar_src"})
items.append({"type": "source_integral", "field": "syngas", "name": "syngas_src"})
cfg["sampling"]["items"] = items

io.open(OUT, "w", encoding="utf-8", newline="\n").write(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
print("written", OUT, "items:", len(items))
