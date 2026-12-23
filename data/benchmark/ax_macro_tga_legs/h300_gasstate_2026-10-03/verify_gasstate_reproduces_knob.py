"""Does the declared gas state REPRODUCE the retired knob when the anchor matches?

The factor the retired knob applied was `T_local / 305`.  The gas state's factor
is `P0/(R*T) = T/T*` with `T* = P0/R`, so choosing `P0 = R * 305 = 90 566.5 Pa`
reproduces the old anchor exactly.  Same config, same tree, same everything else
-- if the two legs agree, the new mechanism IS the old physics with the anchor
as its only free parameter (which is what the knob was).
"""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
KEYS = ("te90_s", "te50_s", "te10_s", "char_final_kg", "TS_center_peak_K")


def anchors(tag: str) -> dict:
    return json.loads((ROOT / "_tmp" / f"leg_{tag}.json")
                      .read_text(encoding="utf-8"))["anchors"]


new = anchors("h300T688p90567b")   # P0 = 90 566.5 Pa  -> T* = 305 K
old = anchors("h300T688derk")      # the retired TCalib 305, same config

print(f"{'anchor':<22}{'P0=90567 Pa':>18}{'TCalib 305':>16}{'delta':>12}")
for k in KEYS:
    if new.get(k) is None or old.get(k) is None:
        continue
    x, y = float(old[k]), float(new[k])
    d = 100 * (y - x) / x if x else float("nan")
    print(f"{k:<22}{y:>18.6f}{x:>16.6f}{d:>11.3f}%")

gas = anchors("h300T688gassrc2")    # P0 = 101 325 Pa -> T* = 341.25 K
print(f"\n{'anchor':<22}{'P0=101325':>18}{'P0=90567':>16}{'delta':>12}")
for k in KEYS:
    if gas.get(k) is None:
        continue
    x, y = float(gas[k]), float(new[k])
    d = 100 * (y - x) / x if x else float("nan")
    print(f"{k:<22}{x:>18.6f}{y:>16.6f}{d:>11.3f}%")
print("\nR*305 = 296.94*305 = 90 566.5 Pa; 101325/(296.94*688) = 2.016, "
      "305/305 anchor gives 2.256 at 688 K")