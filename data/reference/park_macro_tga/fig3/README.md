# Park 2010 Fig. 3, digitised

Twelve curves: the centre and surface temperature histories at all six furnace
levels, recovered from the vector artwork of Fig. 3 in
`data/reference/zotero/park2010.pdf` (page 5).

Five of the six levels already had an experimental temperature record elsewhere.
**783 K and 831 K had none**, which left the hot-spot trend with a hole exactly
where the experiment turns over. These files fill it.

## Why a digitisation is trustworthy here

The figure is **vector**, not a bitmap: `pymupdf` reads the data paths directly
with stroke width 0.4 (frame and ticks are 0.5, so width separates them cleanly).

The PDF stores each curve as several polyline chunks, and it splits every curve
at the same five times — t = 201 / 401 / 601 / 801 / 1001 s. **The chunk ends
coincide exactly** (asserted at every join, max endpoint gap < 1e-6 px), so
concatenating them needs no interpolation and no guess about which chunk joins
which. The chunk index table is explicit in `_tmp/fig3_extract.py::CHAINS`.

Calibration, from the axis ticks:

    s = 6.66730145 * px - 540.813377   (max residual 0.1238 s)
    T = -3.80238456 * py + 3005.996856 (max residual 0.0407 K)

    x ticks 81.11 / 111.13 / 141.10 / 171.09 / 201.11 / 231.10 / 261.10 px = 0..1200 s
    y ticks 711.66 / 685.35 / 659.07 / 632.76 / 606.45 / 580.17 / 553.86 px = 300..900 K

The plot box is px 42..550, py 294..754.

## Validation, four ways

Each row compares the digitised centre peak against an **independent** record —
three of the four are a different data source, not the same figure re-read:

| level | digitised peak | t of peak | independent value | source |
|---|---|---|---|---|
| 633 K | 636.92 K | 960.0 s | 637.00 K / 940 s | `633K/experiment/temperature_park.csv` |
| 688 K | 722.42 K | 719.9 s | 722.00 K / 720 s | `688K/experiment/temperature_park.csv` |
| 736 K | 794.40 K | 434.9 s | 794.57 K / 433.7 s | `docs/comsol/pyrolysis_wood_experimental_data_T_center.txt` |
| 879 K | 862.58 K | 354.0 s | 863.00 K / 335 s | `879K/experiment/temperature_park.csv` |

All four agree to **within 0.5 K**. The 736 K surface peak also reproduces COMSOL
(729.94 K at 465.0 s against 727.16 K at 460.5 s).

**783 K has no independent check** — it is the one level where the digitisation is
the only record. Treat it as the weakest of the twelve.

## Known quirks, kept as drawn

* **The 783 K surface ink begins at 364.4 K at t=1.02 s**, hotter than the 879 K
  surface (323.2 K) at the same instant, which no 783 K furnace can produce. It is
  in the artwork, so it is kept and flagged in that file's header rather than
  smoothed. Its effect on the reported surface peak (770.92 K) is nil; its effect
  on the early-time surface slope is not, so do not use the first ~30 s of that
  curve.
* **The figure's lowest pair is labelled 638 K**, but the benchmark in
  `data/reference/park_macro_tga/` calls that level 633 K. These files use 633.
* The experiment's overshoot is **non-monotone**: +25.3 K at 783 K but -5.9 K at
  831 K. Do not interpolate across those two levels or read them as a trend.

## What the twelve curves say

Centre peak minus its own nominal wall:

| level | 633 | 688 | 736 | 783 | 831 | 879 |
|---|---|---|---|---|---|---|
| experiment | +3.9 | +34.4 | **+58.4** | +25.3 | -5.9 | -16.4 |

The overshoot **peaks at 736 K**, not at 688 K. The previous reading of the
dataset — that 688 K was the largest — came from having only four levels.

## Regenerating

    .venv/Scripts/python.exe _tmp/fig3_extract.py

It rewrites every `*.csv` here (including `manifest.csv`) from the PDF. The
extraction is deterministic; a rerun that changes a number means the PDF changed.
