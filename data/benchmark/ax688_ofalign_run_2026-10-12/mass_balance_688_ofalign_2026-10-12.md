# ax 688 K — species mass closure, term by term ( run)

From `sampling_ax688_ofgeom_h300_ofalign/`, terminal values at t = 1200 s.

| term | value [kg] | share of m0 | source |
|---|---|---|---|
| m0 (initial wood) | 5.405555e-03 | 1.000000 | `wood_S_global_integral[0]` |
| wood left | 9.93e-15 | ~0 | terminal |
| intermediate | 2.865647e-06 | 0.000530 | terminal |
| char | 1.167180e-03 | 0.215922 | terminal |
| tar | 0.0 | 0 | terminal (all exported) |
| syngas | 1.304009e-07 | 0.000024 | terminal |
| **in-domain subtotal** | **1.170176e-03** | 0.216476 | sum of the five above |
| tar exported (outlet flux) | 3.536272e-03 | 0.654155 | ∫ `tar_outlet_flux` |
| syngas exported | 6.167105e-04 | 0.114075 | ∫ `syngas_outlet_flux` |
| **exported subtotal** | **4.152982e-03** | 0.768230 | |
| **accounted** | **5.323158e-03** | 0.984706 | |
| **residual** | **−8.2397e-05** | **−0.015243** | m0 − accounted |

## How to read the −1.52 %

This is **not** a clean statement of "mass is conserved" and it is **not** a claim of
a leak either. It is the residual of one particular accounting, and three terms are
known to be outside it:

1. **The N2 carrier's net throughput.** The run has `inlet` at 0.01 m/s and
   `outlet_pressure` at the far face; N2 enters and leaves in equal volume by design,
   but the *net* is not identically zero and there is no N2 outlet-flux channel in
   this config's sampling set. The two exported series are species-specific
   (`tar_outlet_flux`, `syngas_outlet_flux`), i.e. the products only.
2. **Ledger caliber.** The species fields are distribution-level (`Σ g / r`) while
   `global_integral` applies its own ring-volume weighting; the two are not asserted
   to be the same book, and the repo's own conservation audit separates them for
   exactly this reason.
3. **f32 accumulation** over 240 000 steps.

At 1.52 % this is well below the OF te10 gap (8.8 %) but far above a single-step f32
floor, so it cannot be quoted as "conserved". Deciding whether it is bookkeeping or a
leak needs the **带源账闭合门** (acceptance criterion 3, still unbuilt) with the N2
throughput added to the books. That gate is the only thing that can settle it.

## Intermediate really is finished

Worth stating separately because the yield plot is easy to misread: intermediate
**peaks** at 1.301415e-03 kg at t = 405 s and ends at 2.87e-06 kg, which is
**0.22 % of the peak**, with d/dt = −2.4e-08 kg/s at the end. So the second stage
(wood → intermediate → char) has run to completion, and char is a terminal value,
not a snapshot of a reaction still in progress.

Consequence for the yield comparison: the terminal solid yield is
`char + intermediate = 0.21645` of m0, against OF's 0.23018 — the gap is 6.2 %, and
it is not an artefact of reading char before its precursor finished.