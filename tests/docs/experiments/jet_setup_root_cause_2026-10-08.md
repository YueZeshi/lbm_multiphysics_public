# Where the problem with the jet setup was: a 1-cell wall channel, and the geometry rasteriser's blind row

Date:.  Branch `develop`.
Instruments: `scripts/experiments/jet_setup_diagnosis.py`,
`jet_inlet_nan_locator.py`, `jet_inverted_plate.py`;
`jet_inlet_blocking_probe.py` (plate sizing corrected).

## 0. Answer in one line

**The orifice plate could never reach the tube wall, because the ax geometry rasteriser
covers only `nr-1` of the field's `nr` radial rows.  The uncovered row was a 1-cell
annular channel along the wall running the whole length of the plate; with the annulus
blocked at the inlet face the inlet BC drove that single cell at `u_jet`, and the
resulting wall-hugging sheet jet blew the pressure up.  Building the plate with `invert`
instead of a zone fixes it, because `invert_solid` flips the FIELD rather than
rasterising geometry.**

## 1. The measurement that found it

`jet_setup_diagnosis.py` printed the plate's coverage directly:

```
T2  arm B, OPEN tube downstream (no bed)
    grid 301x240  DX=0.0500 mm   domain r = 0..15.0500 mm, plate r = 1.0..15.0 mm
    outermost row (r=15.0250 mm): solid at 0/240 z-planes  <-- THE PLATE DOES NOT REACH THE WALL
    row 300 (r=15.0250 mm): solid at z=1.5mm = 0
    row 299 (r=14.9750 mm): solid at z=1.5mm = 1
    6000  NON-FINITE at (r=0.0250 mm, z=0.0000 mm)
```

The bed variant failed *faster*, so the sudden expansion was never the cause.

## 2. Why the plate could not reach the wall

Pushing the plate's outer radius out had NO effect at all.  Measured, plate requested to
`Lr + 5 mm` in every case:

| `Lr` | `nr` | built `nr*dx` | plate measured to | uncovered |
|---|---|---|---|---|
| 15.00 mm | 301 | 15.050 mm | row 299 (r=14.9750 mm) | **1** |
| 15.20 mm | 305 | 15.250 mm | row 303 (r=15.1750 mm) | **1** |
| 15.50 mm | 311 | 15.550 mm | row 309 (r=15.4750 mm) | **1** |
| 16.00 mm | 321 | 16.050 mm | row 319 (r=15.9750 mm) | **1** |

The uncovered count is **1 regardless of `Lr`**, and the plate's inner edge lands on
row 20 (`r = 1.000 mm = R_NOZ`) rather than on a cell centre.  Two conclusions:

* the rasterisation is **NODE-based** (`r = i*dx`) while the field is **CELL-CENTRED**
  (`r_field = (i+0.5)*dx`) -- the same half-cell convention split the repo already
  documents for IBM (`_support_origin` / `_node_position` by `ti.static(self._is_ax)`);
* the geometry grid has **`nr-1` rows**, so **field row `nr-1` can never be covered by
  any zone**, no matter how far the zone is extended.

This is a solver-level property, not a config mistake.  It is also invisible in the
usual checks: `compileall` passes, the mask "looks right" (the plate spans r 1..14.975 mm,
which reads as correct), and the failure only appears as an unexplained NaN downstream.

## 3. The workaround, and why it works

`invert_solid` flips the WHOLE FIELD (`solid`, and `wall_mask` in lockstep) rather than
rasterising geometry, so it reaches row `nr-1`.  Build the plate as the **complement of
two concrete zones**:

```
bore        cylinder r < R_NOZ, all z            -> concrete
downstream  ANNULAR box r in [R_NOZ, r_far], z > 3.5 mm  -> concrete
invert      -> complement = (r >= R_NOZ) AND (z <= 3.5 mm)
             = the plate AND the blocked annulus upstream of it, INCLUDING row nr-1
```

Measured at 40 cells, 32 812 steps:

```
outermost row (r=15.0250 mm): solid at 240/240 z-planes   <-- CHANNEL CLOSED
solid at z=0.5mm: rows 300..300   (r 15.025..15.025 mm)
solid at z=2.2mm: rows 20..300    (r 1.025..15.025 mm)    <- the plate
solid at z=5mm:   rows 300..300
inlet face open cells = 20/301  (r <= 0.9750 mm)          <- the bore only
```

and the run:

```
 9000  |v|max 0.03927  rho 0.9990..1.0308
20000  |v|max 0.03916  rho 0.9989..1.0305
32812  |v|max 0.03918  rho 0.9990..1.0306
SURVIVED 32812 steps
```

`|v|max` holds in a 0.03909..0.03927 band and `rho max` in 1.0304..1.0309 for the last
24 000 steps.  **The arm that used to blow up at step 6000 now runs clean.**

## 4. Two failed attempts on the way, both instructive

* **Three zones instead of two.**  Adding a third zone covering `z < Z_LO` made the
  annulus *upstream* fluid again, so `inlet face open cells = 300/301` -- the whole face
  open while the face velocity was `u_jet`, i.e. 225x the correct flux, and NON-FINITE
  at step 1000.  **The upstream annulus must stay solid, and that comes free from the
  two-zone complement.**
* **Cylinders instead of annular boxes** for the downstream zone: a cylinder of radius
  `r_far` also covers the bore, and `add_solid` sums occupancies, so `1 + 1 = 2` raised
  `ValueError: solid fraction must remain in [0, 1]`.  An annular box never covers the
  bore and needs no hole cut.

## 4b. The leak did NOT bias the angle -- it was purely a stability defect

Measured with the plate closed versus the leaky plate, same Re, same u_lu:

| cells/nozzle | leaky plate | closed plate | difference |
|---|---|---|---|
| 40 | 8.92 deg | **9.01 deg** | +0.09 |
| 80 | 7.45 deg | **7.52 deg** | +0.07 |

**So every earlier angle result STANDS.**  The 1-cell channel destabilised the
blocked-annulus configuration but barely moved the fitted cone: the leak was a
wall-hugging sheet of a few percent of the flux, and the angle is set by the jet core.

That also means the convergence conclusion is untouched -- 9.01 and 7.52 at 40 and 80
cells against the leaky 8.92 and 7.45, so 	heta_0(80) stays at ~5.9-6.0 deg against the
free-jet 5.7.

**What the leak DID cost:** it made the physically-correct configuration unusable, which
is why the 1 mm plenum had to stay.  With the channel closed the blocked-annulus inlet
runs clean at both resolutions, so the plenum is no longer forced -- it is now a choice,
and the physically-right arrangement is available.

## 5. Registered: the rasteriser's missing row is a solver defect, not a workaround target

The workaround makes the jet setup work; it does not fix the underlying property.  A zone
in ax **cannot** cover the outermost radial row, and any configuration that needs a solid
at the tube wall will silently have a 1-cell channel there.  Candidates for the fix are
(a) rasterising on cell centres so the geometry grid matches the field, and (b) making the
geometry grid `nr` rows rather than `nr-1`.  Either changes the occupancy of every ax
config that has geometry at the outer wall, so it needs a bit-level A/B across the ax case
corpus (`scripts/audit_ax_cases.py`) plus the OF anchors.  **Not started.**

Also worth recording: the same half-cell split is the reason the plate's inner edge lands
on `r = R_NOZ` as a node rather than a cell centre, which is why the measured bore radius
comes out as 0.975 mm on one side and 1.025 mm on the other depending on which side is
read.  The IBM code already handles this with `_support_origin` / `_node_position`
dispatch; the geometry rasteriser does not.
