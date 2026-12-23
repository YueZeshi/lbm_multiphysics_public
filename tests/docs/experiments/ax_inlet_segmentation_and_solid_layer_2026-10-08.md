# Spatially varying inlet BC: what exists today, and what a solid layer at the inlet does

Date:.  Branch `develop`.
Instruments: `scripts/experiments/jet_inlet_plenum_probe.py`,
`jet_inlet_blocked_annulus.py`, `jet_inlet_nan_locator.py`.

Asked: can the boundary condition support several segments with different velocities and
different BC types per region?  Or, for a jet, put a solid layer at the inlet so only a
few cells take inflow.

## 1. The solid-layer route is SUPPORTED TODAY, and it is the same thing as segmenting

`LBM_ax/_flow.py::apply_flow_BC` already skips solid face cells:

```python
for i in range(self.LBM.nr):
    for face in ti.static([2, 3]):
        # Do not stamp inlet/outlet equilibrium into solid-bearing face
        # cells; doing so pumps sealed porous wall/plate cells (rho
        # blow-up, thin_layer_tube §2.2). Guard restored after
        # 249903ab dropped it as a large-refactor casualty.
        j = 0 if ti.static(face == 2) else self.LBM.nz - 1
        if self.LBM.solid[i, j] <= 0:
            self._z_flow_bc_point(face, i)
```

The comment is worth reading: the guard existed, was dropped as a refactor casualty in
`249903ab`, and was restored.  The failure mode it prevents is named there -- sealed
solid-bearing face cells being pumped to a rho blow-up.

**So "put a solid layer at the inlet and let only a few cells take inflow" already works
as a mechanism**, and it is equivalent to a segmented inlet: the solid decides WHERE the
inflow is, and the single face velocity applies only to the cells that are not solid.
**A spatial inlet profile is available geometrically, without a new BC type.**

What is NOT available is a different velocity PER SEGMENT: `bc_v[face]` is one vector per
face (`_io.py:2269`), so two open segments on one face share one velocity.  The solid
layer covers the common case (one jet inside a blocked annulus) but not, say, a
multi-nozzle plate with different flows.

## 2. And measured, the solid-layer route BLOWS UP -- located, not guessed

`jet_inlet_nan_locator.py`, 80 cells/nozzle, Re 12.5, face at `u_jet`, annulus blocked
from z = 0:

```
   step    |v|max     rho min      rho max    uz@face    uz@hole
   4400   0.03896     0.99718     3.4978e2   0.020000   0.038115
   7600   0.08295     1.00000     1.5112e4   0.020000   0.036301
   9000   0.27202     0.98125     7.8478e4   0.020000   0.036975
   9600   0.29825     0.67236     1.5899e5   0.020000   0.037648
   9800   NON-FINITE
     first non-finite at (i=465, j=140) = (r=11.6375 mm, z=3.5000 mm)
     solid there = 0.000      rho there = 1e-12 (the EPS floor)
     finite rho max = 1.9431e+36
```

Three readings from that:

* **The inlet BC is doing the right thing.** `uz@face` is pinned at exactly `0.020000`
  for the whole run and `uz@hole` sits at 0.038 -- the face is driven at `u_jet` and the
  hole is the only open path, so the guard works.  The BC is not the failure.
* **It is a PRESSURE blow-up, not a velocity one.** `rho max` grows exponentially
  (1 -> 3.5e2 -> 1.5e4 -> 1.6e5 -> 1.9e36) while `rho min` stays at 1.0 until the very
  end, and the velocity only reaches the 0.3 clamp as a consequence.
* **The first non-finite cell is at the plate's DOWNSTREAM EDGE**, `z = 3.5000 mm`, at
  `r = 11.6375 mm` -- in the sudden-expansion corner where the jet leaves the 1 mm bore
  into the 15 mm tube.  The solid neighbourhood confirms the plate ends exactly there
  (`z=3.450` and `z=3.475` are solid, `z=3.500` onward are fluid).

So the mechanism is the **sudden expansion downstream of the orifice**, not the inlet
arrangement.  It is the same corner the plate has always had; what changes is the
approach: with the annulus blocked from z = 0 the entire flux arrives through the bore
at `u_jet` and dumps into the expansion, whereas with the plenum the approach is spread
over the full face and gentler.

**That is a stability property of the expansion at this Re and resolution, and it needs
a solver-level fix (or a finer grid there), not a config trick.**  Registered below.

## 3. What this means for the two options asked about

| option | status |
|---|---|
| **solid layer at the inlet, inflow only through the open cells** | **mechanism exists today** (`apply_flow_BC` guard); measured to blow up at the downstream expansion corner, for a reason unrelated to the inlet |
| **different velocity per segment on one face** | **NOT supported** -- `bc_v[face]` is one vector per face |
| **different BC TYPE per segment on one face** | **NOT supported** -- `bc[face]` is one enum per face |

The solid-layer route is strictly the cheaper of the two and covers the jet case.  The
segmented-velocity route would additionally cover multi-nozzle plates, and would need
`bc_v` promoted from one vector per face to a per-cell field, plus a loader syntax and a
config-validator entry -- a real feature, not a patch.

## 4. Registered development items

1. **The sudden-expansion pressure blow-up.**  Located at `(r, z)` = the plate's
   downstream edge, `rho max` exponential, `rho min` at 1.0 until collapse.  Not
   diagnosed further: candidates not yet separated are the porous fields left in the
   `poro porosity 0` throat (`coefDarcy` / `porous_fraction` are written even where
   `solid = 1`), the corner's missing NEES treatment, and simple under-resolution of the
   shear layer at 80 cells.  **This is what blocks the plenum removal**, so it is the
   item that matters.
2. **Segmented inlet BC** (`bc_v` per cell rather than per face), with a loader syntax
   and a validator entry, for multi-nozzle plates.
3. **Whether the radial-versus-axial orifice approach changes the emerging jet** --
   still unquantified from the previous report.

## 5. The current configuration is therefore the right one

The 1 mm plenum is the price of a face-uniform inlet, and of the two configurations
measured it is the only stable one.  The plenum's own cost is bounded and measured
(`jet_inlet_plenum_probe.py`): the flow reaches 90 % of `u_jet` at z = 0.75 mm, i.e.
before the plate starts at z = 1.0 mm.
