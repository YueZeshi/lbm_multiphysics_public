# 3D round-jet cross-check: blocked, and the three tooling limits that block it

Date:.  Branch `develop`.
Instruments: `scripts/experiments/jet_3d_crosscheck.py`,
`jet_3d_no_flow_diagnostic.py`, `jet_3d_subtract_trace.py`,
`jet_3d_inlet_bc_check.py`; config `configs/studies/jet_3d_round_orifice.yaml`.

## 0. Where this stands

The user asked "is the flux conserved? check with a 2D or 3D jet".

* **The flux question is ANSWERED** (`jet_mass_flux_check.py`): the MASS flux
  `Sum(rho*u_z*A)` is flat at 1.000 +- 0.4 % while the VELOCITY flux `Sum(u_z*A)`
  carries a steady 1.4 % offset.  That offset is the density change across a 225x
  contraction in a weakly compressible scheme -- correct physics, not a defect.  The
  3.3 % in the earlier visualisation was the 0.1 s filling transient decaying onto
  that same 1.4 %.
* **The 3D cross-check did NOT complete.**  It is blocked by three limits of the
  geometry/role tooling, each diagnosed below by measurement.  This is a tooling
  report, not a solver verdict.

## 1. Why 3D and not 2D

The 2D solver is Cartesian, so its "jet" is a PLANAR slot jet, and a planar jet
spreads at `d(delta)/dx ~ 0.10-0.11` against a round jet's `~0.084-0.094`.  Comparing
a round ax jet against a planar 2D one would measure the geometry, not the solver.

## 2. Blocker A: `module.porous_media: false` silently ignores `poro` entries

`_load_solid_ic` dispatches on the entry type, and for `poro` with the module off:

```python
elif solidType == "poro":
    logger.warning("initialCondition.solid entry type 'poro' ignored: "
                   "module.porous_media is false -- no porous/physics fields loaded")
```

The entry is dropped.  Measured with a traced loader, with the box fill declared as
`poro` and `porous_media: false`:

```
SUBSTRACT zone='bore': before min=0.000000 max=0.000000
    occupancy nonzero=1756400 max=1.000000
    after  min=-1.000000000 max=0.000000000  below0=1756400
RAISED: solid fraction must remain in [0, 1]
```

`solid` is 0 everywhere before the first subtract, so the subtract drives it to -1 and
`add_solid` -- which is STRICT, `if np.any(s < 0.0) or np.any(s > 1.0)` with no
tolerance -- raises.  **The ValueError is a downstream symptom of a silently dropped
zone, and the warning that says so is in the stream.**

**This is the SECOND time this line of work has hit this trap** (the ax flange was the
first), and both times the loader's warning was present and filtered out of the
captured output.  Lesson recorded: read the warnings, not only the numbers.

With `porous_media: true` the same config loads cleanly:
```
SUBSTRACT zone='bore': before min=1.000000 max=1.000000
    after  min=0.000000000 max=1.000000000  below0=0 above1=0
SUBSTRACT zone='hole': before min=0.000000 max=1.000000
    after  min=0.000000000 max=1.000000000  below0=0 above1=0
loaded cleanly
```

## 3. Blocker B: `concrete` poisons `wall_mask` irreversibly

`set_geometry_roles` is ACCUMULATIVE:

```python
current_wall = np.asarray(self.wall_mask.to_numpy(), dtype=np.float32)
current_wall = np.maximum(current_wall, wall)
```

`wall_mask` can only grow.  `_load_substract_solid` subtracts from the `solid` FIELD
only -- it does not clear the wall ROLE.  So a `concrete` entry on any zone that
covers fluid sets `wall_mask = 1` there permanently.

Measured with `concrete` on the box fill (the first version of the config):

```
solid    : nonzero=720944/2250000   max=1.000     <- the field is CORRECT
wall_mask: nonzero=2250000/2250000  max=1.000     <- the ROLE is the whole domain
```

and the 3D evolution guard reads BOTH:

```
_evolution.py:623   if self.wall_mask[i] < 1 and self.solid[i] < 1:
```

so every cell was skipped and **no flow entered**: `Q(z)/Q(0) = 0` at every station
past the inlet, with `peak uz` equal to the inlet value, while the `solid` field
looked perfectly right.  `invert_solid`'s own docstring names this failure:

> "`wall_mask` ... must be flipped in lockstep: block activation and the evolution
> guards read `wall_mask >= 1 or solid >= 1`, so leaving it pre-invert freezes the
> flow in the inverted bore (**silent dead field**)."

**Consequence for an orifice plate:** the hole cannot be punched.  `concrete` on the
plate correctly sets `wall_mask` on the plate AND on the hole, and `substract` cannot
take it back -- so the hole stays blocked.  **A `concrete` plate with a hole is not
expressible.**

## 4. Blocker C: `poro` with `porosity: 0` as a solid is unstable

The route that does work for masking (`poro` sets `solid = 1-eps` WITHOUT touching
`wall_mask`, so `substract` can cut) fails dynamically.  With `porosity: 0.0`:

```
after  50 steps  |v|max = 4.3880e-04
after 300 steps  |v|max = 3.0000e-01      <- the 0.3 velocity clamp
peak uz per 10th z: 0.008 0.300 0.299 0.240 0.051 0.047 0.053 0.110 0.188 0.275
```

and the inlet BC is NOT the cause -- checked directly, 50 steps in:

```
face order [left, right, down, up, forward, back]
  4 forward  bc=1    5 back  bc=2
z-min plane, component-wise:  x 9.87e-08   y 1.06e-07   z 8.8904e-05
expected inlet u_lu = 8.8842e-05
```

so the face carries exactly the configured value.  The blow-up is between step 50 and
step 300, and the mechanism is that the porous equilibrium carries `rho*u*u/eps`,
which diverges as `eps -> 0` -- the same thing the solver warns about:

> "The porous equilibrium carries the advective stress rho*u*u/eps, so a body at
> eps_min=0.01 is 100x more advective than the same flow at eps=1 ... This window is
> calibrated only for eps <= 0.1"

So the two masking routes are mutually exclusive: `concrete` gives a stable wall but
an unpunchable plate, and `poro eps=0` allows the punch but is unstable.

## 5. What would unblock it

Either of:

1. **Booleans in the geometry** (a ring = a cylinder minus a cylinder), so the plate
   can be a zone that never covers the hole -- then `concrete` is safe and stable.
2. **A way to clear `wall_mask`**, e.g. making `substract` subtract from the ROLE as
   well as the field, or giving `set_geometry_roles` an assign mode.  Note that
   changing the accumulation semantics would alter every existing config that relies
   on it, so it needs a flag rather than a silent change.
3. **A dedicated `wall` zone type** that sets `solid = 1` and `wall_mask = 1` and can
   be subtracted, i.e. merging the two mechanisms that are currently split.

Registered, not started.  The ax-side questions this was meant to cross-check are
already answered from the ax side: the angle is a solver discretisation error
(converged in neither DX nor `u_lu`, with the effective-Re check ruling out geometry
and bookkeeping), and the flux is conserved as a MASS flux.

## 6. What was verified on the way, so the work is not lost

* The 3D mask CAN be built correctly: `solid max = 1.000`, `wall_mask max = 0.000`,
  plate solid fraction 0.9966 at z = 1..3.5 mm (= 1 minus the 1 mm hole's area share),
  0.2194 outside it, **axis open at 100/100 z-planes**.
* The 3D inlet BC imposes exactly the configured value (8.8904e-05 against 8.8842e-05)
  on the `forward` face with a z-component, and `back` is the pressure outlet.
* `add_solid` is strict with no tolerance, so any geometry that overlaps by even one
  f32 ulp raises -- which is why a plate at the bore's radius needs the voxelisations
  to match exactly, and why the 1-cell gap in the alternative version was fatal
  (it became the dominant flow path and drove the clamp).
