# The current jet's flow field, drawn: closed plate, 40 vs 80 cells across the nozzle

Date:.  Branch `develop`.
Instruments: `scripts/experiments/jet_current_field.py` (run + dump fields),
`scripts/experiments/jet_current_field_figure.py` (draw, no solver).
Figures: `tests/docs/experiments/figs/jet_current_field_40c.png`,
`.../jet_current_field_40_vs_80.png`.

## 0. Answer in one line

**The flow field of the configuration that is now the physically-correct one -- orifice
plate built by `invert`, wall annulus CLOSED -- is drawn for the first time, at 40 and 80
cells across the 2 mm nozzle: `theta = 9.01` and `7.52 deg` measured off the fields drawn
here, reproducing `jet_setup_root_cause.md` §4b to the second decimal, with the
charged annulus and the 20-cell (40-cell at 80) inlet face visible in the mask itself.**

Every earlier field figure in the repository predates the fix and shows the LEAKY plate:
`jet_flowfield_40_vs_80_*` and `jet_visualisation_*` both call the `zone`-based `build()`
of `jet_inlet_blocking_probe`, whose plate cannot reach field row `nr-1`.

## 1. What each figure shows, and why that panel exists

| panel | what it is for |
|---|---|
| 全流场 \|v\|, log scale, solid drawn from the MEASURED mask | the plate and the now-closed annulus are *checked*, not assumed.  A leaky annulus would appear as a bright gap along the wall; the measured mask says `240/240` (40 cells) and `480/480` (80 cells) z-planes solid on the outermost row |
| 射流区 \|v\| + streamlines, both cone references | the jet core, the entrainment, and the recirculation the jet drives in the tube -- drawn, not described |
| u_z / peak, colour scale clipped to 30 % of peak | normalised to the peak, everything outside the 20-cell core is ~0.1 % of the scale and reads black, so the SPREADING is invisible.  The clip is stated in the title |
| u_r, symmetric scale at the 99th percentile | entrainment (fluid pulled toward the axis) versus the return flow; the full-range scale washed out |
| radial u_z profiles at 8 stations | spreading as curves rather than as a colour |
| r_1/2 with the fit window SHADED | the fitted cone is drawn only over `z in [4, 0.9*Lz] mm`, the window the angle measurement uses.  In the tail `r_1/2` is convex (`1.7 mm` at z=12 against the fit's `2.9 mm`), so a full-length straight line overstates the cone -- which is what earlier figures did |
| Q(z)/Q(0) and M(z)/M(0) | the flux budget, and the storage term below |
| \|v\|max and the rho band versus time | the steady-state evidence: `|v|max` in a 0.03873..0.04097 band over the last 24 000 steps |
| axial u_z on the axis | the potential core and the decay.  Measured peak on the axis: **0.1837 m/s at z = 2.50 mm** (40 cells) and **0.1798 m/s at z = 2.48 mm** (80 cells), i.e. `1.96 x u_jet` and `1.92 x u_jet` |

## 2. The two arms, measured

|  | 40 cells/nozzle | 80 cells/nozzle |
|---|---|---|
| grid | 301 x 240 = 72 240 cells | 601 x 480 = 288 480 cells |
| DX | 0.0500 mm | 0.0250 mm |
| steps / wall clock | 32 812 / 211 s | 65 624 / 935 s |
| outermost row (r = 15.025 / 15.0125 mm) | solid at **240/240** | solid at **480/480** |
| inlet face open (r <= 0.975 / 0.9875 mm) | 20 cells | 40 cells |
| **measured half-angle** | **9.01 deg** | **7.52 deg** |
| peak \|v\| | 0.03918 lu | 0.03836 lu |
| rho band (steady tail) | 0.9990..1.0306 | 0.9986..1.0438 |
| Q(last)/Q(0) | 1.3054 | 1.2921 |
| M(last)/M(0) | 1.2935 | 1.2792 |
| free round jet reference | 5.7 deg | 5.7 deg |

Both angles are bit-for-bit the values the root-cause report measured with
`jet_inverted_plate.py` (9.01 / 7.52), so the field drawn here is the field that was
measured, not a re-measurement that happens to look similar.

## 3. The one number here that is new: the along-z flux climb is a STORAGE term

Both arms climb ~29 % in `Q` and ~28 % in `M` between the inlet plane and `z = 12 mm` at
`t = 0.35 s`.  Commit `66e75940` retired this class of reading for the OTHER (plenum)
configuration: for an unsteady flow the difference in `M` between two stations equals the
rate of change of the mass stored between them, so it is a defect only if the total is NOT
changing.

The field dumped here gives the total directly, because the IC is uniform `rho = 1`:

* 40 cells: domain-mean `rho` over fluid cells = **1.000086** (+0.0086 % over the whole run);
* 80 cells: **1.000137** (+0.0137 %).

Turning that into a time-averaged storage rate and dividing by the inlet flux
(`2*pi*int r u_jet dr` over the open face) gives **0.50 % (40 c)** and **0.80 % (80 c)** of
the inlet flux.  So the 29 % difference between stations is an *instantaneous* oscillation
whose time average is under 1 % -- storage, not creation.  The finer grid reads the larger
storage, which is the same direction as the registered finding that the 20-cell arm damped
the recirculation the 40-cell arm resolves.

**Registered, not closed**: the decisive instrument for this (`jet_mass_storage_check.py`,
total domain mass versus time) was run on the PLENUM configuration, not on this one; what is
available here is the end-state density, i.e. one integral of the storage rate over the
run, not its time series.  A 29 % station-to-station spread is much larger than the ~1-3 %
the plenum arm showed, so the closed-plate configuration is worth the same instrument before
the number is quoted as "the same mechanism, just bigger".

## 4. Two instrument notes from drawing this

1. **The CJK font fails silently.**  Dropping the two `matplotlib.rcParams["font.sans-serif"]`
   lines (easy to do while rewriting the plotting function) renders EVERY label as a row of
   empty boxes while the script still prints "wrote ..." and exits 0 -- a purely visual
   failure that no exit code can see.  One render in this work did exactly that.  The script
   now prints the resolved font file on every run (`msyh.ttc` = correct, `DejaVuSans.ttf` =
   every label is a box), so the failure is visible in the log.
2. **A colour-scale suspicion was checked, not argued away.**  The far field of the `u_z`
   panel looked pale, which would mean the panel was mis-scaled.  Sampling the saved field
   says the far field is `3e-4..1e-3` of the peak (dark), and sampling the rendered PNG
   pixels against `inferno` confirms the dark colours.  The pale appearance is the preview
   re-encoding, not the figure.

## 5. Registered, not done

* The rasteriser's missing row is still a solver defect (`jet_setup_root_cause.md`
  §5): a zone in ax can never cover the outermost radial row.  The figure works around it
  with `invert`; nothing here fixes it.
* The storage audit of §3 on this configuration.
* Only `Re = 12.5`, `u_lu = 0.02`, `Lz = 12 mm`, 40 and 80 cells.  The cone is still not
  converged (see `jet_cone_angle_retraction.md`); the figure says so in its title.

## 6. Gates

`compileall src tests scripts` EXIT=0; `ruff check --isolated --select F821,E9 src tests
scripts` "All checks passed"; `_gbk_print_scan.py` on both new scripts: console-reachable
literals are GBK-encodable (0 hits).  Fields are dumped to `_tmp/jetflow/field_<tag>.npz`,
so the figures can be redrawn in seconds without a solver run.
