# Axisymmetric pyrolysis LBM: gas-phase mass-conservation repair (2026-12-02)

> Evidence report.  All numbers below come from a **2 mm, 100 s, T879, single-pass**
> diagnostic arm and are **not** paper numbers, not p3 validation, and not performance
> data.  Code state: branch `develop`, base `a8f1e1ee` (working tree patched as listed
> below).  The archived paper results were produced by the pre-fix code; they must not
> be silently re-labelled as mass-conservative results.

## 1. Symptom and root causes

The archived `radprobe_dx20` diagnostic (T879, 100 s) gave a total-gas budget residual
of `-9.28e-4 kg`, i.e. **117% of the solid mass loss** `P = 7.923e-4 kg`.  The
product-gas (tar + syngas) budget was already closed to `8.7e-4 P`.  Two independent
bookkeeping errors were identified:

1. **Scalar carrier / boundary mismatch.**  `sp_S` stores the mass fraction
   `Y_k`, while the D2Q5 scalar lattice transports `phi_k = rho_lat * Y_k`.
   The fixed-value and open-z boundary reseeding wrote `Y_k` directly into `g_comp`,
   injecting too little `phi` whenever `rho_lat > 1`.  This is a sink of inert
   carrier mass, visible as `sum_k Y_k` falling from 1.0 to 0.888 while `rho_lat`
   rose to about 1.065 in the unfixed checkpoint.
2. **Two different physical-to-lattice conversion factors.**  The flow source used
   `rho_ref = P0/(R T_ref)` (constant, 1.10467 kg/m3 at 305 K), while the species
   source used `_ax_conc_lam = rho_phys/rho_lat = P0/(R T_f)`.  With `T_f` far from
   `T_ref`, the same physical release produced two different lattice source
   magnitudes in the continuity and species books.  Product gas happened to stay
   nearly closed because its source and boundary flux shared the same path; the
   inert carrier did not.

## 2. Kinetic-theory basis and CE expansion

For a conserved scalar `phi = rho Y_k`, a D2Q5 lattice Boltzmann update with source
`S_i` recovers, by Chapman--Enskog expansion to first order in the Knudsen number,

```
partial_t phi + div(phi u) = div(D grad phi) + S + O(dt^2, Ma^2),
D = c_s^2 (tau - 1/2) dt.
```

The source moments required at second-order accuracy are

```
sum_i S_i = S,        sum_i c_i S_i = S u + O(u^3),
```

which is the Guo discrete-forcing form (Guo, Zheng & Shi, Phys. Rev. E 65, 046308,
2002); the consistent reactive-mixture model of Sawant, Dorschner & Karlin
(J. Fluid Mech. 941, A62, 2022) uses the same moment conditions for species source
terms.  In the low-Mach limit, the pressure is thermodynamically nearly uniform and
the incompressible-limit thermal model of He, Chen & Doolen (J. Comput. Phys. 146,
282--300, 1998) separates the hydrodynamic pressure from the thermodynamic density.
For the mass ledger that means the **conversion from physical mass to lattice
carrier may be frozen at a reference state**, provided the frozen factor is used in
both the flow and species books.  Temperature still enters the kinetic rates,
heat capacities and radiation; only its feedback on the mass-source conversion is
suppressed.  This is a model assumption, not an identity: it is not claimed that
`rho_phys(T) = rho_ref` everywhere.

Axisymmetric finite-volume consistency requires the discrete update to satisfy

```
sum_cells (phi^{n+1} - phi^n) V_cell
  = dt [ sum_faces phi_f u_f A_f + sum_cells S_cell V_cell ],
V_cell = 2 pi r_i dr dz,   A_z = 2 pi r_i dr,   A_r = 2 pi r_{i+1/2} dz.
```

The present ring sampler uses `2 pi r_i dx^2` per unit axial length with
`r_i = (i+1/2) dx`, which is the same measure as the solver.

## 3. Code repair

`src/LBM/LBM_ax/_chemical.py`

- added `_ax_mass_lam(lbm,i,j)`: returns `_p_rho_g_ref = P0/(R T_ref)` when
  `flowProperties.gasState.sourceDensity: fixed`, otherwise the original
  `_ax_conc_lam`.  Archived configurations are therefore unchanged by this branch.
- `Reaction.update_dS` now writes non-FIX species source as
  `total_dS_non[ni] / lam_book`.  Kinetics still use `_ax_conc_lam`.

`src/LBM/LBM_ax/_step_sources.py`

- `_open_z_scalar_missing` calls for the axis/outlet corners and radial faces now
  pass `rho * sp_S` instead of `sp_S`;
- fixed-value wall/inlet/outlet reseeding now passes `rho * sp_bc_val`;
- `init_scalar_g_from_S` now seeds with `rho * sp_S`.

`configs/park3_ax3r_masscons_2026-12-02/T736_p3_mcons.yaml`

- copy of the p3 T736 case with only
  `gasState: {sourceDensity: fixed, sourceTRef: 305.0}` added.  The full p3 arm
  has **not** been rerun; its published numbers remain from the archived code.

## 4. Controlled diagnostic

Derived, gitignored arm config: `configs/_masscons_fix_dx20_100s.yaml`
(dx = dz = 2 mm, dt = 10 ms, 100 s, T879, band deposition, one pass).
Checkpoints every 5 s; diagnostic script `_tmp/masscons_budget_check_fix.py`
(gitignored, to be promoted if the arm is repeated on another machine).
Physical mass per total volume is `lam0 * phi` with
`lam0 = 100000/(296.802*305) = 1.10467198 kg/m3`; face velocity is
`u_z = v_lu * dx/dt`; time integrals use the trapezoidal rule over the 21 frames.

| Arm | solid loss P (kg) | total-gas residual (kg) | \|res\|/P | product-gas \|res\|/P |
|---|---|---|---|---|
| archived code | 7.923135e-4 | -9.278601e-4 | 1.171 | 8.69e-4 |
| repaired code | 7.923137e-4 | +1.800182e-5 | 2.27e-2 | 3.19e-3 |

Repaired arm details: total gas `dM = 8.976815e-5 kg`, net face flux
`in - out = -7.205474e-4 kg`, expected `dM = 7.176633e-5 kg`; product gas
`dM = 3.426415e-4 kg`, net face flux `-4.521974e-4 kg`, expected
`3.401163e-4 kg`.  The remaining 2.27% comes from cell-centre face values without
reconstruction, 5 s checkpoint spacing and the missing axisymmetric species
boundary ledger; it is a diagnostic residual, not a benchmark result.

Verification:

- `python -m py_compile src/LBM/LBM_ax/_chemical.py src/LBM/LBM_ax/_step_sources.py`: pass;
- `python -m cli -c configs/park3_ax3r_masscons_2026-12-02/T736_p3_mcons.yaml --check-config`: PASSED;
- targeted axisymmetric suite: **17 passed, 1 failed**.  The failure is
  `TestTheSwitchesAreGone.test_no_shipped_config_declares_them`, caused by the
  user's untracked `configs/ax_qz_biomass_three_layer_pyrolysis*.yaml` files,
  which declare retired switches.  None of those files were touched here.

## 5. Boundaries of the claim

- The repair fixes the two **bookkeeping** defects that made the total-gas ledger
  fail on a short coarse arm.  It does not establish conservation on the p3 grid,
  at full duration, or with radiation multi-pass settings.
- The frozen conversion factor is a low-Mach modelling choice for the mass book.
  Temperature dependence of kinetics and heat transfer is retained.  A fully
  thermodynamically consistent variable-density reactive mixture model
  (Sawant et al. 2022) would require evolving partial densities and a pressure
  projection; that is a larger change and is not claimed here.
- No number in this report may be transferred to `data/facts.yaml`, the paper
  figures, or the response letter without a full p3 rerun and a new fact id
  bound to a committed code state.
