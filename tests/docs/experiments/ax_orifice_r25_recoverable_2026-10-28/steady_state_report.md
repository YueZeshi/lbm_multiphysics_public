# Orifice flux run — final steady-state report

- Final step: 400,000; simulated time 41.6667 s; 23.75 estimated transit times. Fresh native-f32 run from step 0.
- Provisional screen (late 30,000 steps, 370,000–400,000; 3.125 s): **PASS**. Maximum absolute per-section reference-density-weighted flux drift = 0.0070585%; global rho inventory change = +0.0070127%; both below the 0.5% thresholds.
- Cell-centered axisymmetric reference-density-weighted flux at z=5, 10, 20, 30, 45, 60, 75, 90, 105, 115 mm respectively (mL/min): 81.980286, 81.995521, 82.018045, 82.037560, 82.104268, 82.153655, 82.216142, 82.270263, 82.343829, 82.392636.
- Volume-flux counterpart at those sections (reference mL/min): 81.921851, 81.940583, 81.985615, 82.017667, 82.091306, 82.143739, 82.208723, 82.265310, 82.341349, 82.391821.
- Axial endpoint delta for the mass-reference diagnostic: 0.412350 mL/min, about 0.503% of the 5 mm value. The repeatable ~0.5% section bias persists despite very small late-window temporal drift: near-steady does not imply exact cross-section equality.
- These are macro cell-centered continuum sums, not exact population-link fluxes. `mass_ref_ml_min` uses lattice reference density and is not calibrated physical kg/s.

See [`orifice_flux.png`](orifice_flux.png), [`flux_final.csv`](flux_final.csv), [`flux_history.json`](flux_history.json), and [`branch_checkpoint.npz`](branch_checkpoint.npz) in this output directory. The experiment setup and interpretation are documented in `tests/docs/experiments/ax_orifice_r25_long_run_2026-10-28.md`.
