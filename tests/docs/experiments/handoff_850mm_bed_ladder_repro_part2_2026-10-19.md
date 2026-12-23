# Handoff Ladder Reproduction — Quartz-Wool / Biomass / Quartz-Wool 850 mm Tube
# Date:  (session continuation; see also tests/docs/experiments/handoff_850mm_bed_ladder_repro.md for legs 1-3 early parts)
# Tree: develop @ 5a09c2565  (+ local fix/ax-fused-scalar-body-scatter-race for the ax TS scatter-race)

## 0. The handoff case and what "correct" means
- Handoff doc: _tmp/legacy_import/untracked_progress/docs/handoff_biomass_pyrolysis_simulation.md
  (3-phase ladder: flow-only / heat-ramp / Park pyrolysis; R=15 mm, L=850 mm axisymmetric tube;
   single biomass layer wrapped in quartz wool; 15 K/min ramp 300->800 K).
- Real matching config: configs/ax_bed_850mm_full.yaml (qz_up 407.5-422.5 / bio 422.5-427.5 / qz_dn 427.5-442.5 mm;
  R=15 mm, DX=2.276e-4, DT=2.62808e-4, nu_LU=0.0761, darcy qz 3.7e5 / bio 3.2e6, eps 0.95/0.40, rho 2200/600, u_in 0.02 m/s, outlet_pressure).
- The handoff doc's OWN named configs (configs/studies/packed_bed_biomass_*.yaml) do NOT exist in this repo; six of them were
  recovered from the old lbm tree commit 1948f7067 and copied into configs/studies/, but they are NOT the handoff sandwich
  (they use zone:ALL = the whole tube is one porous solid) AND DX=0.0002/DT=0.005 gives nu_LU=1.875 (far above BGK stability — CONTRIBUTING.md R20).

## 1. Leg 1 — plain flow (COMPLETE, PASS)
- 161700 steps = 1 residence time (42.5 s). Summary runs/ax_bed850_leg1/summary.json.
- A 3-layer d(rho) 2.5745e-2 vs predicted 3.3e-2 (-22%); B whole-domain 6.626e-2 vs 6.9e-2 (-4%); C u_cl/u_mean 1.99927 vs 2.0;
  D M_out/M_in 1.00125; E finiteness PASS (rho in [1.00000, 1.09539]). Matches archived devlog e--2.

## 2. Leg 2 — heat ramp (now reproducible AFTER two fixes)
### 2a. Defect found in the handoff case itself
- src/LBM/app.py defaults thermalSolid exchange to h_sav = exchangeCoef*exchangeSurface = 1*1 = 1 (no exchange).
- The REAL config configs/ax_bed_850mm_leg3_pyrolysis.yaml declares NO exchangeSurface/exchangeCoef => h_sav bio = 1.0.
  => the gas↔solid exchange path that is the ONLY way heat enters the solid (the wall ramp is on thermalFluid, not thermalSolid)
  is effectively dead. The bed cannot heat. (The repo's own calibration in configs/qz_wool_biomass_bed_2d.yaml uses
  qz 100/100, bio 468/8 — which I borrowed for the corrected configs.)
### 2b. Real solver defect found and FIXED (separate from the config bug)
- The perf fusion (commit 2c82c691) merged reset_scalar_G + step_ab_scalar_sources into one ndrange loop in
  src/LBM/LBM_ax/_step_sources.py _fused_scalar_body. The loop zeroes TF_G_comp/TS_G_comp/sp_G_comp for THIS cell then
  SCATTERS into neighbour cells => a neighbour processed earlier had streamed a population into this cell, then this cell's
  zero-fill WIPES it => scatter race => the TS (solid temperature) front is FROZEN (was stuck at 300.000 everywhere).
- Proof: pre-fusion tree (99d9377f) = ratio 1.0 (0% loss); current fused = ratio 0.78 (22% loss, q1/q2 lost).
  Gate tests/axisym/test_ax_conduction_analytic.py FAILS on current tree (RMS 0.418 vs 0.06), passes pre-fusion.
- My fix (branch fix/ax-fused-scalar-body-scatter-race): keep fused body + add separate _zero_scalar_G kernel + host
  _zero_then_step_scalar_sources. Upstream gitee/develop 8c222cd37 fixes the SAME bug by reverting the fusion (conflicting strategy).
### 2c. Geometry clarification from the user (m02200/02208/02211/02218)
- Biomass CENTRE is at z=0.425 m; quartz wool on BOTH sides (qz_up 0.4075-0.4225, bio 0.4225-0.4275, qz_dn 0.4275-0.4425).
  Total Lz = 0.850 m. The real configs/ax_bed_850mm_leg3_pyrolysis.yaml geometry is CORRECT (verified wallSolid=0.600).
- The wall row i=nr-1 has solid=0 when the cylinder radius is exactly the domain radius at coarse DX; heat still enters via
  TF->exchange (the real config works this way; my earlier "wallSolid=0" panic was a red herring).
### 2d. Radiation ramp already supported (m02227)
- radiationProperties.type: ramp {start, rate, unit, end} is already wired (loader appends ('Tambient',None,start,rate,end);
  runner.py applies to lb.TS.Tambient[None]). The user's "管式炉不断升温" request needs only setting type: ramp in the config.
### 2e. Stability gotcha
- At DX=1e-3 (DT=5.0733e-3) the lattice Mach number Ma = u*dt/dx = 0.02*5.0733e-3/1e-3 = 0.1015 -> the porous bed
  DIVERGES to NaN/1e-12 by ~step 15k. The proven-stable coarse resolution is DX=5e-4 (DT=1.2683e-3, Ma=0.051), which the
  earlier Leg2 rerun used for 157700 steps without issue. Corrected configs rebuilt at DX=5e-4.
### 2f. Corrected configs + runs (IN PROGRESS at time of writing)
- configs/ax_bed850_leg2_corrected.yaml (heat-only) and configs/ax_bed850_leg3_corrected.yaml (pyrolysis):
  DX=5e-4, DT=1.2683e-3, endTime 600 s, TF wall ramp 15 K/min 300->800, radiation type: ramp 15 K/min 300->800,
  exchangeSurface/Coef borrowed (qz 100/100, bio 468/8). Driver scripts/experiments/run_ax_bed850_corrected.py.
- Early short runs (5k steps) confirmed: bed heats via TF->exchange (TS axis/mid 300.3/300.32 K @ 25 s, h_sav bio=3744).
- Long runs (473000 steps = 600 s) launched in background; bed-heating + (leg3) ignition expected. See runs/ax_bed850_leg2_corrected/
  and runs/ax_bed850_leg3_corrected/.

## 3. Leg 3 — pyrolysis (machinery validated; ignition needs hotter bed)
- Driver bug fixed: ax stores FIX species (wood/intermediate/char) in lb.sp_FIX_S, others (N2/tar/syngas) in lb.sp_S;
  lb.specieName is the global order, so a name->field map must use lb.species_objs[].FIX (solver init is correct).
- Early run (157700 steps=200 s): wood 1.80e5->1.80e5 (k(300 K)=3.4e-16 dead), char 1.9e-20, tar ~9.5e-11, TF_max=300,
  TS_max=350 K. VERDICT: the Park-3 kinetics machinery WORKS (init, FIX/non-FIX storage, reactions wired, mass conserved,
  finite) but NO conversion because the bed never reached the ignition range (~700+ K; at 800 K k(M1)=4.34/s).
- The 200 s window only reached 350 K (would need ~33 min at 15 K/min to hit 700 K). With the corrected config (exchange on,
  ramp to 800 K, 600 s run) the bed should cross into ignition; the long leg-3 run above tests that.

## 4. Open items
- [ ] Confirm the DX=5e-4 long corrected runs: bed reaches ignition temperature and wood converts (leg3); bed heats monotonically (leg2).
- [ ] Decide old-lbm migration (m01951/m01988): merge whole gitee/develop vs cherry-pick 85 commits;
  adopt-upstream-revert (8c222cd37) vs keep-my-fused-fix for the ax scatter-race.
- [ ] The handoff config itself should be patched to add exchangeSurface/exchangeCoef (h_sav=1 is a real defect).
