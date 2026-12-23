# LBM hourly review evidence: 3D NEE wall candidate

Current tree: `fix/ax-fused-scalar-body-kernel-nesting`, HEAD `c0be4389c2137b329fc796539c739475acb534a4` . This is a static-review note, NOT a reproduced defect report.

## Code facts

- In `src/LBM/LBM3D/_bchandler.py:511-528`, AB NEE applies zero-gradient density `rho[i,j,k] = rho[ni,nj,nk]` with no wall exclusion, then reconstructs all q=0..18 as `feq_bdy + f_nbr - feq_nbr`.
- `src/LBM/LBM3D/_evolution.py:1143-1150` runs NEE at the AB BC tail and then recomputes macro density as `sum_q f_q` in `sync_macro_from_f` (`:2113-2129`).
- The analogous 2D path excludes wall density stamping, reconstructs with the wall rho, then optionally adjusts population mass by `(rho_neighbor - sum_q f_q) * w_q` (`src/LBM/LBM2D/_bchandler.py:590-675`). Since `sum w_q=1` and `sum w_q e_q=0`, that correction changes zeroth moment but preserves first moment.

## Evidence and limit

Existing dated report `tests/docs/experiments/bc_implementation_audit_2d3d.md:75-118` records 3D mean-density drift +3.60e-06/step and +0.028 after 8000 steps, compared to near-zero 2D drift, but its HEAD is `7427cd0c`, not this tree. Therefore it is historical evidence only, not current-tree confirmation.

## Safe next experiment (not run because full fast suite still active)

Reuse `scripts/experiments/bc_f1_wall_branch_probe.py`, first with `--`-free 100-500 step adaptation or temporary local invocation outside tracked files; compare current baseline and isolated reference tree. Include static equilibrium zero-force control and forced Poiseuille case; record checkpoint `mean(rho)`, `sum_q f-rho` at both walls, min/max rho, wall velocity, total momentum and velocity profile. Compare NEE vs NEBB and ensure normalization is applied in a draft only. Do not patch dirty production source in place.

## Open

- No current-tree numeric A/B yet; do not label confirmed bug.
- Full fast pytest job `pwsh-f5f2f72fa30349b1` remains active without final summary.
- User workspace is heavily dirty; no source edits, merge, commit, or push made by this round.
