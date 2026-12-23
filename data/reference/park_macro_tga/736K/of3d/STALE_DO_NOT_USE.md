# ⚠️ STALE — 2026-09 build with two transport regressions. DO NOT USE.

This directory holds `porousGasificationFoam` output from the **2026-09-22** run,
whose build (`YueZeshi/porousGasificationFoam-openFoam8` @ `0b267ee`) carried:

- **R1** `SrhoCachedValid_` self-assignment ⇒ the pyrolysis source froze at
  `3.593945e-11 kg/(m3 s)` for the whole run;
- **R2** `RRg(i)` instead of `RRg(j)` ⇒ the `gas` / `targas` component sources were swapped.

Consequences: pressure stuck at ~1e-3 Pa (should be 14–102 Pa), pellet velocity
~3e-8 m/s (should be ~4e-3 m/s), centre-temperature overshoot 959 K (should be 847 K).
The mass-loss curve happens to look plausible, which is exactly why this is dangerous.

**Replacement**: the six 3D cases were re-run on 2026-10-22/24 with the upstream
v2606 build (`pjzuk/porousGasificationFoam` @ `a9da3e5`) on a 18132-cell full cylinder.
These directories are being replaced one level at a time as each run completes.

Until a level is replaced, treat every number under this directory as **wrong**.
See `docs/audit/porousGasificationFoam_original_defects_2026-10-21.md`.
