"""Would clamping ax's BGK flow relaxation at OMEGA_BGK_MAX move anything?

THE FORMULA (full path: src/LBM/LBM_ax/_flow.py)
-----------------------------------------------
    tau_paper = 3.0 * self._mu_lu(i, j)
    omega     = min(1.0 / (tau_paper + 0.5), OMEGA_BGK_MAX)

``mu_lu`` returns ``LBM.visco``, which ``set_viscosity`` stores as
``viscosity_value * dt / dx**2``.  That is the KINEMATIC conversion (the config
value is m2/s, per ``SharedIOMixin._checked_constant_viscosity``), so the
relaxation is the textbook D2Q9 ``tau = 3 nu_lu + 0.5`` and matches
``LBM2D._flow.tau:83``, LBM3D, and ax's own MRT shear-rate sync.

THE BIND CONDITION
-----------------
    clamp binds  <=>  1/(3 nu_lu + 0.5) > OMEGA_BGK_MAX
                  <=>  nu_lu < (1/OMEGA_BGK_MAX - 0.5)/3 = FLOOR

HISTORY -- read this before "fixing" the criterion again
-------------------------------------------------------
Between and the viscosity-convention fix the ax kernels carried a
spurious ``/rho_L`` on the viscosity, and the condition was then
``rho_L > nu_lu/FLOOR``.  This instrument was corrected to that form in one
interim commit (5a817837) and is corrected BACK here, because the ``/rho`` was
itself the defect: ``tests/axisym/test_ax_viscosity_is_kinematic.py`` now
forbids it.  If you ever see a density inside a tau expression in ax again,
that gate has failed -- look there first, not here.

IDENTIFYING AN AX LEG (the filter that was wrong twice before)
-------------------------------------------------------------
"ax" here means the LBM_ax format: dimension 2, a TWO-element `spaceControl.
geometry` (the meridional plane), and the leg name carrying `ax`.  A plain
viscosity filter is NOT enough -- an earlier version of this kind of instrument
reported 11 affected legs when the answer was 1, because it never asked which
package consumes the field.

Usage:
    python ax_bgk_clamp_reachability.py [configs_dir]
"""
import glob
import os
import sys

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.join(REPO, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "src"))

# ONE source of truth for the cap.  This file used to carry its own ``BGK = 1.8``
# literal, so a change to util/constant.py could silently make the reachability
# verdict describe a cap the solver no longer has.
from LBM.util.constant import OMEGA_BGK_MAX  # noqa: E402

CONFIGS = os.path.join(REPO, "configs")

BGK = OMEGA_BGK_MAX
FLOOR = (1.0 / BGK - 0.5) / 3.0


def is_ax(basic, geo, path):
    if str(basic.get("dimension")) != "2":
        return False
    if not (isinstance(geo, (list, tuple)) and len(geo) == 2):
        return False
    # ax legs are named `*_ax*`; that plus the 2-element geometry is enough to
    # separate them from the 2D Cartesian legs, which have [Lx, Ly, Lz].
    return "ax" in os.path.basename(path).lower()


def ax_legs(configs_dir=CONFIGS):
    """(relpath, nu_lu, clamp_binds) for every shipped ax leg with a viscosity.

    RECURSIVE on purpose.  The first version globbed only ``configs/*.y*ml``
    and so never saw ``configs/studies/**`` -- 186 of the repo's 206 legs.
    `mrt_omega_cap_headroom.py` scans the whole tree; two instruments that
    both claim to census "the shipped configs" must read the same set.

    Importable, and `tests/axisym/test_ax_bgk_omega_clamp.py` re-runs it there,
    because a reachability claim written only in a docstring goes stale silently.
    """
    rows, other = [], 0
    for p in sorted(glob.glob(os.path.join(configs_dir, "**", "*.y*ml"),
                              recursive=True)):
        try:
            with open(p, encoding="utf-8") as fh:
                c = yaml.safe_load(fh)
        except Exception:
            continue
        if not isinstance(c, dict):
            continue
        basic = c.get("basic") or {}
        sp = c.get("spaceControl") or {}
        tc = c.get("timeControl") or {}
        v = ((c.get("flowProperties") or {}).get("viscosity") or {}).get("value")
        if v is None or not sp.get("DX") or not tc.get("DT"):
            continue
        try:
            nu = float(v) * float(tc["DT"]) / float(sp["DX"]) ** 2
        except (TypeError, ValueError):
            continue
        if not is_ax(basic, sp.get("geometry"), p):
            other += 1
            continue
        rows.append((os.path.relpath(p, REPO), nu, nu < FLOOR))
    rows.sort(key=lambda r: r[1])
    return rows, other


def main() -> int:
    configs_dir = sys.argv[1] if len(sys.argv) > 1 else CONFIGS
    print(f"OMEGA_BGK_MAX = {BGK}  ->  clamp binds for nu_lu < {FLOOR:.7f}")
    print(f"ax BGK flow: omega = 1/(3 nu_lu + 0.5).  2D/3D clamp at {BGK:g} (10 %")
    print("inside the omega<2 bound); ax had no cap until 313f2285.")
    print()

    ax_rows, other = ax_legs(configs_dir)
    print(f"{'ax leg':<56}{'nu_lu':>13}{'clamp binds':>13}")
    print("-" * 82)
    for name, nu, binds in ax_rows:
        print(f"{name[:55]:<56}{nu:13.5e}{'YES' if binds else '-':>13}")
    print()
    hit = [r for r in ax_rows if r[2]]
    print(f"{len(ax_rows)} ax leg(s) with a viscosity ({other} non-ax legs skipped); "
          f"{len(hit)} would have the clamp bind.")
    if hit:
        print("=> these MOVE.  Classify before landing any change:")
        for name, nu, _b in hit:
            print(f"     {name}  nu_lu = {nu:.5e}  -> omega "
                  f"{1.0 / (3.0 * nu + 0.5):.5f} clamped to {BGK:g}, "
                  f"nu_eff {FLOOR:.5e} (+{100.0 * (FLOOR / nu - 1.0):.1f} %)")
        print()
        print("   A 'YES' is not a defect: 2D/3D have clamped at 1.8 for years,")
        print("   so an ax leg listed here is being brought INTO line with them,")
        print("   not given a new guard.  What it does cost is that this leg's")
        print("   archived trajectory moves, so it must be re-archived.")
    else:
        tight = ax_rows[0]
        print(f"=> no shipped ax leg runs below {FLOOR:.5f}: the clamp is")
        print(f"   ARCHIVE-INERT.  Tightest leg is {tight[0]} at "
              f"nu_lu = {tight[1]:.5e} = {tight[1] / FLOOR:.2f}x the floor.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
