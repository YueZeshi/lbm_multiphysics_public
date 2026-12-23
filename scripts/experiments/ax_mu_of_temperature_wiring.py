# -*- coding: utf-8 -*-
"""Wire mu(T) into the LBM_ax flow kernels at ONE point, and keep it there.

Role:
    applier + permanent gate for the ax dynamic-viscosity accessor
    ``AxialFlowSolver._mu_lu(i, j)``.  Before every ax flow kernel read
    the scalar ``LBM.visco`` directly (24 sites), so
    ``flowProperties.viscosity: {type: sutherland}`` set a flag no kernel read and
    the run silently proceeded at the constructor default -- while LBM2D/_flow.py:93
    and LBM3D/_evolution.py:2154 already evaluate mu(T) per cell.  This tool makes
    ax read the same thing, in exactly one function, and then checks that nobody
    re-introduces a direct ``visco`` read.
Callers:
    run ``--apply`` once (this commit); ``--check`` is the standing assertion and
    is pinned by ``tests/axisym/test_ax_mu_of_temperature.py``.

Modes
-----
--apply   line-targeted rewrite of the 24 sites + insert the accessor + add the
          VISCOSITY_MODEL import.  Every line is matched against an expected
          substring before it is replaced; a mismatch aborts the whole run with
          nothing written (so a renumbered file cannot be half-edited).
--check   AST scan: no taichi function in the ax flow path may read ``.visco``
          except ``_mu_lu`` itself.  Prints the offenders and exits 1.
--probe   self-test of --check with an injected offender (a gate that cannot fail
          is not a gate -- AGENTS "门必须自证读到东西").

Why line-targeted rather than textual: the sites differ in their index variables
(i/j vs iw/j vs i2/j) and several lines are textually identical across different
kernels; a global string replace would silently pick the wrong cell.
"""

from __future__ import annotations

import argparse
import ast
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FLOW = os.path.join(ROOT, "src", "LBM", "LBM_ax", "_flow.py")

# (line number, substring that MUST be on that line, replacement line)
EDITS = [
    (124, "nu = self.LBM.visco / ti.max(rho, EPS)",
     "            nu = self._mu_lu(i, j) / ti.max(rho, EPS)"),
    (327, "beta = eps * self.LBM.visco / ti.max(rho, EPS)",
     "            beta = eps * self._mu_lu(i, j) / ti.max(rho, EPS) * self.LBM.coefDarcy[i, j]"),
    (449, "tau_paper = 3.0 * self.LBM.visco / rho",
     "            tau_paper = 3.0 * self._mu_lu(i, j) / rho"),
    (475, "tau_paper = 3.0 * self.LBM.visco / rho_guess",
     "            tau_paper = 3.0 * self._mu_lu(i, j) / rho_guess"),
    (477, "tau_paper = 3.0 * self.LBM.visco / rho",
     "            tau_paper = 3.0 * self._mu_lu(i, j) / rho"),
    (562, "tau1 = 3.0 * self.LBM.visco / rho1_guess",
     "            tau1 = 3.0 * self._mu_lu(iw, j) / rho1_guess"),
    (563, "tau2 = 3.0 * self.LBM.visco / rho2_guess",
     "            tau2 = 3.0 * self._mu_lu(i2, j) / rho2_guess"),
    (566, "tau1 = 3.0 * self.LBM.visco / rho1",
     "            tau1 = 3.0 * self._mu_lu(iw, j) / rho1"),
    (758, "tau_paper = 3.0 * self.LBM.visco / rho_guess",
     "            tau_paper = 3.0 * self._mu_lu(iw, j) / rho_guess"),
    (760, "tau_paper = 3.0 * self.LBM.visco / rho",
     "            tau_paper = 3.0 * self._mu_lu(iw, j) / rho"),
    (836, "tau1 = 3.0 * self.LBM.visco / rho1_guess",
     "            tau1 = 3.0 * self._mu_lu(iw, j) / rho1_guess"),
    (837, "tau2 = 3.0 * self.LBM.visco / rho2_guess",
     "            tau2 = 3.0 * self._mu_lu(i2, j) / rho2_guess"),
    (840, "tau1 = 3.0 * self.LBM.visco / rho1",
     "            tau1 = 3.0 * self._mu_lu(iw, j) / rho1"),
    (885, "tau_paper = 3.0 * self.LBM.visco / rho_guess",
     "            tau_paper = 3.0 * self._mu_lu(i, j) / rho_guess"),
    (887, "tau_paper = 3.0 * self.LBM.visco / rho",
     "            tau_paper = 3.0 * self._mu_lu(i, j) / rho"),
    (992, "self.LBM.visco / ti.max(self.LBM.rho[iw, j], EPS)",
     "            rho1, u1, acc1 = self._macro_local(G1, self.LBM.r_field[iw], 3.0 * self._mu_lu(iw, j) / ti.max(self.LBM.rho[iw, j], EPS), iw, j)"),
    (993, "self.LBM.visco / ti.max(self.LBM.rho[i2, j], EPS)",
     "            rho2, u2, _ = self._macro_local(G2, self.LBM.r_field[i2], 3.0 * self._mu_lu(i2, j) / ti.max(self.LBM.rho[i2, j], EPS), i2, j)"),
    (994, "tau1 = 3.0 * self.LBM.visco / rho1",
     "            tau1 = 3.0 * self._mu_lu(iw, j) / rho1"),
    (1037, "self.LBM.visco / ti.max(self.LBM.rho[i, j], EPS)",
     "            rho, u, acceleration = self._macro_local(G, r, 3.0 * self._mu_lu(i, j) / ti.max(self.LBM.rho[i, j], EPS), i, j)"),
    (1038, "tau = 3.0 * self.LBM.visco / rho",
     "            tau = 3.0 * self._mu_lu(i, j) / rho"),
    (1083, "tau = 3.0 * self.LBM.visco / ti.max(self.LBM.rho[i, j], EPS)",
     "            tau = 3.0 * self._mu_lu(i, j) / ti.max(self.LBM.rho[i, j], EPS)"),
    (1093, "tau = 3.0 * self.LBM.visco / ti.max(self.LBM.rho[i, j], EPS)",
     "            tau = 3.0 * self._mu_lu(i, j) / ti.max(self.LBM.rho[i, j], EPS)"),
    (1104, "tau_paper = 3.0 * self.LBM.visco / rho_guess",
     "            tau_paper = 3.0 * self._mu_lu(i, j) / rho_guess"),
    (1157, "tau_paper = 3.0 * self.LBM.visco / ti.max(rho, EPS)",
     "        tau_paper = 3.0 * self._mu_lu(i, j) / ti.max(rho, EPS)"),
]

SIG_OLD = "    def strict_raw_velocity(self, u_phys, rho, r):"
SIG_NEW = "    def strict_raw_velocity(self, u_phys, rho, r, i, j):"
CALL_1_OLD = ("            u0r_bc = self.strict_raw_velocity(\n"
              "                u_phys, ti.max(rrho / r, EPS), r)[0]")
CALL_1_NEW = ("            u0r_bc = self.strict_raw_velocity(\n"
              "                u_phys, ti.max(rrho / r, EPS), r, i, j)[0]")
CALL_2_OLD = "            u0r_bc = self.strict_raw_velocity(u_phys, rho_bc, r)[0]"
CALL_2_NEW = "            u0r_bc = self.strict_raw_velocity(u_phys, rho_bc, r, i, j)[0]"

IMPORT_OLD = "from ..util.flag import (\n    BC_FLOW,\n    COLLISION_MODEL,\n    ForceModel,\n)"
IMPORT_NEW = ("from ..util.flag import (\n    BC_FLOW,\n    COLLISION_MODEL,\n    ForceModel,\n"
              "    VISCOSITY_MODEL,\n)")

HELPER_ANCHOR = "    @ti.func\n    def _acceleration(self, i, j, u0, rho, tau_paper):"

HELPER = '''    @ti.func
    def _mu_lu(self, i, j):
        """Dynamic (NOT kinematic) viscosity in lattice units at this cell.

        Single access point by design: every ax flow kernel used to read the
        scalar ``LBM.visco`` directly (24 sites), which made a per-cell model
        impossible -- ``flowProperties.viscosity: {type: sutherland}`` set
        ``viscosity_model`` and no kernel looked at it, so the run went ahead at
        whatever ``visco`` happened to hold (the constructor default 1/6 LU when
        the loader takes the sutherland branch, which never calls set_viscosity).

        CONSTANT (the archived path): returns ``visco`` verbatim.  Note the
        caliber -- ax divides this by rho at every use site, so ``visco``
        functions as a DYNAMIC viscosity here even though ``set_viscosity``
        documents its argument as m2/s.  That inconsistency is AGENTS' "one visco
        symbol, four omegas" family; this accessor preserves it exactly rather
        than silently re-defining the archived numbers.

        SUTHERLAND: mu = As T^(3/2)/(T + Ts) converted to LU (x dt/dx^2), evaluated
        at the local pore-gas temperature -- the same expression LBM2D/_flow.py:93
        and LBM3D/_evolution.py:2154 use, so the three formats now agree on what
        "mu(T)" means.  T comes from the linear Trange map, so it can be negative
        in an extrapolated cold lobe; T**(3/2) is then NaN, which is what 2D/3D
        already do.  Registered as a shared exposure (loud, not silent) instead of
        inventing an ax-only clamp.
        """
        if ti.static(self.LBM.viscosity_model == VISCOSITY_MODEL.SUTHERLAND):
            T = (self.LBM.TF_v_ref
                 + self.LBM.TF_S[i, j] * self.LBM.TF_v_scale)
            return (self.LBM.sutherland_coef[0] * T ** 1.5
                    / (T + self.LBM.sutherland_coef[1])
                    * self.LBM.dt / self.LBM.dx ** 2)
        return self.LBM.visco

'''

FLOW_FN_MARKERS = (
    "viscosity", "tau", "_tau", "_geq", "geq", "_source", "_acceleration",
    "_macro_local", "_ext_acc", "darcy", "inject", "_collide", "mrt",
    "ab_step_fluid", "_step_ab", "aa_", "slbm", "equilibrium", "macro",
    "step_flow", "_fp_", "collision", "_porosity", "limit_velocity",
    "strict_raw_velocity", "open_z", "_z_flow", "wall", "swap", "_mu_lu",
)


def _is_taichi(fn) -> bool:
    for dec in fn.decorator_list:
        name = ""
        if isinstance(dec, ast.Attribute):
            name = dec.attr
        elif isinstance(dec, ast.Name):
            name = dec.id
        elif isinstance(dec, ast.Call):
            name = getattr(dec.func, "attr", getattr(dec.func, "id", ""))
        if name in ("kernel", "func"):
            return True
    return False


def offenders(path=FLOW) -> list:
    """Taichi functions in the flow path that read ``visco`` outside ``_mu_lu``."""
    with open(path, "r", encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=path)
    bad = []
    for fn in [m for m in ast.walk(tree)
               if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]:
        if fn.name == "_mu_lu" or not _is_taichi(fn):
            continue
        if not any(k in fn.name.lower() for k in FLOW_FN_MARKERS):
            continue
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Attribute) and sub.attr == "visco":
                bad.append((fn.name, sub.lineno))
    return bad


def check() -> int:
    bad = offenders()
    total = 0
    with open(FLOW, "r", encoding="utf-8") as fh:
        for line in fh:
            if ".visco" in line:
                total += 1
    if not bad:
        print(f"OK: no ax flow kernel reads visco directly "
              f"({total} '.visco' occurrences remain, all inside _mu_lu or "
              f"host-side code)")
        return 0
    print(f"FAIL: {len(bad)} direct visco read(s) left in flow kernels -- mu(T) "
          f"would be silently ignored at these sites:")
    for name, line in bad:
        print(f"    {name}() at _flow.py:{line}")
    return 1


def probe() -> int:
    """--check must actually be able to fail."""
    import tempfile
    src = open(FLOW, "r", encoding="utf-8").read()
    injected = src.replace("    def _mu_lu(self, i, j):",
                           "    def _mu_lu_probe_off(self, i, j):", 1)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False,
                                     encoding="utf-8") as fh:
        fh.write(injected)
        tmp = fh.name
    try:
        found = offenders(tmp)
    finally:
        os.unlink(tmp)
    if found:
        print(f"PROBE OK: renaming _mu_lu makes the scan report "
              f"{len(found)} offender(s) -> the gate has teeth")
        return 0
    print("PROBE FAILED: the scan reports nothing even with the exemption "
          "removed -- its verdict is decoration.")
    return 1


def apply() -> int:
    with open(FLOW, "r", encoding="utf-8") as fh:
        lines = fh.read().split("\n")
    # 1. verify every target line BEFORE writing anything
    problems = []
    for no, must, _new in EDITS:
        idx = no - 1
        if idx >= len(lines) or must not in lines[idx]:
            problems.append((no, must, lines[idx] if idx < len(lines) else "<EOF>"))
    if problems:
        print("ABORT -- nothing written. Expected text not found at:")
        for no, must, got in problems:
            print(f"  line {no}: expected {must!r}\n           found  {got.strip()!r}")
        return 1
    # 2. rewrite bottom-up so earlier line numbers stay valid
    for no, _must, new in sorted(EDITS, key=lambda e: -e[0]):
        lines[no - 1] = new
    text = "\n".join(lines)
    for old, new in ((SIG_OLD, SIG_NEW), (CALL_1_OLD, CALL_1_NEW),
                     (CALL_2_OLD, CALL_2_NEW), (IMPORT_OLD, IMPORT_NEW)):
        if text.count(old) != 1:
            print(f"ABORT -- expected exactly one occurrence of {old!r}, "
                  f"found {text.count(old)}")
            return 1
        text = text.replace(old, new)
    if text.count(HELPER_ANCHOR) != 1:
        print("ABORT -- cannot locate the insertion anchor for _mu_lu")
        return 1
    if "_mu_lu(self, i, j)" in text.split(HELPER_ANCHOR)[0]:
        print("ABORT -- _mu_lu already defined; refusing to insert twice "
              "(a shadowed def would mask the first one)")
        return 1
    text = text.replace(HELPER_ANCHOR, HELPER + HELPER_ANCHOR)
    with open(FLOW, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print(f"applied {len(EDITS)} call-site rewires + _mu_lu + import to _flow.py")
    return check()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--probe", action="store_true")
    args = ap.parse_args(argv)
    if args.apply:
        return apply()
    if args.probe:
        return probe()
    return check()


if __name__ == "__main__":
    sys.exit(main())
