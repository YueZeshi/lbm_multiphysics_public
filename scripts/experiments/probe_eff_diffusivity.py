"""Role: Measure the EFFECTIVE solid thermal diffusivity of the 3D D3Q7 scalar
lattice and of the axisymmetric D2Q5 one, at the same lattice diffusivity, by
decaying a single Fourier mode and fitting its log-amplitude against time.

Callers: manual runs only (see USAGE); no production caller, no test imports it.

WHY THIS EXISTS.  The two analytic solid-conduction gates
(`tests/core/test_lbm3d_conduction_analytic.py`, `tests/axisym/
test_ax_conduction_analytic.py`) certify both formats at ALPHA = 0.05, where the
relaxation is moderate (tau 0.65-0.70).  The park6 parity case runs its solid
conduction at d_lu = D*dt/dx^2 ~ 2.7e-4, i.e. tau-0.5 ~ 1e-3 and omega ~ 2.0 --
the BGK stability floor, and three orders of magnitude away from where either
format was ever certified.  A 22-25% format-dependent effective conductivity in
that regime is suspected, but it has never been measured on a protocol the two
formats share.  This probe is that protocol.

PROTOCOL (identical for both formats).
  * Full solid domain (`solid = 1` everywhere), u = 0, no chemistry, no
    radiation, no sources; every other field inert.
  * Initial state S = S_mean + A0*cos(2*pi*z/lambda), uniform in x/y (3D) and in
    r (ax), lambda divides nz so the mode closes on itself.
  * z faces periodic for the FLOW BC *and* the scalar BC, so the streamed
    populations wrap instead of bouncing (a reflecting face would make the cosine
    stop being an eigenmode and mix the projection -- the failure mode the
    existing `ax_ts_effective_diffusivity_probe.py` documents).
  * Sample A(t) = 2/nz * sum_z prof(z)*cos(2*pi*z/lambda) at `--samples` times,
    fit ln A against t, report D_eff = -slope/k^2 with k = 2*pi/lambda.
  * The step budget is derived, not typed: the first `--warmup` steps are skipped
    so the slowest non-hydrodynamic mode (|1-omega|^n) is gone, and the fit
    window is sized to decay the amplitude by `--decay` (30% by default), so the
    measurement is neither 1% nor 99%.

The two formats keep their own (self-consistent, do-NOT-touch) mappings,
tau = 4*D_lu + 0.5 in 3D and tau = 3*D_lu + 0.5 in ax, because their lattices
have cs^2 = 1/4 and 1/3.  What is compared here is the diffusivity the discrete
PDE actually advances, not the mapping.

USAGE
    .venv\\Scripts\\python.exe scripts/experiments/probe_eff_diffusivity.py --alpha 0.05
    .venv\\Scripts\\python.exe scripts/experiments/probe_eff_diffusivity.py --alpha 2.7e-4

Each format runs in its OWN subprocess: two different Taichi solver classes in
one process can die with an access violation at kernel launch (AGENTS R60), so
the parent only parses the children's JSON.
Exit code 2 if the fit is degenerate: alpha <= 0, fewer than 3 samples, a
non-monotone amplitude, or D_eff outside [0.2*alpha, 5*alpha].
"""

import argparse
import json
import math
import os
import subprocess
import sys

import numpy as np

# Normalisation band shared with both conduction gates: S = (T - T_REF)/T_SCALE.
# Diffusion is linear in S, so the band never enters the diffusivity ratio; it
# only keeps the field inside a physically readable range.
T_REF, T_SCALE = 300.0, 1700.0
S_MEAN = 0.5            # 1150 K, mid-band
A0_DEFAULT = 0.05       # +-85 K
NX = NY = 4             # 3D transverse extent (the mode is uniform there)
NR = 4                  # ax radial rows (the mode is uniform in r)
NZ = 64                 # 4 periods of lambda = 16
LAMBDA = 16
SAMPLES = 9
TARGET_DECAY = 0.30
SLOPE = {"3d": 4.0, "ax": 3.0}   # tau = SLOPE*D_lu + 0.5, per format
WARMUP_EFOLDS = 5.0
D_EFF_LO, D_EFF_HI = 0.2, 5.0    # accepted D_eff/alpha band


class DegenerateError(RuntimeError):
    """A fit that must not be quoted (mapped to exit code 2)."""


def _cosine(n, lam):
    if n % lam:
        raise DegenerateError(f"z extent {n} is not a multiple of lambda {lam}; "
                         "the mode would not close on itself")
    return np.cos(2.0 * np.pi * np.arange(n) / lam)


def _band():
    return f"S_mean={S_MEAN:g} (T={T_REF + S_MEAN * T_SCALE:.0f} K), A0={A0:g}"


def _project(prof, lam):
    """Amplitude of the cos(2*pi*z/lam) mode in a 1-D z profile."""
    n = prof.size
    return float(2.0 * np.dot(prof, _cosine(n, lam)) / n)


def lattice_ratio(alpha, lam, fmt):
    """D_eff/alpha of the EXACT linearized BGK lattice operator, same mode.

    Not a repo artifact and not gate-verified: a closed-form reference used only
    to tell "this format advances the wrong diffusivity" apart from "this
    lattice's dispersion relation makes a 16-cell mode decay 1% off the
    continuum".  The mode is along z, so populations transverse to z share the
    phase e^{-i k 0} = 1 and collapse into the rest weight: D3Q7 -> (3/4, 1/8,
    1/8) with cs^2 = 1/4, D2Q5 -> (2/3, 1/6, 1/6) with cs^2 = 1/3, matching the
    per-format tau = slope*D_lu + 0.5 both formats actually use.  The one-step
    operator is diag(e^{-i k c_q}) [(1-omega) I + omega w 1^T]; its eigenvalue
    closest to 1 is the physical mode, and D_eff = -ln|zeta| / k^2.
    """
    c = np.array([0.0, 1.0, -1.0])
    if fmt == "3d":
        wq, tau = np.array([0.75, 0.125, 0.125]), 4.0 * alpha + 0.5
    else:
        wq, tau = np.array([2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0]), 3.0 * alpha + 0.5
    omega = 1.0 / tau
    k = 2.0 * np.pi / lam
    op = np.diag(np.exp(-1j * k * c)) @ (
        (1.0 - omega) * np.eye(3) + omega * np.outer(wq, np.ones(3)))
    ev = np.linalg.eigvals(op)
    zeta = ev[np.argmin(np.abs(ev - 1.0))]
    return float(-np.log(abs(zeta)) / (alpha * k * k))


# --------------------------------------------------------------------------
# format-specific construction (verbatim from the two passing conduction gates,
# plus the periodic z scalar faces this protocol needs)
# --------------------------------------------------------------------------
def build_3d(alpha, nx, ny, nz, lam, a0):
    from LBM.LBM3D import LBM3DSolver
    from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

    s = LBM3DSolver(
        float(nx), float(ny), float(nz), 1.0, 1.0, f"effdiff3d_a{alpha:.3e}",
        isThermal=True, isChemical=False, isPoro=False, isRadiation=False,
        collision_model=COLLISION_MODEL.BGK, streaming_model=STREAMING_MODEL.AB,
    )
    s.set_fluid_Trange([T_REF, T_REF + T_SCALE])
    s.set_solid_Trange([T_REF, T_REF + T_SCALE])
    s.set_fluid_capacity(1500.0)
    s.set_solid_capacity(1500.0)
    s.set_fluid_thermal_diff(alpha)
    s.set_solid_thermal_diff(alpha)
    s.set_viscosity(1e-5)
    for face in range(6):
        s.set_BC(face, BC_FLOW.periodic)
    s.init_simulation()          # default_init() zeroes S and solid -> write after
    s.solid.fill(1.0)
    s.rhos.fill(1.0)
    arr = s.TS.S.to_numpy()
    if arr.shape[0] != nx or arr.shape[1] != ny:
        raise DegenerateError(f"3D transverse field shape {arr.shape} != ({nx},{ny},..)")
    prof = S_MEAN + a0 * _cosine(arr.shape[2], lam)
    arr[...] = prof[None, None, :]
    s.TS.S.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
    arr_tf = s.TF.S.to_numpy()
    arr_tf[...] = prof[None, None, :]
    s.TF.S.from_numpy(np.ascontiguousarray(arr_tf, dtype=np.float32))
    for face in range(6):
        s.set_TS_BC(face, BC.periodic)   # already the default; pinned, not inherited
    s.init_kernel()              # re-seeds D3Q7 populations from the final S
    return s


def build_ax(alpha, nr, nz, lam, a0):
    from LBM.LBM_ax import LBM2DAxialSolver
    from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

    s = LBM2DAxialSolver(
        Lx=float(nr), Ly=float(nz), nz=nz, dx=1.0, dt=1.0,
        isThermal=True, isChemical=False, isPoro=False,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.visco = 1e-5
    s.rho.fill(1.0)
    s.set_solid_Trange([T_REF, T_REF + T_SCALE])
    s.set_fluid_Trange([T_REF, T_REF + T_SCALE])
    s.set_solid_thermal_diff(alpha)
    s.set_fluid_thermal_diff(alpha)
    for face in range(4):
        s.set_TS_BC(face, BC.periodic)   # z faces must wrap; r faces reflect anyway
        s.set_TF_BC(face, BC.periodic)
    s.solid.fill(1.0)                # ax TS transport is gated on solid > 0
    s.init_field(s.TS_S, 0.0)
    arr = s.TS_S.to_numpy()
    prof = S_MEAN + a0 * _cosine(arr.shape[1], lam)
    arr[...] = prof[None, :]
    s.TS_S.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
    s.init_field(s.TF_S, 0.0)
    arr_tf = s.TF_S.to_numpy()
    arr_tf[...] = prof[None, :]      # TF = TS -> the exchange drive is exactly 0
    s.TF_S.from_numpy(np.ascontiguousarray(arr_tf, dtype=np.float32))
    s.init_simulation()              # seeds g from S
    return s


def amp_3d(s, nz, lam):
    arr = s.TS.S.to_numpy()
    prof = arr.astype(np.float64).mean(axis=(0, 1))[:nz]
    return _project(prof, lam)


def amp_ax(s, nz, lam):
    arr = s.TS_S.to_numpy()
    r = np.arange(arr.shape[0]) + 0.5          # cell-centred r, volume weight 2*pi*r
    prof = (arr.astype(np.float64) * r[:, None]).sum(axis=0) / r.sum()
    return _project(prof[:nz], lam)


def run_one(fmt, alpha, nz, lam, a0, samples, decay, arch):
    """One format, one alpha: returns the measurement record (no printing)."""
    if alpha <= 0.0:
        raise DegenerateError(f"alpha={alpha!r} <= 0")
    if not (0.0 < decay < 1.0):
        raise DegenerateError(f"--decay {decay} outside (0, 1)")

    import taichi as ti
    ti.init(arch=getattr(ti, arch), cpu_max_num_threads=1)

    k = 2.0 * np.pi / lam
    tau = SLOPE[fmt] * alpha + 0.5
    omega = 1.0 / tau
    slow = abs(1.0 - omega)
    warmup = 5 if slow >= 1.0 else int(math.ceil(
        min(2000.0, max(5.0, WARMUP_EFOLDS / -math.log(slow)))))
    span = int(round(math.log(1.0 / (1.0 - decay)) / (alpha * k * k)))
    n_steps = warmup + span
    if span < samples:
        raise DegenerateError(f"fit window {span} steps < {samples} samples")

    if fmt == "3d":
        s = build_3d(alpha, NX, NY, nz, lam, a0)
        read = lambda: amp_3d(s, nz, lam)          # noqa: E731
    else:
        s = build_ax(alpha, NR, nz, lam, a0)
        read = lambda: amp_ax(s, nz, lam)           # noqa: E731

    a_init = read()
    times = [warmup + int(round(x)) for x in np.linspace(0.0, span, samples)]
    times = sorted(set(times))
    amps = []
    step = 0
    for t in times:
        while step < t:
            s.step()
            step += 1
        amps.append(read())

    a = np.asarray(amps, dtype=np.float64)
    t_arr = np.asarray(times, dtype=np.float64)
    if a.size < 3 or not np.all(np.isfinite(a)) or np.any(a <= 0.0):
        raise DegenerateError(f"{fmt}: {a.size} usable samples, amplitudes {a.tolist()}")
    diffs = np.diff(a)
    if np.any(diffs >= 0.0):
        bad = int(np.argmax(diffs)) + 1
        raise DegenerateError(
            f"{fmt}: amplitude is not strictly decreasing at sample {bad} "
            f"(A={a[bad-1]:.6e} -> {a[bad]:.6e}); samples "
            + ", ".join(f"({tt},{aa:.5e})" for tt, aa in zip(times, a)))
    slope, _intercept = np.polyfit(t_arr, np.log(a), 1)
    d_eff = -float(slope) / (k * k)
    ratio = d_eff / alpha
    if not (D_EFF_LO <= ratio <= D_EFF_HI):
        raise DegenerateError(
            f"{fmt}: D_eff/alpha={ratio:.4f} outside [{D_EFF_LO}, {D_EFF_HI}] "
            f"(D_eff={d_eff:.4e}, alpha={alpha:.4e})")

    fit = np.polyval([slope, _intercept], t_arr)
    resid = np.log(a) - fit
    ss_tot = float(np.sum((np.log(a) - np.log(a).mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid ** 2)) / max(ss_tot, 1e-300)
    return {
        "format": fmt, "alpha": alpha, "steps": n_steps, "lambda": lam,
        "nz": nz, "a0_init": a_init, "a0": float(a[0]), "a_end": float(a[-1]),
        "decay": 1.0 - float(a[-1]) / float(a[0]), "d_eff": d_eff, "ratio": ratio,
        "r2": r2, "max_resid": float(np.abs(resid).max()),
        "tau": tau, "omega": omega, "warmup": warmup, "span": span,
        "pred_ratio": lattice_ratio(alpha, lam, fmt),
        "samples": [[int(tt), float(aa)] for tt, aa in zip(times, a)],
    }


# --------------------------------------------------------------------------
# parent: two isolated children, one table
# --------------------------------------------------------------------------
def _child_env():
    env = dict(os.environ)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[var] = "1"
    env["TI_CPU_MULTI_THREAD"] = "0"
    env.setdefault("PYTHONIOENCODING", "utf-8")
    return env


def spawn(fmt, args):
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    cmd = [sys.executable, os.path.abspath(__file__),
           "--alpha", repr(args.alpha), "--format", fmt,
           "--lambda", str(args.lambda_cells), "--nz", str(args.nz),
           "--a0", repr(args.a0), "--samples", str(args.samples),
           "--decay", repr(args.decay), "--arch", args.arch, "--json"]
    proc = subprocess.run(cmd, cwd=root, env=_child_env(), text=True,
                          encoding="utf-8", errors="replace",
                          capture_output=True)
    rec = None
    for line in proc.stdout.splitlines():
        if line.startswith("PROBE_JSON "):
            rec = json.loads(line[len("PROBE_JSON "):])
    return proc, rec


def main(argv=None):
    global A0
    ap = argparse.ArgumentParser(
        description="Effective solid diffusivity, D3Q7 (3D) vs D2Q5 (ax).")
    ap.add_argument("--alpha", type=float, default=2.7e-4,
                    help="lattice diffusivity D_lu = D*dt/dx^2 (dx=dt=1 here)")
    ap.add_argument("--format", choices=("both", "3d", "ax"), default="both")
    ap.add_argument("--lambda-cells", dest="lambda_cells", type=int, default=LAMBDA)
    ap.add_argument("--nz", type=int, default=NZ)
    ap.add_argument("--a0", type=float, default=A0_DEFAULT)
    ap.add_argument("--samples", type=int, default=SAMPLES)
    ap.add_argument("--decay", type=float, default=TARGET_DECAY)
    ap.add_argument("--arch", default="cpu", choices=("cpu", "gpu", "cuda", "vulkan"))
    ap.add_argument("--json", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    A0 = args.a0

    if not args.json:
        print(f"# probe_eff_diffusivity --alpha {args.alpha:g} --format {args.format}")
        print(f"#   grid: 3D {NX}x{NY}x{args.nz}, ax nr={NR} nz={args.nz}, "
              f"dx=dt=1; mode cos(2*pi*z/{args.lambda_cells})")
        print(f"#   state: {_band()}; all faces periodic (flow and scalar); "
              f"target decay {args.decay:.0%}")

    if args.format != "both":
        try:
            rec = run_one(args.format, args.alpha, args.nz, args.lambda_cells,
                          args.a0, args.samples, args.decay, args.arch)
        except DegenerateError as exc:
            print(f"DEGENERATE: {exc}", file=sys.stderr)
            return 2
        except ValueError as exc:
            # The library's own load-time refusals (R16) are ValueErrors: an alpha
            # the format cannot carry is the same verdict as a degenerate fit --
            # there is no diffusivity to report, and the reason is named.
            print("DEGENERATE: the solver refused this alpha at construction, so "
                  f"no diffusivity can be measured:\n{exc}", file=sys.stderr)
            return 2
        if args.json:
            print("PROBE_JSON " + json.dumps(rec))
        else:
            print(json.dumps(rec, indent=2))
        return 0

    recs = {}
    for fmt in ("3d", "ax"):
        proc, rec = spawn(fmt, args)
        if proc.stdout.strip():
            for line in proc.stdout.splitlines():
                if not line.startswith("PROBE_JSON "):
                    print(line)
        if rec is None:
            print(f"DEGENERATE: the {fmt} child produced no measurement "
                  f"(exit {proc.returncode})", file=sys.stderr)
            if proc.stderr.strip():
                print(proc.stderr.strip(), file=sys.stderr)
            return proc.returncode or 2
        recs[fmt] = rec
        if proc.stderr.strip():
            print(proc.stderr.strip(), file=sys.stderr)

    print()
    print(f"{'format':<7} {'alpha':>10} {'steps':>7} {'lambda':>6} "
          f"{'A0':>11} {'A_end':>11} {'D_eff':>12} {'D_eff/alpha':>11}")
    for fmt in ("3d", "ax"):
        r = recs[fmt]
        print(f"{fmt:<7} {r['alpha']:>10.4e} {r['steps']:>7d} {r['lambda']:>6d} "
              f"{r['a0']:>11.4e} {r['a_end']:>11.4e} {r['d_eff']:>12.5e} "
              f"{r['ratio']:>11.4f}")
    ratio_3d_ax = recs["3d"]["ratio"] / recs["ax"]["ratio"]
    print()
    print(f"decay over the fit window: 3d {recs['3d']['decay']:.1%} "
          f"(A {recs['3d']['a0']:.4e} -> {recs['3d']['a_end']:.4e}), "
          f"ax {recs['ax']['decay']:.1%}")
    print(f"fit quality: 3d R2={recs['3d']['r2']:.6f} max|resid|={recs['3d']['max_resid']:.2e}, "
          f"ax R2={recs['ax']['r2']:.6f} max|resid|={recs['ax']['max_resid']:.2e}")
    print(f"relaxation: 3d tau={recs['3d']['tau']:.6f} omega={recs['3d']['omega']:.6f} "
          f"warmup={recs['3d']['warmup']}, ax tau={recs['ax']['tau']:.6f} "
          f"omega={recs['ax']['omega']:.6f} warmup={recs['ax']['warmup']}")
    print(f"exact BGK lattice eigenvalue for the same mode (reference, not a gate): "
          f"3d D_eff/alpha={recs['3d']['pred_ratio']:.5f} "
          f"ax {recs['ax']['pred_ratio']:.5f} "
          f"-> ratio {recs['3d']['pred_ratio'] / recs['ax']['pred_ratio']:.4f}")
    print(f"measured/predicted: 3d {recs['3d']['ratio'] / recs['3d']['pred_ratio']:.4f} "
          f"ax {recs['ax']['ratio'] / recs['ax']['pred_ratio']:.4f}")
    print(f"RATIO 3D/ax (D_eff/alpha) = {ratio_3d_ax:.4f}")
    print()
    print(f"VERDICT: at alpha={args.alpha:g} the effective solid diffusivity "
          f"{'IS' if abs(ratio_3d_ax - 1.0) >= 0.1 else 'is NOT'} "
          f"format-dependent ({abs(ratio_3d_ax - 1.0):.1%} apart)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
