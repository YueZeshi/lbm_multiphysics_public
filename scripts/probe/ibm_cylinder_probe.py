if __name__ == "__main__":
    """IBM cylinder drag verification — Re=20, velocity inlet + pressure outlet.

    Physics: uniform inflow U0 at left, pressure outlet at right, no-slip top/bottom.
    Cylinder centered at (cx, cy) with diameter D=10 (blockage 12.5% at H=80).

    IBM force path: Guo-compensated penalty force computed pre-collision, injected
    via Guo term. The penalty factor 1/(1-ω/2) ensures exact velocity cancellation.
    """
    import numpy as np
    import taichi as ti

    ti.init(arch=ti.cpu, default_fp=ti.f32, log_level=ti.WARN, random_seed=42)


    def cylinder_markers(cx, cy, radius, n_markers):
        angles = np.linspace(0, 2 * np.pi, n_markers, endpoint=False)
        return np.column_stack([
            cx + radius * np.cos(angles),
            cy + radius * np.sin(angles),
        ]).astype(np.float32)


    def compute_drag(f_ibm_np, U_inf, D, guo_factor, rho_ref=1.0):
        """CD = effective_Fx / (0.5 * rho * U^2 * D).

        IBM pre-compensates the marker force by 1/W where W is the ACTIVE
        flow kernel's momentum weight (guo_shift=True ⇒ W=1; legacy trapezoid
        ⇒ W=1−ω/2; read from the solver, NOT recomputed locally — the kernel
        convention has changed once already, 8b2f0fb4, and a hardcoded factor
        silently turned CD 3.5 into 0.46).
        """
        denom = 0.5 * rho_ref * U_inf * U_inf * D
        fx = np.sum(f_ibm_np[..., 0])
        return -fx * guo_factor / denom


    from LBM.LBM2D import LBM2DSolver
    from LBM.util.flag import BC_FLOW, IBM_MODEL, STREAMING_MODEL

    D = 10
    Re = 20
    U0 = 0.05
    nu = U0 * D / Re
    H = 80  # blockage = D/H = 12.5%

    nx, ny = 240, 80
    cx, cy = 60, H / 2
    N = 60
    radius = D / 2

    pos = cylinder_markers(cx, cy, radius, N)
    vel = np.zeros_like(pos)

    tau = nu / (1.0 / 3.0) + 0.5
    omega = 1.0 / tau
    guo_factor = 1.0 - 0.5 * omega

    s = LBM2DSolver(
        X=float(nx), Y=float(ny), Z=1.0,
        dx=1.0, dt=1.0,
        name='cyl_re20',
        streaming_model=STREAMING_MODEL.AB,
    )
    s.enable_ibm(IBM_MODEL.DIRECT_FORCING)
    s.set_viscosity(nu)
    # Kernel momentum weight W (guo_shift=True ⇒ 1.0). MUST come from the
    # solver and AFTER the final set_viscosity: a hardcoded 1−ω/2 silently
    # turned CD 3.5 into 0.46 after the 2D force-convention flip (8b2f0fb4).
    s.ibm.update_guo_factor()
    guo_factor = float(s.ibm.guo_factor[None])

    s.init_python()
    s.set_BC(0, BC_FLOW.inlet)
    s.v_BC[0] = ti.Vector([U0, 0.0, 0.0])
    s.set_BC(1, BC_FLOW.outlet_pressure)
    s.rho_BC[1] = 1.0
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)

    # Initialize flow to inlet velocity for NEE stability
    v_init = np.zeros((nx, ny, 1, 3), dtype=np.float32)
    v_init[:, :, :, 0] = U0
    s.v.from_numpy(v_init)
    s.rho.from_numpy(np.ones((nx, ny, 1), dtype=np.float32))

    s.ibm.set_markers(pos, vel)
    s.init_kernel()

    print(f"D={D}, Re={Re}, nx={nx}, ny={ny} (blockage={D/H*100:.1f}%)")
    print(f"τ={tau:.3f}, ω={omega:.3f}, kernel force weight W={guo_factor:.3f}")
    print(f"Force pre-compensation 1/W = {1.0/guo_factor:.3f}")
    print()

    dev_steps = 20000
    avg_steps = 3000
    sample_interval = 50

    for step in range(dev_steps):
        s.step()
        if step % 5000 == 0:
            v = s.v.to_numpy()
            u_cx = v[int(cx), ny // 2, 0, 0]
            u_up = v[30, ny // 2, 0, 0]
            print(f"  step {step}: u(upstream)={u_up:.5f}, u(cyl)={u_cx:.5f}, "
                  f"u_max={np.max(v[:, :, 0, 0]):.5f}")

    cd_vals = []
    for step in range(avg_steps):
        s.step()
        if step % sample_interval == 0:
            cd_vals.append(compute_drag(s.ibm.f_ibm.to_numpy(), U0, D, guo_factor))

    cd_mean = np.mean(cd_vals)
    cd_std = np.std(cd_vals)
    print(f"CD = {cd_mean:.3f} ± {cd_std:.3f}  (target: 2.5–4.0 for 12.5% blockage + φ4 kernel)")

    # Check marker slip
    marker_ux = []
    for px, py in pos:
        ix, iy = int(px), int(py)
        if 0 <= ix < nx and 0 <= iy < ny:
            marker_ux.append(abs(s.v.to_numpy()[ix, iy, 0, 0]))
    slip_ratio = np.mean(marker_ux) / U0
    print(f"mean slip ratio: {slip_ratio:.4f} (lower=better no-slip)")

    assert 2.5 < cd_mean < 4.0, f"CD={cd_mean:.3f} out of range [2.5, 4.0]"
    assert slip_ratio < 0.15, f"slip_ratio={slip_ratio:.4f} too high (no-slip violated)"
    print("PASS")
