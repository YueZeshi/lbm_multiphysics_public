if __name__ == "__main__":
    """IBM particle settling — dense particle under gravity at Re≪1.

    A heavy particle falls through quiescent fluid in a periodic domain.
    Newton's 3rd law + Guo correction: F_hydro = -guo_factor × Σf_ibm (fluid → particle).
    At terminal velocity, hydro drag = buoyancy: mg - F_buoy = F_drag.

    Physics:
      mp = ρp × πD²/4        (mass per unit length, 2D cylinder)
      F_buoy = (ρp-ρf) × g × πD²/4
      F_drag at terminal = Σf_ibm × guo_factor (IBM force × Guo correction → effective drag)
    """
    import numpy as np
    import taichi as ti

    ti.init(arch=ti.cpu, default_fp=ti.f32, log_level=ti.WARN, random_seed=42)


    def circle_markers(cx, cy, radius, n_markers):
        angles = np.linspace(0, 2 * np.pi, n_markers, endpoint=False)
        return np.column_stack([
            cx + radius * np.cos(angles),
            cy + radius * np.sin(angles),
        ]).astype(np.float32)


    from LBM.LBM2D import LBM2DSolver
    from LBM.util.flag import BC_FLOW, IBM_MODEL, STREAMING_MODEL

    # Physics
    D = 6                    # particle diameter [lu]
    g_val = 1e-4             # gravity [lu/s²]
    rhop = 2.0               # particle density
    rhof = 1.0               # fluid density
    nu = 0.1                 # kinematic viscosity
    mu = nu * rhof           # dynamic viscosity

    # Particle mass & buoyancy
    R = D / 2
    area = np.pi * R * R
    mp = rhop * area         # mass per unit length
    F_buoy = (rhop - rhof) * g_val * area  # net downward force on particle

    # Stokes terminal velocity (sphere formula — approximate for 2D; use as order check)
    v_stokes = (rhop - rhof) * g_val * D * D / (18 * mu)
    Re_est = rhof * v_stokes * D / mu

    # Domain — large periodic box
    nx, ny = 256, 256
    cx0, cy0 = float(nx // 2), float(ny // 2)

    N = 32
    pos = circle_markers(cx0, cy0, R, N)
    vel = np.zeros_like(pos)

    tau = nu / (1.0 / 3.0) + 0.5
    guo_factor = 1.0 - 0.5 / tau

    s = LBM2DSolver(
        X=float(nx), Y=float(ny), Z=1.0, dx=1.0, dt=1.0,
        name='stokes', streaming_model=STREAMING_MODEL.AB,
    )
    s.set_viscosity(nu)

    # Periodic domain — fluid initially at rest
    s.set_BC(0, BC_FLOW.periodic)
    s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.periodic)
    s.set_BC(3, BC_FLOW.periodic)

    s.init_python()
    s.rho.from_numpy(np.ones((nx, ny, 1), dtype=np.float32))

    # IBM particle
    s.enable_ibm(IBM_MODEL.DIRECT_FORCING)
    s.ibm.set_markers(pos, vel)

    # Particle dynamics: gravity = buoyant weight on particle
    s.ibm.enable_particle(mass=float(mp), guo_f=float(guo_factor))
    s.ibm.particle_ext_force[None] = ti.Vector([0.0, F_buoy, 0.0])

    s.init_kernel()

    print(f"D={D}, g={g_val:.1e}, rhop={rhop}, rhof={rhof}, nu={nu}")
    print(f"mp={mp:.3f}, F_buoy={F_buoy:.6f}")
    print(f"v_stokes(sphere approx)={v_stokes:.6f}, Re_est={Re_est:.4f}")
    print(f"τ={tau:.3f}, guo_factor={guo_factor:.3f}")
    print()

    total_steps = 50000
    monitor_interval = 10000

    for step in range(total_steps):
        s.step()
        if step % monitor_interval == 0:
            vp = s.ibm.particle_vel[None]
            pp = s.ibm.particle_pos[None]
            # Force on fluid (raw IBM force)
            f_np = s.ibm.f_ibm.to_numpy()
            f_total = np.array([np.sum(f_np[:, :, :, 0]),
                                np.sum(f_np[:, :, :, 1])])
            # Effective drag = Guo-corrected IBM force (fluid on particle, with sign)
            F_drag_x = -guo_factor * f_total[0]
            F_drag_y = -guo_factor * f_total[1]
            print(f"  step {step:5d}: y={pp[1]:.2f}, vy={vp[1]:.6f}, "
                  f"F_drag_y={F_drag_y:.8f}, F_drag/F_buoy={F_drag_y/F_buoy:.4f}")

    # Terminal state
    vp = s.ibm.particle_vel[None]
    f_np = s.ibm.f_ibm.to_numpy()
    f_total_y = np.sum(f_np[:, :, :, 1])
    F_drag_y = -guo_factor * f_total_y

    force_ratio = F_drag_y / F_buoy

    print(f"\nTerminal: vy={vp[1]:.6f}")
    print(f"F_drag_y={F_drag_y:.8f}, F_buoy={F_buoy:.8f}")
    print(f"Drag/buoyancy ratio = {force_ratio:.4f} (expected ~1.0)")

    # Verify force balance at terminal velocity
    assert 0.7 < abs(force_ratio) < 1.3, (
        f"Force imbalance: drag={F_drag_y:.8f}, buoyancy={F_buoy:.8f}, "
        f"ratio={force_ratio:.4f}"
    )
    print("PASS — particle settling verified")
