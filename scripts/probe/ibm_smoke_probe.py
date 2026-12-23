"""Smoke test: IBM stationary markers induce no-slip condition."""
import numpy as np
import taichi as ti

if __name__ == "__main__":
    ti.init(arch=ti.cpu, default_fp=ti.f32, log_level=ti.WARN)

    from LBM.LBM2D import LBM2DSolver
    from LBM.util.flag import BC_FLOW, IBM_MODEL, STREAMING_MODEL

    # Small domain: cross-flow over a stationary line of 5 markers
    # Approach flow U=0.05, markers should force u→0
    nx, ny = 40, 20
    s = LBM2DSolver(X=float(nx), Y=float(ny), Z=1.0, dx=1.0, dt=1.0,
                    name='ibm_smoke', streaming_model=STREAMING_MODEL.AB)
    s.set_viscosity(0.02)
    s.set_BC(0, BC_FLOW.inlet)
    s.set_BC(1, BC_FLOW.outlet)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)
    s.set_v_BC_value(0, [0.05, 0.0, 0.0])

    # Line of 5 markers at center
    markers = np.column_stack([
        np.full(5, 15.0, dtype=np.float32),
        np.array([8, 9, 10, 11, 12], dtype=np.float32),
    ])
    vel = np.zeros_like(markers)

    s.enable_ibm(IBM_MODEL.DIRECT_FORCING)
    s.ibm.set_markers(markers, vel)
    s.init_simulation()

    # Run 100 steps
    for step in range(100):
        s.step()

    # Check velocity at marker positions → should be near zero (no-slip)
    v = s.v.to_numpy()
    for i, (mx, my) in enumerate(markers):
        cx, cy = int(mx), int(my)
        ux, uy = v[cx, cy, 0, 0], v[cx, cy, 0, 1]
        print(f'Marker {i} ({mx:.0f},{my:.0f}): u=({ux:.4f}, {uy:.4f})')

    # Also check f_ibm force direction (should oppose flow = negative x)
    f_ibm = s.ibm.f_ibm.to_numpy()
    f_max = np.max(np.abs(f_ibm))
    print(f'Max |f_ibm| = {f_max:.6f}')
    print('Smoke test done')
