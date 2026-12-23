import numpy as np
cases = [
    ("coarse", "runs/retest_qz_wool_biomass_bed_ax/fields_f100.npz", .0005, .0005),
    ("fine physical half", "runs/qz_bed_ax_half_dx_fixed_physical/fields_final.npz", .00025, .00025),
    ("fine physical quarter", "runs/qz_bed_ax_quarter_dx_fixed_physical/fields_final.npz", .000125, .000125),
    ("fine product match", "runs/qz_bed_ax_half_dx_sharp/fields_final.npz", .00025, .00025),
    ("fine lattice match", "runs/qz_bed_ax_half_dx_lattice_matched/fields_final.npz", .00025, .00025),
    ("normalized ramp", "runs/qz_bed_ax_darcy_ramp_normalized/fields_final.npz", .0005, .0005),
]
probes = [44.5, 45.0, 45.5, 59.0, 59.5, 60.0, 60.5, 61.0]
print("Physical unit output; fixed-physical fine changes lattice coefficients; matched-lattice changes SI properties.")
print("case z_mm axis_mm_s row1_mm_s ring_mm_s ur0_mm_s")
for name, path, dx, dt in cases:
    d = np.load(path)
    z, v, r = d['z'], d['v'], d['r_field']
    for p in probes:
        j = min(int(round((p*1e-3-z[0])/dx)), len(z)-1)
        uz=v[:,j,1]*dx/dt*1000
        print(name, f'{z[j]*1000:.2f}', f'{uz[0]:.3f}', f'{uz[1]:.3f}', f'{np.average(uz,weights=r):.3f}', f'{v[0,j,0]*dx/dt*1000:.3f}')
