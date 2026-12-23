# DEM validation evidence

- date: 2026-12-01T15:40:13
- branch: `develop` at `a72171634` (dirty=True)
- python: 3.12.12 (D:\sylvain\projets\lbm_multiphysics\.venv\Scripts\python.exe)
- taichi: (1, 7, 4) on Windows-11-10.0.26200-SP0
- coverage: 23/23 gates (complete)
- summary: 23 gates, 0 FAIL, 0 SKIP

Status is `PASS` only when every check passed; `SKIP` means the DEM package or an API entry was missing and is never counted as green (R59).

| gate | ndim | status | n_particles | checks | note |
|---|---|---|---|---|---|
| harness | 0 | PASS | 12 | 13/13 | oracle/metric/static self-tests |
| freefall | 2 | PASS | 1 | 5/5 |  |
| null-coupler | 2 | PASS | 1 | 5/5 |  |
| restitution | 2 | PASS | 2 | 9/9 | e=0.9 |
| restitution | 2 | PASS | 2 | 9/9 | e=0.5 |
| coulomb | 2 | PASS | 2 | 6/6 |  |
| coulomb-mu0 | 2 | PASS | 2 | 4/4 |  |
| wall | 2 | PASS | 1 | 4/4 |  |
| checkpoint | 2 | PASS | 3 | 4/4 |  |
| coupling | 2 | PASS | 4 | 5/5 |  |
| coupling-control | 2 | PASS | 0 | 2/2 |  |
| one-way | 2 | PASS | 4 | 2/2 |  |
| freefall | 3 | PASS | 1 | 5/5 |  |
| null-coupler | 3 | PASS | 1 | 5/5 |  |
| restitution | 3 | PASS | 2 | 9/9 | e=0.9 |
| restitution | 3 | PASS | 2 | 9/9 | e=0.5 |
| coulomb | 3 | PASS | 2 | 6/6 |  |
| coulomb-mu0 | 3 | PASS | 2 | 4/4 |  |
| wall | 3 | PASS | 1 | 4/4 |  |
| checkpoint | 3 | PASS | 3 | 4/4 |  |
| decoupling | 0 | PASS | 4 | 3/3 | core=['_contact.py', '_core.py', '_io.py', '_neighbor.py'] bridge_refs=0 |
| packing | 2 | PASS | 120 | 6/6 | case=dem_2d_packing max_steps=12000 |
| packing | 3 | PASS | 400 | 6/6 | case=dem_3d_packing max_steps=14000 |

## harness (ndim=0)

```text
[harness] PASS  ndim=0  n_particles=12  oracle/metric/static self-tests
check                                      value        target        err ok   unit
oracle_freefall_exact                          1             1   0.00e+00 PASS bool
oracle_restitution_pair                        1             1   0.00e+00 PASS bool
oracle_solid_measure                           1             1   0.00e+00 PASS bool
oracle_bed_porosity                            1             1   0.00e+00 PASS bool
metrics_freefall_live                          1             1   0.00e+00 PASS bool
metrics_restitution_closure                    1             1   0.00e+00 PASS bool
metrics_restitution_rejects                    1             1   0.00e+00 PASS bool
metrics_check_kinds                            1             1   0.00e+00 PASS bool
metrics_packing_and_settle                     1             1   0.00e+00 PASS bool
metrics_coulomb_cap                            1             1   0.00e+00 PASS bool
scanner_catches_import                         1             1   0.00e+00 PASS bool
scanner_catches_lbm_attr                       1             1   0.00e+00 PASS bool
rows                                          12            10   0.00e+00 PASS count
```

## freefall (ndim=2)

```text
[freefall] PASS  ndim=2  n_particles=1
check                                      value        target        err ok   unit
n_particles                                    1             1   0.00e+00 PASS 1
reference_drop                             0.015         0.001   0.00e+00 PASS m
particle_moved                         0.0151697        0.0075   0.00e+00 PASS m
position_err_over_drop               1.94983e-13             0   1.95e-13 PASS 1
velocity_err_over_speed              2.72745e-13             0   2.73e-13 PASS 1
```

## null-coupler (ndim=2)

```text
[null-coupler] PASS  ndim=2  n_particles=1
check                                      value        target        err ok   unit
n_particles                                    1             1   0.00e+00 PASS 1
reference_drop                             0.009         0.001   0.00e+00 PASS m
particle_moved                        0.00913859        0.0045   0.00e+00 PASS m
position_err_over_drop               3.08395e-14             0   3.08e-14 PASS 1
velocity_err_over_speed              1.91513e-14             0   1.92e-14 PASS 1
```

## restitution (ndim=2)

```text
[restitution] PASS  ndim=2  n_particles=2  e=0.9
check                                      value        target        err ok   unit
n_particles                                    2             2   0.00e+00 PASS 1
separated                                      1             1   0.00e+00 PASS bool
e_measured                               0.89995           0.9   5.01e-05 PASS 1
v1_post                               0.00500251         0.005   2.51e-06 PASS m/s
v2_post                                0.0949975         0.095   2.51e-06 PASS m/s
momentum_err                                   0             0   0.00e+00 PASS 1
energy_ratio                            0.904955         0.905   4.51e-05 PASS 1
contact_window                         0.0003125   0.000311279   1.22e-06 PASS s
contact_resolved                       0.0003125   7.78197e-05   0.00e+00 PASS s
```

## restitution (ndim=2)

```text
[restitution] PASS  ndim=2  n_particles=2  e=0.5
check                                      value        target        err ok   unit
n_particles                                    2             2   0.00e+00 PASS 1
separated                                      1             1   0.00e+00 PASS bool
e_measured                              0.498937           0.5   1.06e-03 PASS 1
v1_post                                0.0250531         0.025   5.31e-05 PASS m/s
v2_post                                0.0749469         0.075   5.31e-05 PASS m/s
momentum_err                         2.77556e-15             0   2.78e-15 PASS 1
energy_ratio                            0.624469         0.625   5.31e-04 PASS 1
contact_window                           0.00032   0.000311279   8.72e-06 PASS s
contact_resolved                         0.00032   7.78197e-05   0.00e+00 PASS s
```

## coulomb (ndim=2)

```text
[coulomb] PASS  ndim=2  n_particles=2
check                                      value        target        err ok   unit
n_particles                                    2             2   0.00e+00 PASS 1
compressed                                     1             1   0.00e+00 PASS bool
normal_impulse                           0.24825          0.25   1.75e-03 PASS m/s
friction_ratio                          0.402528           0.4   2.53e-03 PASS 1
slip_vs_cap                            0.0999278           0.1   7.22e-05 PASS m/s
sliding_reachable                           0.25           0.1   0.00e+00 PASS m/s
```

## coulomb-mu0 (ndim=2)

```text
[coulomb-mu0] PASS  ndim=2  n_particles=2
check                                      value        target        err ok   unit
n_particles                                    2             2   0.00e+00 PASS 1
compressed                                     1             1   0.00e+00 PASS bool
slip_abs                              0.00186849             0   1.87e-03 PASS m/s
normal_impulse                          0.250237          0.25   2.37e-04 PASS m/s
```

## wall (ndim=2)

```text
[wall] PASS  ndim=2  n_particles=1
check                                      value        target        err ok   unit
n_particles                                    1             1   0.00e+00 PASS 1
rel_penetration                               -0          0.05   0.00e+00 PASS 1
rest_offset                                    0             0   0.00e+00 PASS 1
normal_velocity_after                  4.905e-06             0   4.90e-06 PASS m/s
```

## checkpoint (ndim=2)

```text
[checkpoint] PASS  ndim=2  n_particles=3
check                                      value        target        err ok   unit
n_particles                                    3             3   0.00e+00 PASS 1
advance_before_save                      0.00012         1e-06   0.00e+00 PASS m
pos_roundtrip                                  0             0   0.00e+00 PASS m
vel_roundtrip                                  0             0   0.00e+00 PASS m/s
```

adaptations: ['checkpoint written via DEMSystem.save()']

## coupling (ndim=2)

```text
[coupling] PASS  ndim=2  n_particles=4
check                                      value        target        err ok   unit
n_particles                                    4             4   0.00e+00 PASS 1
cells                                        256           256   0.00e+00 PASS 1
two_way_exchange                     1.05216e-09         1e-10   0.00e+00 PASS kg*m/s
booked_residual                      5.73727e-11             0   5.74e-11 PASS 1
ledger_residual                      0.000856932             0   8.57e-04 PASS 1
```

## coupling-control (ndim=2)

```text
[coupling-control] PASS  ndim=2  n_particles=0
check                                      value        target        err ok   unit
seeded_flow                          1.91999e-06             0   0.00e+00 PASS kg*m/s
momentum_drift                                 0             0   0.00e+00 PASS 1
```

## one-way (ndim=2)

```text
[one-way] PASS  ndim=2  n_particles=4
check                                      value        target        err ok   unit
n_particles                                    4             4   0.00e+00 PASS 1
fluid_momentum_drift                 5.70435e-06             0   5.70e-06 PASS 1
```

## freefall (ndim=3)

```text
[freefall] PASS  ndim=3  n_particles=1
check                                      value        target        err ok   unit
n_particles                                    1             1   0.00e+00 PASS 1
reference_drop                             0.015         0.001   0.00e+00 PASS m
particle_moved                         0.0159724        0.0075   0.00e+00 PASS m
position_err_over_drop               9.07145e-13             0   9.07e-13 PASS 1
velocity_err_over_speed              8.88734e-13             0   8.89e-13 PASS 1
```

## null-coupler (ndim=3)

```text
[null-coupler] PASS  ndim=3  n_particles=1
check                                      value        target        err ok   unit
n_particles                                    1             1   0.00e+00 PASS 1
reference_drop                             0.009         0.001   0.00e+00 PASS m
particle_moved                        0.00961841        0.0045   0.00e+00 PASS m
position_err_over_drop               1.03524e-12             0   1.04e-12 PASS 1
velocity_err_over_speed              5.04874e-13             0   5.05e-13 PASS 1
```

## restitution (ndim=3)

```text
[restitution] PASS  ndim=3  n_particles=2  e=0.9
check                                      value        target        err ok   unit
n_particles                                    2             2   0.00e+00 PASS 1
separated                                      1             1   0.00e+00 PASS bool
e_measured                              0.899945           0.9   5.52e-05 PASS 1
v1_post                               0.00500276         0.005   2.76e-06 PASS m/s
v2_post                                0.0949972         0.095   2.76e-06 PASS m/s
momentum_err                         1.38778e-16             0   1.39e-16 PASS 1
energy_ratio                             0.90495         0.905   4.97e-05 PASS 1
contact_window                       8.03719e-06   8.03719e-06   0.00e+00 PASS s
contact_resolved                     8.03719e-06    2.0093e-06   0.00e+00 PASS s
```

## restitution (ndim=3)

```text
[restitution] PASS  ndim=3  n_particles=2  e=0.5
check                                      value        target        err ok   unit
n_particles                                    2             2   0.00e+00 PASS 1
separated                                      1             1   0.00e+00 PASS bool
e_measured                              0.503686           0.5   3.69e-03 PASS 1
v1_post                                0.0248157         0.025   1.84e-04 PASS m/s
v2_post                                0.0751843         0.075   1.84e-04 PASS m/s
momentum_err                                   0             0   0.00e+00 PASS 1
energy_ratio                             0.62685         0.625   1.85e-03 PASS 1
contact_window                       8.03719e-06   8.03719e-06   0.00e+00 PASS s
contact_resolved                     8.03719e-06    2.0093e-06   0.00e+00 PASS s
```

## coulomb (ndim=3)

```text
[coulomb] PASS  ndim=3  n_particles=2
check                                      value        target        err ok   unit
n_particles                                    2             2   0.00e+00 PASS 1
compressed                                     1             1   0.00e+00 PASS bool
normal_impulse                           0.25357          0.25   3.57e-03 PASS m/s
friction_ratio                          0.397798           0.4   2.20e-03 PASS 1
slip_vs_cap                              0.10087           0.1   8.70e-04 PASS m/s
sliding_reachable                           0.25           0.1   0.00e+00 PASS m/s
```

## coulomb-mu0 (ndim=3)

```text
[coulomb-mu0] PASS  ndim=3  n_particles=2
check                                      value        target        err ok   unit
n_particles                                    2             2   0.00e+00 PASS 1
compressed                                     1             1   0.00e+00 PASS bool
slip_abs                              0.00045801             0   4.58e-04 PASS m/s
normal_impulse                          0.253297          0.25   3.30e-03 PASS m/s
```

## wall (ndim=3)

```text
[wall] PASS  ndim=3  n_particles=1
check                                      value        target        err ok   unit
n_particles                                    1             1   0.00e+00 PASS 1
rel_penetration                               -0          0.05   0.00e+00 PASS 1
rest_offset                                    0             0   0.00e+00 PASS 1
normal_velocity_after                  4.905e-06             0   4.90e-06 PASS m/s
```

## checkpoint (ndim=3)

```text
[checkpoint] PASS  ndim=3  n_particles=3
check                                      value        target        err ok   unit
n_particles                                    3             3   0.00e+00 PASS 1
advance_before_save                      0.00012         1e-06   0.00e+00 PASS m
pos_roundtrip                                  0             0   0.00e+00 PASS m
vel_roundtrip                                  0             0   0.00e+00 PASS m/s
```

adaptations: ['checkpoint written via DEMSystem.save()']

## decoupling (ndim=0)

```text
[decoupling] PASS  ndim=0  n_particles=4  core=['_contact.py', '_core.py', '_io.py', '_neighbor.py'] bridge_refs=0
check                                      value        target        err ok   unit
scanner_teeth                                  1             1   0.00e+00 PASS bool
files_read                                     4             3   0.00e+00 PASS files
violations                                     0             0   0.00e+00 PASS hits
```

## packing (ndim=2)

```text
[packing] PASS  ndim=2  n_particles=120  case=dem_2d_packing max_steps=12000
check                                      value        target        err ok   unit
n_particles                                  120           120   0.00e+00 PASS 1
settled_friction_legs                          2             2   0.00e+00 PASS 1
max_overlap_rel                       0.00238644          0.02   0.00e+00 PASS 1
eps_high_minus_low                      0.181022         0.005   0.00e+00 PASS 1
diff_0                                  0.181018        -0.003   0.00e+00 PASS 1
diff_1                                3.5101e-06        -0.003   0.00e+00 PASS 1
```

## packing (ndim=3)

```text
[packing] PASS  ndim=3  n_particles=400  case=dem_3d_packing max_steps=14000
check                                      value        target        err ok   unit
n_particles                                  400           400   0.00e+00 PASS 1
settled_friction_legs                          2             2   0.00e+00 PASS 1
max_overlap_rel                      0.000259849          0.02   0.00e+00 PASS 1
eps_high_minus_low                      0.284663         0.005   0.00e+00 PASS 1
diff_0                                  0.284663        -0.003   0.00e+00 PASS 1
diff_1                               5.04801e-08        -0.003   0.00e+00 PASS 1
```

