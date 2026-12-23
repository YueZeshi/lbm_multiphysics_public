# DEM validation evidence

- date: 2026-12-01T03:33:08
- branch: `develop` at `c6c5525d5` (dirty=True)
- python: 3.12.12 (D:\sylvain\projets\lbm_multiphysics\.venv\Scripts\python.exe)
- taichi: (1, 7, 4) on Windows-11-10.0.26200-SP0

Status is `PASS` only when every check passed; `SKIP` means the DEM package or an API entry was missing and is never counted as green (R59).

| gate | ndim | status | n_particles | checks | note |
|---|---|---|---|---|---|
| harness | 0 | PASS | 12 | 13/13 | oracle/metric/static self-tests |
| freefall | 2 | PASS | 1 | 5/5 |  |
| null-coupler | 2 | PASS | 1 | 5/5 |  |
| restitution | 2 | PASS | 2 | 8/8 | e=0.9 |
| restitution | 2 | PASS | 2 | 8/8 | e=0.5 |
| coulomb | 2 | PASS | 2 | 6/6 |  |
| coulomb-mu0 | 2 | PASS | 2 | 4/4 |  |
| wall | 2 | PASS | 1 | 4/4 |  |
| checkpoint | 2 | PASS | 3 | 4/4 |  |
| coupling | 2 | FAIL | 8 | 3/4 |  |
| coupling-control | 0 | FAIL | 0 | 0/1 | process aborted (exit 1); see stderr tail |
| one-way | 2 | PASS | 4 | 2/2 |  |
| freefall | 3 | PASS | 1 | 5/5 |  |
| null-coupler | 3 | PASS | 1 | 5/5 |  |
| restitution | 3 | FAIL | 2 | 7/8 | e=0.9 |
| restitution | 3 | FAIL | 2 | 4/8 | e=0.5 |
| coulomb | 3 | FAIL | 2 | 5/6 |  |
| coulomb-mu0 | 3 | FAIL | 2 | 3/4 |  |
| wall | 3 | PASS | 1 | 4/4 |  |
| checkpoint | 3 | PASS | 3 | 4/4 |  |
| decoupling | 0 | PASS | 4 | 3/3 | core=['_contact.py', '_core.py', '_io.py', '_neighbor.py'] bridge_refs=0 |
| packing | 2 | PASS | 120 | 5/5 | case=dem_2d_packing max_steps=12000 |
| packing | 3 | FAIL | 400 | 3/5 | case=dem_3d_packing max_steps=20000 |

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
contact_window                          0.000575   0.000311279   2.64e-04 PASS s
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
contact_window                           0.00076   0.000311279   4.49e-04 PASS s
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
[coupling] FAIL  ndim=2  n_particles=8
check                                      value        target        err ok   unit
n_particles                                    8             8   0.00e+00 PASS 1
cells                                       1600          1600   0.00e+00 PASS 1
two_way_exchange                     7.02607e-11         1e-12   0.00e+00 PASS kg*m/s
ledger_residual                         0.844118             0   8.44e-01 FAIL 1
```

## coupling-control (ndim=0)

```text
[coupling-control] FAIL  ndim=0  n_particles=0  process aborted (exit 1); see stderr tail
check                                      value        target        err ok   unit
process_completed                              0             1   1.00e+00 FAIL bool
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
[restitution] FAIL  ndim=3  n_particles=2  e=0.9
check                                      value        target        err ok   unit
n_particles                                    2             2   0.00e+00 PASS 1
separated                                      1             1   0.00e+00 PASS bool
e_measured                              0.889136           0.9   1.09e-02 PASS 1
v1_post                               0.00554318         0.005   5.43e-04 PASS m/s
v2_post                                0.0944568         0.095   5.43e-04 PASS m/s
momentum_err                         1.38778e-16             0   1.39e-16 PASS 1
energy_ratio                            0.895282         0.905   9.72e-03 PASS 1
contact_window                          0.000275   8.03719e-06   2.67e-04 FAIL s
```

## restitution (ndim=3)

```text
[restitution] FAIL  ndim=3  n_particles=2  e=0.5
check                                      value        target        err ok   unit
n_particles                                    2             2   0.00e+00 PASS 1
separated                                      1             1   0.00e+00 PASS bool
e_measured                               0.45968           0.5   4.03e-02 FAIL 1
v1_post                                 0.027016         0.025   2.02e-03 FAIL m/s
v2_post                                 0.072984         0.075   2.02e-03 FAIL m/s
momentum_err                         1.38778e-16             0   1.39e-16 PASS 1
energy_ratio                            0.605653         0.625   1.93e-02 PASS 1
contact_window                          0.000485   8.03719e-06   4.77e-04 FAIL s
```

## coulomb (ndim=3)

```text
[coulomb] FAIL  ndim=3  n_particles=2
check                                      value        target        err ok   unit
n_particles                                    2             2   0.00e+00 PASS 1
compressed                                     1             1   0.00e+00 PASS bool
normal_impulse                          0.275362          0.25   2.54e-02 FAIL m/s
friction_ratio                          0.397733           0.4   2.27e-03 PASS 1
slip_vs_cap                             0.109521           0.1   9.52e-03 PASS m/s
sliding_reachable                           0.25           0.1   0.00e+00 PASS m/s
```

## coulomb-mu0 (ndim=3)

```text
[coulomb-mu0] FAIL  ndim=3  n_particles=2
check                                      value        target        err ok   unit
n_particles                                    2             2   0.00e+00 PASS 1
compressed                                     1             1   0.00e+00 PASS bool
slip_abs                             0.000506337             0   5.06e-04 PASS m/s
normal_impulse                          0.275045          0.25   2.50e-02 FAIL m/s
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
settled_legs                                   2             2   0.00e+00 PASS 1
eps_high_minus_low                      0.175148         0.005   0.00e+00 PASS 1
diff_0                                  0.173124        -0.003   0.00e+00 PASS 1
diff_1                                0.00202465        -0.003   0.00e+00 PASS 1
```

## packing (ndim=3)

```text
[packing] FAIL  ndim=3  n_particles=400  case=dem_3d_packing max_steps=20000
check                                      value        target        err ok   unit
n_particles                                  400           400   0.00e+00 PASS 1
settled_legs                                   0             2   2.00e+00 FAIL 1
eps_high_minus_low                      0.013665         0.005   0.00e+00 PASS 1
diff_0                                 0.0178277        -0.003   0.00e+00 PASS 1
diff_1                               -0.00416273        -0.003   1.16e-03 FAIL 1
```

