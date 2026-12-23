ax  runs\_axprobe\T783_ax150_eqdepth_dx0p80\T783
3d  runs\_mesh_open\T783_3d150_dx0p80c\T783
dx = 8.0000e-04 m, t = 150.000 s (matched mesh, no chord)

| quantity | ax | 3D | 3D-ax |
|---|---|---|---|
| TS_center | 435.086 | 452.557 | +17.471 |
| TF_center | 436.186 | 453.810 | +17.623 |
| TS_surface | 593.690 | 609.197 | +15.507 |
| TF_surface | 615.759 | 628.336 | +12.577 |
| X_pct | 1.556 | 5.221 | +3.665 |

| criterion | reading | tolerance | verdict |
|---|---|---|---|
| C5 same-mesh dTS_center | +17.471 K (874% of tolerance) | 2.0 K | FAIL |
| C6 same-mesh dX | +3.665 pp (244% of tolerance) | 1.5 pp | FAIL |

**SAME-MESH FAIL**
