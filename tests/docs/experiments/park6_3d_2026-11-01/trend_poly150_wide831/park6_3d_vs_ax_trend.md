# park6 3D vs ax 趋势一致性（阻力匹配 darcy=1e7）

- 3D 根：`runs/park6_3d_2026-11-01_w150poly`（tag=`3d`）
- ax 根：`runs\park6_ax_2026-11-02_dar1e7`
- 公共窗口按每温度两侧较短者截断，网格 1 s；`rel_rmse` = RMSE / |ax 曲线自身总变化|；`slope_ratio` = 3D 斜率 / ax 斜率。

| 系列 | T[K] | n | 窗口[s] | RMSE | 偏差(3D−ax) | rel_rmse | 斜率比 | t½ ax | t½ 3D | 判读 |
|---|---|---|---|---|---|---|---|---|---|---|
| TS_surface | 831 | 151 | 150 | 60.11 | +57.97 | 0.186 | 0.990 | 44.6 | 30.9 | trend agrees |
| TS_center | 831 | 151 | 150 | 36.07 | +26.5 | 0.224 | 1.483 | 106.7 | 100.5 | trend agrees |
| X | 831 | 151 | 150 | 6.102 | +3.732 | 0.713 | 3.578 | 132.1 | 121.8 | different trend |
