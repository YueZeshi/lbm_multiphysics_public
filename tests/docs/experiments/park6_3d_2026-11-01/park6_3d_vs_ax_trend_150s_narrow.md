# park6 3D vs ax 趋势一致性（阻力匹配 darcy=1e7）

- 3D 根：`runs/park6_3d_2026-11-01_w150poly`（tag=`3d`）
- ax 根：`runs\park6_ax_2026-11-02_dar1e7_narrow`
- 公共窗口按每温度两侧较短者截断，网格 1 s；`rel_rmse` = RMSE / |ax 曲线自身总变化|；`slope_ratio` = 3D 斜率 / ax 斜率。

| 系列 | T[K] | n | 窗口[s] | RMSE | 偏差(3D−ax) | rel_rmse | 斜率比 | t½ ax | t½ 3D | 判读 |
|---|---|---|---|---|---|---|---|---|---|---|
| TS_surface | 879 | 151 | 150 | 64.29 | +58.42 | 0.180 | 1.197 | 34.2 | 34.9 | trend agrees |
| TS_center | 879 | 151 | 150 | 31.04 | +23.09 | 0.157 | 1.321 | 103.4 | 97.0 | trend agrees |
| X | 879 | 151 | 150 | 6.562 | +4.698 | 0.214 | 1.565 | 122.2 | 111.1 | trend agrees |
