# benchmarks/vv3d — 3D 求解器的 V&V 参考算例

与 `benchmarks/vv2d/` 同一分工：这里放 3D 格式的验证（verification，对解析解）与确认
（validation，对第三方代码/权威数据）参考算例。**判决入口在 `tests/`**，本目录只提供可复算的
算例与参数。

## 目录

| 子目录 | 内容 | 对应判决 |
|---|---|---|
| `erfc_conduction_1d_openfoam/` | 1D 瞬态传导的 OpenFOAM `laplacianFoam` 算例包（第三方代码侧，参数与 LBM3D 逐一对齐） | `tests/flow/test_lbm3d_vv_ladder.py::TestThermalConductionErfc3D`（判据对解析解 `erfc`） |

## 约定

- 目录内放**算例与参数**，不放读数结论；结论与读数归 `tests/docs/experiments/` 与 `docs/audit/`
  （R68 / R72）。
- 第三方求解器算例只保留参数字典与运行说明；其原始数据包不入库（见 `.gitignore`）。
- 新算例先问一句：它是否给出**可判据**的量（对解析解或权威数据的误差）？给不出就不进这里。
