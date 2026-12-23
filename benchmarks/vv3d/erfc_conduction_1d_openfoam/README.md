# OpenFOAM 标准算例：1D 瞬态传导（与 LBM3D `TestThermalConductionErfc3D` 参数逐一对齐）

用途：为 `tests/flow/test_lbm3d_vv_ladder.py::TestThermalConductionErfc3D` 提供第三方代码侧的
可复核算例（跨代码差异测试）。物理：半无限传导 T(x,t)=T0·erfc(x/2√(αt))，α=1e-4 m²/s，
dx=1e-4 m，dt=1e-5 s，300 步（t=3e-3 s）。

## 运行（任意 OpenFOAM ≥ v2012，ESI 版）

    blockMesh
    laplacianFoam

## 对比量

    # 采样 T(x, t=3e-3)（x = i·1e-4 m, i=0..59）
    # 与 LBM3D 侧 TS.S[:,0,0] 及解析解 erfc(x/2√(αt)) 逐点比较

## LBM3D 参考值

    rel-L2(interior) = 0.075%   max_abs = 4e-4   face T = 1.0000

## 完整热解算例（下一步）

    球形多孔颗粒+Arrhenius 分解需 chtMultiRegionFoam + fvOptions
    scalarCodedSource（参数映射见 docs/audit/format_formula_unified_audit_2026-09-30.md）

## 来源

    2026-09-18 随 3D erfc 传导验证一并入库（commit 055a51f2）；2026-11-01 从仓库根
    openfoam/ 迁到 benchmarks/vv3d/（内容未改，只修本文件里失效的指路与空括号）。
