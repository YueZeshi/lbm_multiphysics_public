# ax 定向 z 面 ∩ 轴线角格的种子极化病理（ 定性，未修——专项立项）

## 现象

micro-TGA 配置（strict + 射流入口 0.04 LU + mode 20 + DX=2.5e-4/DT=1e-3）：

- **step-0 对角线读数**：`u_max=0.30000`（VELOCITY_LIMIT 顶格）+ `N2=5.6e13`
  （物种积分爆炸——species BC 盖章读入爆掉的流场状态，次生）；
- 两种结局随原子操作线程序随机：**自愈**（10k 步 verify 无 NaN，u_max 回落
  0.04，N2 回落 33）或**困死**（生产跑 90 万步，`v[0,1][0]`——轴行入口面
  上方一格的 u_r——从 step≤100 起 NaN 持续不消散，其余全场正常演化）；
- 定位：`max|ur|=0.2392 at (i=0, j=95)` 即**轴线∩出口角格**（darcy 2.5e6
  有限变体）；6e10 强阻力时样品区阻力梯度把扰动放大成 NaN。

## 解析根因（1% 吻合）

0.2392 = `(1/(6·r_lu))·r_lu/(r_lu+τ/3)` 在 r_lu=0.5、τ_paper=0.572 的解析值
**0.2413**——strict 论文种子重构的轴线极化项。

机理链：`_z_flow_bc_point` 的 strict 逆映射 stamp 在轴线行（i=0）写入
`u0_stamp_r = −1/(6·r_lu) = −0.333` 的**r-非对称平衡分布**（角格自身经
`_macro_local` 读回 ur≈0 正确——43713f0e 修的就是这个）；但**流送在下一次
step 把这个 r-非对称分布的动量导出给邻居行 (0,1)**，邻居读出巨幅 ur →
限幅器/NaN。stamp 的"读回正确"≠"流送无害"——轴行 stamp 需要的是
r-反射对称分布，不是 interior 逆映射。

## 排除项（配置成分二分，`_tmp/variant_probe.py`）

换热置零 ✗、mode 0 ✗、去 TF ramp ✗、去辐射 ramp ✗——均不改变病理；
darcy 量级只调制 NaN-vs-限幅器结局。与 43713f0e 无关：4eb09793（其之前）
同样复现（naive stamp 的 +1/(6 r_lu) 读回极化，43713f0e 提交信息自述的同
一疾病的前身）。**strict 论文种子的角格闭合从未存在过**——43713f0e 的
duct 夹具（dx=dt=1、无阻力梯度）恰好落在自愈侧，未暴露。

## 为什么历史基准没撞

d70d4a2d（8-20）时代的 macro-TGA = 闭盒 + 壁面 BC，不经过定向 z 面盖章
（`_Z_DIRECTED` 门）；r15 薄层 = legacy（重构无种子项）——90 万步干净。
首次踩响 = micro-TGA（strict + 定向入口 + 强阻力试样）。

## 修复方向（专项）

1. **轴行 stamp 对称化**：i==0 的定向 z 面 stamp 丢弃 interior 逆映射种子，
   改用 r-反射对称分布（同 `_source_axis` 丢几何因子的先例）——需与
   `_axis_iso_equilibrium` 门联推（四件套全有或全无的约束是否适用于角格）；
2. **或** 给 loader 加 `axisSymmetricClosure` 配置键武装四件套（API 已有，
   `_io.py:394`），生产配置统一开启后角格 ur 由 iso 门钳零；
3. 验收集：`test_guo2009_directed_z_bc`（duct）+ quiescent + 微观判据
   "step-0 u_max < 0.1 且 N2 积分 < 1e4"（本配置族的白盒信号，现值
   0.3/5.6e13）。

## 附带修复（本日已提交 eb2a93af）

`AxialInput.load_stl` 此前丢弃全部 kwargs——`volumeFraction: true` 的
strict PLIC（interface_area 面积补丁）在 ax 从未产出，
`surfaceAreaMode=strictGeometry` 对 ax 全 zone 不可用。现转发旗标并返回
metrics 4 元组；micro-TGA verify：`target area=5.0265e-5 m²（=4πR² 精确），
distributed 与 target 机器精度一致，surface cells=31`。
回归 `test_strict_geometry_surface_area` 18/18。
