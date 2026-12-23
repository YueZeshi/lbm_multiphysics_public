# LBM_ax 理论对比迭代记录（）

## 本轮目标

对当前 `LBM_ax` 的流场、温度场、浓度场和化学反应路径，依据仓库中的 Hagen–Poiseuille、D2Q5 Fourier/圆柱扩散、绝对浓度守恒、Arrhenius 解析积分及 Park/Zuk 参考记录进行复核。

## 理论基准与当前结论

### 1. 流场

- 轴向圆管流采用 Hagen–Poiseuille：
  `u_z(r)=F_z (R_eff²-r²)/(4ν)`。
- 轴心采用交错半格坐标 `r=(i+0.5)dx`；外壁是 `δ=1/2` 的 ghost-node 外推
  （Guo2009 Eqs.48–50），Poiseuille 验收给出的**有效壁面半径**
  `R_eff=(nr+2/3)dx` —— 它是分析对比与壁–颗粒间距所用的口径，
  不是"无滑移面恰在 nr·dx"。
- 所有 ax 内核都按 `τ=3ν_lu+0.5`（`omega=1/τ`）碰撞；**不存在 `τ=6ν/ρ` 补偿**——
  2026-09-30 的代码更正（`LBM_ax/_io.py::set_viscosity`）已确认 src/ 中没有该补偿，
  恢复它会造成双重修正。
- 非强制格式下 `ν_eff=τ/6=0.5ν+1/12` 的偏置**不被付出**：`_macro_local` 把平衡态建在
  半移位速度 `u0+a/2` 上，而源项给的是全增量，因此实现出来的单步映射不是未移位那一支。
  验收实测 `ν_eff` 与目标差 +4.6e-4（`tests/axisym/test_ax_poiseuille_theory.py`）。
- 已有理论测试覆盖抛物线形状、ν_eff、几何半径和未补偿负对照。AA 壁面仍保留文档记录的单缓冲 0.3–0.7% 结构性误差，不应按 AB 阈值验收。

### 2. 温度场

- 轴向正弦 Fourier 测试与均匀场测试通过，说明轴向扩散和基本守恒路径合理。
- 但径向轴对称热传导仍有已知模型差异：`H=rT` 的纯位移守恒与 r-ratio 浓度保持不能同时精确满足圆柱方程；Park/Zuk 对标记录中 AX 表面温度和升温时间仍与 3D/OF 有明显差异。
- 本轮确认化学 subcycle 不应屏蔽每步的换热、辐射或圆柱热源；已移除 TF/TS 对 `_chem_source_active` 的错误 gate。

### 3. 浓度场

- 物种的守恒量是绝对浓度分布 `H`，不是质量分数 `S`。
- 现有 BGK/MRT、AB/AA 小规模闭盒测试覆盖标准浓度范围，并验证绝对质量守恒。
- 高浓度 `phi >> rho` 仍是研究级风险：纯位移可保质量，但会造成径向浓度稀释；文档已记录极端浓度 burst drift，不能宣称完整圆柱浓度方程已解决。
- 本轮补强标准 AA 物种碰撞，使 inactive chemistry step 显式将 `dS` 置零，不依赖宏观阶段的隐式清零。

### 4. 化学反应

- 固相反应由 TS 驱动，纯气相反应由 TF 驱动；反应速率采用 Arrhenius LUT 与解析指数积分。
- 已修复并回归化学 subcycle：interval=N 时仅每 N 步计算反应，物种输运仍每步执行，反应源按下一步标量碰撞时序消费。
- active 判断现在同时考虑 `chemistry_field_delay` 和 subcycle counter。
- checkpoint 保存 subcycle interval、counter、active/source marker。

## 本轮验证

通过：

```text
8 passed — native Guo2009 equations + format contracts
2 passed — Zhou2008 contract/oracle/static subset
2 passed — AX thermal smoke (AB/AA)
2 passed — AX chemistry subcycle regression
compileall + git diff --check
```

## 尚未关闭的物理风险

1. AX 径向热传导与完整圆柱 Fourier 方程的系统偏差；
2. 极端浓度下纯位移守恒与圆柱浓度剖面的兼容性；
3. 非零反应热的 AX TS/TF 能量路由尚缺独立理论验收；
4. thermal + chemistry + porous + radiation 的组合闭环尚缺小网格定量测试；
5. AX checkpoint 的 species schema/FIX 状态校验仍需补充。

这些问题需要分别用制造解、冷热固流换热守恒、反应热符号/幅值和完整 checkpoint/restart 测试继续推进，不能以当前轴向 Fourier 或无热反应测试替代。
