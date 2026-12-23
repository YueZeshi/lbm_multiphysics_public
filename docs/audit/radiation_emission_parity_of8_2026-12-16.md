# 辐射「只吸不发」口径复核（OF8，2026-12-16）

> 范围：Park 热厚颗粒 macro-TGA 对标（`T736`/`T783`/`T879`），`heterogeneousP1` + `borderAs`/`borderL`。
> 结论：我方的 `bandReemission: off` **不是** OF-faithful；OF8 参考算例的 border 层同时吸收和发射。
> 本文只改认知与文档，不改内核。依据：`docs/devlog/2026-11/2026-11-26.md` §e-2026-11-26-23/-24、
> `docs/design/acceptance_rescoping_2026-11-23.md` §8.41.5、WSL `yzs-8` 编译库符号/vtable、归档参考场。

## 1 我方内核的辐射源

`src/LBM/common/_thermal_base.py::solid_radiation` 与 `src/LBM/LBM_ax/_step_sources.py:1702-1728`：

### 1.1 表面/带表面通量臂（`surfaceFlux`，默认）

\[
q_{\mathrm{rad}}=\varepsilon\,\sigma\,(S/V)\,\bigl(T_{\mathrm{amb}}^4-T^4\bigr)\quad[\mathrm{W/m^3}]
\]

拆分：吸收项 \(\varepsilon\sigma(S/V)T_{\mathrm{amb}}^4\)，自发射项 \(-\varepsilon\sigma(S/V)T^4\)。
后者就是「颗粒向黑体环境的净辐射冷却」，默认存在。

`bandReemission: off`（默认 `on`）把括号里的 \(T^4\) 删掉：

\[
q_{\mathrm{rad}}^{\mathrm{off}}=\varepsilon\,\sigma\,(S/V)\,T_{\mathrm{amb}}^4
\]

这是纯吸收闭合；`src/LBM/app.py:2379-2394` 把合法值归一为 `on|off`，`_load_radiation_props` 在 `off` 时调
`lb.set_radiation_reemission(False)`。develop 上 ax 走自己的带源、遇该键响亮拒绝；远端分支
`fix/ax-band-reemission` 才把同一闭包接到 ax（尚未合入 develop）。

### 1.2 带体积臂（`bandForm: volumetric`）

\[
q=4\,a_s\,\sigma\,\bigl(T_{\mathrm{amb}}^4-T^4\bigr)
\]

同样含 \(T^4\) 发射；`off` 时只剩 \(4a_s\sigma T_{\mathrm{amb}}^4\)。

### 1.3 Rosseland（另一模型，互斥）

\[
k_{\mathrm{rad}}=\frac{16n^2\sigma T^3}{3\beta_R},\qquad
\beta_R=\frac{1.5(1-\varepsilon_{\mathrm{bed}})}{d_p}
\;\Rightarrow\;
\lambda_{\mathrm{rad}}=\frac{32\sigma d_p T^3}{9(1-\varepsilon_{\mathrm{bed}})}
\]

它把收发合并进等效导热，不产生表面源，与 `radiationProperties.deposition: band` 互斥。

## 2 OF8 参考算例实际算了什么

参考字典 `data/reference/of_case_macroTGA_879K/constant__radiationProperties` 头部为 `Version: 8`，关键键：

```text
heterogeneousRadiationModel  heterogeneousP1;
heterogeneousAbsorptionEmissionModel heterogeneousConstantAbsorptionEmission;
a       0;   as      0;   borderAs  180;
E       0.0; borderL 1.5e-3;
```

**`v2606` 修改版已弃用，不能用来判这份参考。** 本机 `yzs-8` 只有编译库
（`yzs-8/platforms/linux64GccDPInt32Opt/lib/libHGSradiationModels.so`），故以下为符号/vtable 级证据：

1. `heterogeneousConstantAbsorptionEmission` 构造函数只 `lookup` 五个键：`a`、`as`、`borderAs`、`E`、`borderL`；
   字典没有 `es`/`borderEs`，两者走基类默认零场。
2. 基类 vtable 偏移实测：`a(+0x18)`、`aCont(+0x20)`、`asCont(+0x38)`、`borderAsCont(+0x48)`、
   `e(+0x50)`、`esCont(+0x70)`、`borderEsCont(+0x80)`、`ECont(+0x90)`、`borderL(+0xa0)`。
3. `heterogeneousP1::calculate` 的虚调用只出现
   `aCont / asCont / borderAsCont / ECont / borderL / a / e`，**没有 `esCont`/`borderEsCont`**。
   ⇒ 固相与 border 的发射系数仍是 `as` / `borderAs`，与吸收同系数。

令 \(\chi\) 为固相指示（`whereIs`），\(F_b\) 为 `borderL` 派生的 border 几何因子，
\(\sigma_s\) 为散射系数，则 OF8 的 P1 方程为：

\[
\gamma=\frac{1}{3\bigl(a+a_s\chi+a_b F_b\bigr)+\sigma_s}
\]

\[
\nabla\!\cdot\!\bigl(\gamma\nabla G\bigr)
-\bigl(a+a_s\chi+a_b F_b\bigr)G
=
-4\Bigl[a\sigma T_g^4+\bigl(a_s\chi+a_b F_b\bigr)\sigma T_s^4\Bigr]
\]

固相能量方程收到的源项（`solidSh()`，经 `porousGasificationFoam/radiation.H` 注入 `radiationF`）：

\[
Sh_s=\bigl(a_s+a_b F_b\bigr)\bigl(G-4\sigma T_s^4\bigr)\chi
\]

气相的常数/线性部分为：

\[
R_p=4e\sigma,\qquad R_u=aG-E
\]

其中 \(a_b=\texttt{borderAs}\)，\(E\) 的量纲为 `kg m^-1 s^-3` = W/m³，是**额外气相发射源**，
不是发射率，也不是固相发射开关。本算例 \(a=0\)、\(E=0\) 只让气相辐射源为零；\(a_s=0\) 只关体相固相吸收。
border 层仍有 \(a_bF_b(G-4\sigma T_s^4)\)：**吸收与发射都在，且同系数**。

## 3 参考场读数独立佐证

`docs/devlog/2026-11/2026-11-26.md` §e-2026-11-26-24 记录：OF 归档 `radiationSh @ 592 K = 51.35 W`，
而 \(4\pi R^2\sigma(879^4-592^4)=54.5\,\mathrm{W}\)，比值 0.942；
与 \(1-e^{-180\times1.5\mathrm{e}{-3}}=0.2366\)、两侧乘 4 后的 0.946 同族。
该源随 \(T_s\) 变化，符合净交换 \((T_{\mathrm{amb}}^4-T_s^4)\)；若只有吸收，应是无关的常量 \(T_{\mathrm{amb}}^4\)。

## 4 与既有文档的关系（口径冲突裁定）

- `docs/design/acceptance_rescoping_2026-11-23.md` §8.41.5 写 `borderAs*(G − 4σTs⁴)`，正确。
- 同文档 §8.69.3 把 `E 0.0` 注成「无再发射」，以及远端 `fix/ax-band-reemission` 的
  远端分支 `fix/ax-band-reemission` 的 2026-12-16 OF 一致性报告（文件名 `ax_of_parity_resolution_study_2026-12-16.md`，尚未合入 develop）§9 称「OF runs E = 0 (no diffuse emission)」，
  均属误读：`E` 不是固相发射系数。
- 我方 `bandReemission: off` 删除的 \(-T^4\) 正是 OF 保留的项，因此**不能称为 OF parity**。

## 5 对后续开发的约束

1. 物理腿保持 `bandReemission: on`；`off` 只能命名为「人为关发射的敏感性臂」。
2. 现有 off 腿的超热与该结论一致：M3a（gain 0.584179）150 s 表面 864.648 K > 783 K 炉温；
   T736 2 mm / 100 s 的 off 臂壳层 617.7 → 662.3 K（OF 510.8），球心 396.9 → 405.6 K（OF 405.9）。
3. 换闭合时必须同时重标总吸收率 \(\mathrm{gain}=1-e^{-\mathrm{passes}\,a_s\,\lambda}\)（一个自由度），
   并对表面与球心两个探针一起判；`a_s=180`、`\lambda=1.5\,\mathrm{mm}` 是照抄 OF 的参数值，不是不变量。
4. OF 的 `G=4\sigma T_{\mathrm{amb}}^4` 与 surfaceFlux 臂的 \(\sigma(T_{\mathrm{amb}}^4-T^4)\) 差一个 4；
   写系数时必须同基准，见 §e-2026-11-26-24 的 5.7 % 校正。
5. 若要真正复刻 OF，路径是移植 P1 的 \(G\) 场 + border 收发，或至少引入独立发射系数
   （OF8 基类已有 `es`/`borderEs` 槽位），而不是用布尔开关删掉整个 \(T^4\) 项。

## 6 证据路径

- `data/reference/of_case_macroTGA_879K/constant__radiationProperties`
- 本机 WSL：`/home/yzs/OpenFOAM/yzs-8/platforms/linux64GccDPInt32Opt/lib/libHGSradiationModels.so`
  （符号、`strings -t x`、vtable 重定位、虚调用反汇编）
- `src/LBM/common/_thermal_base.py`、`src/LBM/LBM_ax/_step_sources.py`、`src/LBM/app.py`
- `docs/devlog/2026-11/2026-11-26.md` §e-2026-11-26-23/-24
- `docs/design/acceptance_rescoping_2026-11-23.md` §8.41.5 / §8.69.3
- 远端分支 `fix/ax-band-reemission`：`ax_of_parity_resolution_study_2026-12-16.md`（未合入 develop）
