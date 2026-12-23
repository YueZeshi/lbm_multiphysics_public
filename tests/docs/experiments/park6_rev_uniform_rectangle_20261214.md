# Park6 均质 REV 矩形床研究记录

## 参考颗粒算例

正式 Park6 Table 10 颗粒解析算例位于 `/data/yuezeshi/lbm_multiphysics/runs/packed_disks_2d_thermochem_200um_phi50_park6_table10_20261210`。step 15,968,000、t=798.4 s、`species_done=true`；wood/intermediate/tar 最大值为2.64e-34、5.9936e-4、0 solver units，完成阈值6e-4。条件：20×40 mm，400×800，dx=dt=50 μm，1070个200 μm圆盘，入口/墙温500 K，500→1000 K、20 K/min，Darcy系数1e8 m⁻²，六个Park 2010 Table 10反应。

## REV等效口径

本任务使用相同网格上的均匀矩形床，不改变全域边界、入口和热程序。2D圆盘投影占据率只用于这个2D比较，不能直接外推为3D体积分数。颗粒切格场在x=8.5–11.5 mm、活动y行(去除上/下墙行)的平均cut-cell occupancy为O=0.27980107；切格solid为(1−φ_material)·O，材料/颗粒内孔隙率φ_material=0.5，因此床体积平均solid约0.1399005、总床孔隙率约0.8600995。统一固相的`set_porous_solid`要传材料porosity 0.5及uniform fractional occupancy O；setter据此生成同一个均匀solid比例，而不是把总床ε再次用作材料porosity。

初始体积密度和换热面积以切格平均匹配：bulk apparent rho约167.88 kg/m³，SAV约279.80 m²/m³-bed，h=500 W/m²K；固相cp=1500 J/kgK、alpha_s=2.17e-7 m²/s，k_eff=alpha·rho_bulk·cp。比较物种初值采用局部wood浓度600 solver units并乘uniform occupancy O，因而全域积分约8.038e6，与颗粒算例一致，停止maxwood/threshold仍按600×1e-6=6e-4定义。该浓度/峰值是solver units，不代表kg或产率。

源Park6仅提供线性Darcy项，不包含Forchheimer系数。物理Darcy系数必须从checkpoint `coefDarcy`除以dx²还原；按active-envelope局部阻力项加权匹配的首值约1.89e7 m⁻²。这是低速初态闭合，不是跨速度/转化状态的可迁移压降曲线拟合。入口平均速度初始化约0.997 mm/s；早期床内均速需由R92运行日志报告。

## Smoke有效性与当前运行

此前多个smoke目录均保留但不能参与比较：早期试次错误地把(1−ε)或总床ε传给材料孔隙setter；另一个试次把TS温度乘occupancy而破坏了共同500 K初温。只有checkpoint经过solid、rhos/rhos_ref/rho1、SAV、TS与初始wood总和检查的目录才是有效候选。

经完整field audit有效的启动试次为`/data/yuezeshi/lbm_multiphysics/runs/packed_disks_2d_thermochem_200um_phi50_park6_rev_rectangle_tempcorrect_20261214`，到step73889 /3.69445 s仍安全有限，但此run也须再复核checkpoint：已见总wood/温度接近闭合，yet按局部平均量需确认rho/rho_ref一致。它并非最终正式目录。

当前全新primary候选配置为`configs/packed_disks_2d_park6_rev_uniform_rectangle_final_primary_corrected_20261214.json`，对应`/data/.../park6_rev_rectangle_primary_corrected_20261214`。但该runner所写初始checkpoint显示当前还存在`rhos_ref≈167.46`而`rho1≈1203`的差异（粒子参考实测rho1=1200、rhos_ref≈167.88）；说明rho1/rhos与rhos_ref初始化尚未统一。不得将它标作最终等效run；其数据只能作为诊断。正式接续前须以初始checkpoint验证：solid约0.13990、epsilon约0.86010、rhos与rhos_ref均约167.88、固相内rho1约1200、TS=500 K、SAV约279.80、wood总和约8.038e6。R92脚本对显存/温度通过，slice结束意味着安全暂停。

## 不确定性/不可比项

REV平均化会消除颗粒局部温度、wake、界面/扩散尺度和转换导致的局部几何变化；静态O、rho和SAV不会随颗粒燃尽反馈，因此即使初值闭合，长期演化差仍含明显closure误差。缺少Forchheimer校准且仅一个固定入口速度，压降—流量相似性不能验证成材料级渗透率。需要公开报告这些限制；必要时报告local-600和inventory-matched两种初值的敏感性，但不可把两种stop阈值/库存混淆。

## 最终结果（2026-12-16 追加）

本节更正上文「当前primary候选」段落：`final_primary_corrected` 等早期试次仍是诊断目录；最终有效候选是
`/data/yuezeshi/lbm_multiphysics/runs/packed_disks_2d_thermochem_200um_phi50_park6_rev_rectangle_homogenized_v70_20261214`
（manifest `configs/packed_disks_2d_park6_rev_uniform_rectangle_homogenized_v70_20261214.json`）。

- 初始闭合实测（step_0000000 checkpoint）：solid 0.13990055、rho1 1200、rhos=rhos_ref 167.88065、
  SAV 279.801 m²/m³-bed、h 500 W/m²K、Darcy 1.8889358e7 m⁻²、wood max 167.88065 / 积分 8,038,125.32、TS 500 K。
- 该 REV 在 R92 分段 GPU 守卫下跑到 **species_completion_reached**：step 15,782,000 / t=789.1 s，
  wood/intermediate/tar 最大值 2.81e-34 / 5.9872e-4 / 4.23e-19（阈值 6e-4）。
- 颗粒源算例：step 15,968,000 / t=798.4 s 完成。两例都过了同一停止阈值。
- 对比产物与误差表在 `/data/yuezeshi/lbm_multiphysics/runs/packed_disks_2d_thermochem_200um_phi50_park6_rev_rectangle_homogenized_v70_20261214/particle_vs_rev_final/`
  （`park6_particle_vs_rev_report.md`、`particle_vs_rev_comparison.md`、`particle_vs_rev_aligned.csv`、`particle_vs_rev_aligned.png`），
  由 `scripts/experiments/compare_particle_vs_rev_park6.py` 生成。
- 摘要：气体/固体平均温度在整个重叠窗口平均差 <1.5 K、最大差 ≤6 K；归一化 wood 最大值曲线平均差 −1.6 %、最大 9 %；
  物种场最大值差异较大且量纲不可逐格比较。固定平均闭合与无 Forchheimer 项的局限仍如上节所述。

