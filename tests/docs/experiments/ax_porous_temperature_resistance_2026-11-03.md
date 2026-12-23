# AX 三层多孔介质温度×阻力系数流场可视化

日期：2026-11-03（Asia/Shanghai）

## 2026-11-04 继续：同 TF 初场下 TS、换热与驱动峰的隔离

同 TF=TS=688 K 初场、688 K 入口/外壁、Darcy×1、pressure-outlet open-Z 的零换热开口运行（3000 步）给出 TF 峰 725.375 K、场均值 697.679 K；同设置下诊断强换热 product=200000，TF 峰 724.976 K、场均值 694.902 K。即热峰在零换热也存在，换热主要改场的宽度/下游尾部而没有产生约 37 K 的峰值。目录 `ax_porous_temperature_resistance_2026-11-04_tf688_ts688_zero_exchange_verified/` 由修改后的脚本生成，manifest 核验 `exchange_product_used_by_kernel=0`。此前另一个 `..._tf688_ts688_zero_exchange/` 是用 `exchange-coef=0` 运行的等效零剂量臂；两者的 CLI 与 manifest 可分别核验。

固相初温单变量的 3000 步高换热 A/B（TF 初值和温边界都固定为 688 K）为：TS 初值 688 K，TF 峰 724.976 K、均值 694.902 K；TS 初值 700 K，TF 峰 725.407 K、均值 698.038 K。到 12000 步时同两臂分别为 724.530/693.254 K 与 726.252/696.816 K（峰/均值）。这提示 +12 K TS 初温影响均值明显大于峰值。但 12000 步后流场已明显改变：`rho_max=1.289`、`|u|max=0.0547 m/s`、出口环面积回流率 20.1%；长时读数不能当作稳定工况或流量闭合证据。容量 proxy 的两相密度口径不同，不能相加。

TF=TS 均匀初场无换热却在入口下游升到约 725 K，值得继续查，但尚不能称为 solver 生热：高 Darcy 下的回流/入口边界、流场发展及温标 D2Q5 通量均可能影响温度库存。当前产物没有真实 face-population 边界热通量，cell-centre `rho*u*T` 也不是可替代量。下一步应以独立观测器记录 inlet/outlet D2Q5 link-crossing flux（包括回流方向的标量值），并与轴对称控制体库存变化对账；再做纯 TF 有梯度的正反扰动输运对照。当前证据显示温度峰不是由流固交换单独制造，固相初温也不是峰值主体原因；但尚未证明热扩散/开口通量生产实现正确。均匀场开口闭合测试只检验常数不变量，不检验热量通量幅值与符号；完整 3×3 仍不可称可靠。


## 产物

- 可视化脚本：`scripts/experiments/ax_porous_sandwich_temperature_resistance_visualization.py`
- 图件：`tests/docs/experiments/ax_porous_temperature_resistance_2026-11-03/temperature_resistance_flow_density.png`
- 原始完整场（速度分量、格子密度、流体/固体温度）：`tests/docs/experiments/ax_porous_temperature_resistance_2026-11-03/fields.npz`
- 配置、范围与派生指标：`tests/docs/experiments/ax_porous_temperature_resistance_2026-11-03/manifest.json`

图件每格依次为轴向速度 `u_z`、格子密度 `rho`、流体温度；列按 Darcy×0、×0.1、×1，行按 688/800/1000 K。竖线标示三层床位置。密度为弱可压格子密度，不是物理 kg/m³。

## 主要读数与解释

| 温度设定 | Darcy 倍率 | rho 范围 | 最大 |uz| (m/s) | 流体温度实测范围 (K) |
|---:|---:|---:|---:|---:|
| 688 | 0 | 0.9999–1.0112 | 0.01018 | 687.75–690.88 |
| 688 | 0.1 | 0.9992–1.0535 | 0.01026 | 686.45–705.60 |
| 688 | 1 | 0.9983–1.1079 | 0.02154 | 684.63–725.37 |
| 800 | 0 | 0.9999–1.0112 | 0.01018 | 799.68–803.71 |
| 800 | 0.1 | 0.9992–1.0535 | 0.01026 | 798.00–822.68 |
| 800 | 1 | 0.9983–1.1079 | 0.02154 | 795.66–848.16 |
| 1000 | 0 | 0.9999–1.0112 | 0.01018 | 999.68–1005.03 |
| 1000 | 0.1 | 0.9992–1.0535 | 0.01026 | 997.43–1031.42 |
| 1000 | 1 | 0.9983–1.1079 | 0.02154 | 995.20–1073.01 |

九个工况中，相同阻力档位的速度和密度读数跨温度一致（到记录精度），变化由阻力倍率主导；温度字段显示床层热输运导致流体温度偏离初始/边界设定值。阻力从零升到原估计值，密度最大值升高、流场非均匀和局部反向增强。该快照只是 0.788 s 瞬态，不作为稳态或真实热解预测。

本可视化将原先的 `pyroMassSource=false` 配置提示按 strict AX 现有语义处理：化学模块关闭，无反应源生成；没有额外伪造的未知配置键。出口回流环比例从保存的场以 `2πr·dr` 权重复算，避免使用各向量数组的错误广播。

## 后续复核：温度边界条件与不变量检查

用户指出温度场不合理后，复查配置、脚本改写和 AX 标量边界处理。原配置 TF 边界为：轴线 left `zeroGradient`、径向外壁 right `fixedValue`、轴向入口 down `fixedValue`、轴向出口 up `zeroGradient`；温度扫描脚本同步改写固定值，因此未发现温度档位与入口/外壁固定温度不一致。

已证实出口压力边界的 `thermalFluid: zeroGradient` 未启用 AX 开口标量缺失方向闭合 `flowProperties.openZScalarBC`。该闭合缺省关闭时，压力出口缺失 D2Q5 入流槽，形成温度数值汇/冷带；`outlet_pressure` 被映射到代码支持的 outlet IntEnum。新增无流、无源、均匀温度出口不变量门显式开闭合后 40 步偏差 <1e-6，单测通过；已有出口闭合对照门结果 1 passed、2 skipped（非 AB 参数腿跳过）。可视化脚本现显式设置 `openZScalarBC=true` 与 `openZScalarSecondOrder=true`，manifest 记录了两项开关。



## 入口边界假设的 A/B 结果（未解决）

入口边界相关的早期测试曾因物理 K 与归一化 `TF_S` 混比而产生伪失败；当前应使用统一物理口径的专门测试核验 setter。此报告仍不据温度图单独认定入口 kernel defect。

新版 `flux-probe` 中 Darcy×0/0.1/1 的全网格几何 TF 字段均值分别为 689.027/691.373/696.547 K；`TF_field_volume_delta_from_initial_K_m3` 是对完整几何控制体积分的 K·m³ 字段差。新版 capacity 字段仍需谨慎：fluid capacity integral 使用 `rho_lattice × eps × cp_f × TF × dV`，而 solid 项使用 `rhos[kg/m³] × cp_s × TS × dV`。该树默认 fluid capacity density 用格子 rho；两边密度单位基准不一致，故两项不应相加，也不能称作 J 或显热守恒。它们仅分别作本配置下的相容量加权 proxy。root cause 未定位。

## 初始相温度与绝热零源消融

新增 `--initial-tf` / `--initial-ts` 使 TF、TS 初温独立于扫描 setpoint；`--adiabatic-scalars --zero-flow` 将四面设为 zeroGradient 并把 z 面流动设为 wall。原始两组命令未显式指定 exchange 参数，基于该配置加载器默认 `exchangeCoef=1`、`exchangeSurface=1`（kernel 产品 1），不是标定换热基线。3000 步读数：

- 初始 TF=688 K、TS=700 K：TF 687.981–688.011 K，TF 几何体积均值 687.99995 K；TS 699.9966–700.0034 K。
- 初始 TF=700 K、TS=688 K：TF 699.980–700.011 K，TF 几何体积均值 699.99987 K；TS 687.9966–688.0034 K。
- TF=TS=700 K、`--zero-exchange`：TF 699.980–700.011 K，TS 699.9968–700.0034 K，TF 几何均值 699.99988 K。

这些仅表明当前零流、全绝热、有限 3000 步闭系用例下宏温字段基本稳定；不能外推到开口驱动或其它格式，也不证明总能量闭合。对应历史目录的 manifest 是早期 schema，缺 CLI 及脚本 SHA；请以保存的配置项和命令记录为限解释，不把其结果冒充新版 `flux-probe` 的复现。
开口对照对应目录：`tests/docs/experiments/ax_porous_temperature_resistance_2026-11-04_open_tf700_ts688_high_exchange/`、`..._open_tf688_ts700_high_exchange/`、`..._open_tf700_ts688_weak_exchange/`、`..._open_tf688_ts700_weak_exchange/`。每个 manifest 记录完整 CLI、脚本 SHA 与 HEAD；同初温强/弱对照除了 `exchangeSurface` 为 100000/1000 外其余设置一致。
- 高交换，初始 TF=700/TS=688 K：末态 TF 范围 684.805–735.896 K，全网格几何字段均值 697.894 K；TS 范围 687.997–688.099 K。
- 高交换，初始 TF=688/TS=700 K：末态 TF 范围 684.632–725.407 K，全网格几何字段均值 698.038 K；TS 范围 699.003–700.041 K。
- 弱交换，初始 TF=700/TS=688 K：TF 范围 684.805–736.564 K，几何均值 700.199 K；TS 范围 687.994–688.005 K。
- 弱交换，初始 TF=688/TS=700 K：TF 范围 684.632–725.454 K，几何均值 698.010 K；TS 范围 699.994–700.006 K。

以上比较有一处关键混杂：`TF=700/TS=688` 与 `TF=688/TS=700` 交换初温的同时也改变了 TF 与固定边界不匹配程度，因此峰差不能归因于 TS 单变量。对同一初温对比强/弱换热则更适用：TF=700/TS=688 时峰 735.896 vs 736.564 K（强交换低 0.668 K）；TF=688/TS=700 时峰 725.407 vs 725.454 K（强交换低 0.047 K）。在本设定的 0.788 s 窗口内，强换热剂量对 TF 峰的影响较小；但所有臂都处于同一高 Darcy 驱动 flow，峰依旧存在。故初始相温差不足以单独解释峰，仍不能排除初始 TF 与 fixedValue 边界失配、局部多孔源和流固传输过程的交互。


纠正：上述初温梯度试验通过 `--adiabatic-scalars` 将所有 TF/TS 边界都改成了 `zeroGradient`，所以它们不是“分别施加 688 K 的固定边界”的开口试验；它们只回答闭系零流下初始相温差能否导致变化。manifest 保留了该边界模式。均匀零流的约 1e-4 K 均值漂移是舍入/闭系基线读数，不能用来证明驱动边界能量闭合。

> **证据口径和版本说明**：本节表格来自历史 3×3 可视化产物 `tests/docs/experiments/ax_porous_temperature_resistance_2026-11-03/manifest.json`；该 manifest schema 没有记录 `openZScalarBC`、显热容量、脚本 SHA 或完整 CLI，不能仅凭它确认历史每腿的 outlet closure 状态。后续 `flux-probe` 是独立的 688 K、3000 步、Darcy×0/0.1/1 运行，命令为 `... --steps 3000 --temperatures 688 --scales 0,0.1,1 --out-dir ..._flux-probe`，manifest 明确 open-z 两项为 true、换热诊断 `coef=2`、`surface=1000`（kernel 产品 2000）。因此后续账目只引用该目录，不把旧图与新探针拼作同一 artifact。

表中温度范围显示了对应配置下 TF 字段的偏离；它本身不能证明温度峰的物理真实性或系统能量增减。格子密度 `rho` 非物理气体密度。下列旧版「TF 全域环体积加权均值」以及 `ΣV·(TF−Tinitial)` 只分别代表 TF 几何字段均值与 K·m³ 字段差，不是气相热库存/能量；已撤销据此作出的「TF 全域库存增长」结论。旧图是短时瞬态，不作为稳态或真实热解预测。

后续开口探针的单帧 cell-centered `Σ 2πr·dr·rho_lattice·u_z` 是格子密度加权体积通量代理（cell ring area × cell-centred velocity），不是 SI 质量流率，也不是实际 streaming face flux；出口约 8.9% 是按 `2πr·dr` 环面积计算的 cell-centre 回流占比，不等同于质量回流比例。`rho_lattice*u_z*T` 也不是焓流。以上代理只能标记需要进一步检查的流动非均匀/反流，不能据此宣告质量不守恒、质量泄漏或热量闭合失败。


## 2026-11-04 继续：同 TF 初场下 TS、换热与驱动峰的隔离

同 TF=TS=688 K 初场、688 K 入口/外壁、Darcy×1、pressure-outlet open-Z 的零换热开口运行（3000 步）给出 TF 峰 725.375 K、场均值 697.679 K；同设置下诊断强换热 product=200000，TF 峰 724.976 K、场均值 694.902 K。峰值在零换热时仍存在，换热改变全场分布/下游尾部，但不是约 37 K 峰值的主要来源。新脚本另有独立复跑目录 `ax_porous_temperature_resistance_2026-11-04_tf688_ts688_zero_exchange_verified/`，manifest 核验 `exchange_product_used_by_kernel=0`。旧名 `..._tf688_ts688_zero_exchange/` 的产物也是改脚本前以 `exchange-coef=0` 运行的零剂量臂；以各自 CLI/manifest 为准。

固相初温单变量的 3000 步高换热 A/B（TF 初值及固定边界均为 688 K）结果：TS 初值 688 K 时，TF 峰/几何均值为 724.976/694.902 K；TS 初值 700 K 时为 725.407/698.038 K。到 12000 步两臂为 724.530/693.254 K 和 726.252/696.816 K。但此时流场已明显改变（rho 最大 1.289、最大速度 0.0547 m/s、出口面积加权回流比例 20.1%），长时值不作为稳定工况或流量闭合证据。相容量 proxy 的物理密度基准不一致，不能加总。

TF=TS 均匀初场无换热，入口下游仍升至约 725 K，这是继续调查的信号，但尚不能归类为 solver 生热。高 Darcy 下回流、入口/出口标量面及轴向发展都可能影响温度库存。现有产物没有测实际 D2Q5 face-population 热通量；cell-centre `rho*u*T` 不能代替它。后续应以独立观测器记录两端 link-crossing flux（包括回流进入域内携带的标量），与轴对称控制体标量库存变化闭合，并做有梯度纯 TF 输运的正反向扰动门。均匀场门只检验常数不变量，不能证明热通量幅值/方向正确。

所以目前只能说：峰值不是由流固换热单独制造，TS 初温也不是峰值主体的原因；既没有证据可断言此前 production 改动错了，也没有证据证明温度传输、开口热通量已正确。完整 3×3 图继续不标为可靠，直到实际边界账及物理容量口径闭合。

- TF=700 K、TS=688 K：全网格 TF extrema 688.001–700.011 K，几何体积字段均值 696.127 K；全网格 TS extrema 687.998–688.015 K。
- TF=688 K、TS=700 K：全网格 TF extrema 687.981–699.998 K，几何体积字段均值 691.872 K；全网格 TS extrema 699.985–700.002 K。

全网格 TF 均值把孔隙/固体位置都按几何体积纳入，TS extrema 也包括无固相热容量的位置，故均不能作为相能量或相均温。两臂的几何 TF 字段变化方向相反，只提供交换符号的定性提示；这些目录生成时尚无当前新增的容量加权 proxy 字段，也未计算同一时间窗口内的总热容量库存。不能据此宣告相间能量严格守恒。

新版 manifest 的 `fluid_capacity_integral_delta_proxy` Darcy×0/0.1/1 为 `0.201/0.972/2.099`，`solid_capacity_integral_delta_proxy` 为 `0.00314/0.00278/0.00262`（数值单位不可直接解释成能量）；它们按两种密度口径分别列出，不能相加。关闭换热的旧对照只表示旧脚本把 surface 设为零；其开启时配置本身默认 `exchangeCoef=1`、`exchangeSurface=1`，所以此前“峰值对交换不敏感”只针对该弱交换剂量，不能作一般结论。新脚本显式 `coef=2,surface=1000` 的开口 probe 与高剂量绝热探针 `coef=2,surface=100000` 使用不同剂量，且后者仍未有可相加的物理热账。原始目录保留，不覆盖；不开完整 3×3 图的可靠性结论。
验证记录（2026-11-04）：开口均匀场/出口关键门 3 passed。随后 `test_ax_thermal_books.py + test_ax_exchange_scalar.py` 共 11 passed、1 skipped、3 xfailed、2 failed；两项失败都是 thermal_books 内密度账 AST census 的 allowlist/count 过期，新增 4 个 rho 读取、rhos_ref 路径变化导致实际 45/9/3，而 pinned 仍是 41/10/2。它们尚未证明交换数值错误，但阻止把密度基准审计称为通过。先前扩展 AX 边界套件的 2 个 docstring 断言失败是另一轮独立记录；不得混作这次热账验证结果。完整开口温度能量账仍未闭合。
