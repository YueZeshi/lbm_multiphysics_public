# 稀疏网格统一场分配 — 经验总结与交接文档

> 交接对象:后续智能体(接手稀疏网格 / 场分配开发)
> 状态:✅ 稀疏场分配已落地,验证覆盖见 §7
> 编写:PenguinHarness lbm_dev1
> 范围:记录稀疏网格支持宏量场(rho/v/标量 S/dS)的统一场分配重构中
>       踩过的 Taichi 语义坑、设计决策与测试模式,供后续智能体直接复用。

---

## 1. 背景与目标

原始问题:"稀疏网格可不可以支持 rho v 等 不单单是 f?"

重构前:稀疏模式只把分布函数 `f_comp` 挂稀疏节点,宏量场 `rho/v/drho`
仍是 `shape=(nx,ny,nz)` 的稠密场 → 稀疏网格只省了 f 的内存,宏量场占大头。

目标:**把宏量场挂进稀疏节点,统一场分配的逻辑**,让稀疏模式真正省内存。

---

## 2. 核心设计:统一的 `_cell_root` 3D 根节点

```
_cell_root = snode(ti.ijk, sparse_grid, blk, nx, ny, nz)
             └─ 稀疏: pointer(ti.ijk,(nbx,nby,nbz)).dense(ti.ijk,(blk,blk,min(blk,nz)))
             └─ 稠密: dense(ti.ijk,(nx,ny,nz))
```

- **2D/3D 的宏量场全部挂同一个 3D 根节点**:
  `rho/drho/v/_sparse_iter`(2D 还有 `u_slbm`;3D 还有 `rhos/rhos0/f_comp[19]/F_comp[19]/S/raw_S/dS/g_comp/G_comp`)。
  同节点字段**共享块激活**——激活一个块,同块内所有字段一起分配,天然一致。
- **solid 保持稠密**:逻辑形状 `(nx,ny,nz)`,`from_numpy` API 不变,
  作为激活模板(`_activate_fluid_blocks` 遍历它判断流体/固体)。
- **2D 分布函数用独立 2D 树**(`ti.ij`):见 §4 坑 3。

`common/_snode.py` 是唯一布局入口,2D/3D/标量场共用:

```python
def snode(box, sparse_grid, blk, nx, ny, nz=1):
    if sparse_grid:
        nbx, nby = (nx + blk - 1) // blk, (ny + blk - 1) // blk
        if box is ti.ij:
            return ti.root.pointer(ti.ij, (nbx, nby)).dense(ti.ij, (blk, blk))
        nbz = (nz + blk - 1) // blk
        return ti.root.pointer(ti.ijk, (nbx, nby, nbz)).dense(ti.ijk, (blk, blk, min(blk, nz)))
    if box is ti.ij:
        return ti.root.dense(ti.ij, (nx, ny))
    return ti.root.dense(ti.ijk, (nx, ny, nz))
```

---

## 3. Taichi 稀疏网格关键语义(每一条都踩过)

### 3.1 写入稀疏场 = 激活所在块

对稀疏场的**任何写入**都会激活它所在的块(pointer 节点分配)。
这是最大的坑:如果 `default_init`/`reset_macro_for_init` 无脑遍历全域写
`rho[i]=1; v[i]=0`,稀疏模式会**激活全部块 → 退化成稠密**。

解法:所有"密集遍历写宏量"的地方加编译期守卫:

```python
if ti.static(not self.sparse_grid):
    self.v[i] = ti.Vector([0, 0, 0])
    self.rho[i] = 1.0
```

`ti.static` 保证稠密模式行为零变化,稀疏模式跳过。

### 3.2 `field.shape` 返回逻辑形状(含 padding)

shapeless 场 `.place` 到 snode 后,`field.shape` 返回**逻辑形状**
(不含块 padding,是 `(nx,ny,nz)`),但**实际分配**的是 padding 后的
块对齐形状。不要用 `field.shape` 判断稀疏是否生效。

### 3.3 `to_numpy` 返回含 padding 的全形状数组

稀疏场 `to_numpy` 返回 **block-padded 全形状**(如 3D z 维被
`min(blk,nz)` 截断、x/y 在非 blk 倍数时含 padding)。导出/统计前必须裁剪:

```python
def _logical_arr(self, field):
    arr = field.to_numpy
    if not getattr(self, "sparse_grid", False):
        return arr
    shape = (self.nx, self.ny, self.nz)
    if arr.shape[:3] == shape:
        return arr
    sl = tuple(slice(0, n) for n in shape)
    if arr.ndim == len(shape) + 1:      # vector 场保留分量轴
        sl = sl + (slice(None),)
    return arr[sl]
```

### 3.4 同一 snode 可多次 `.place` 追加字段

`_cell_root.place(a, b, c)` 之后还能 `_cell_root.place(d, e)`——
字段自动追加到同一棵树上。动态开关(温度/化学)用
`hasattr` + `del` 守卫防止重复 place 报错:

```python
if hasattr(self.reactions, "dS"):
    del self.reactions.dS
self.reactions.dS = ti.Vector.field(len(self.species) + 1, dtype=float)
self._cell_root.place(self.reactions.dS)
```

### 3.5 坑:2D dense 子节点不能挂在 3D pointer 之下

```python
ti.root.pointer(ti.ij, ...).dense(ti.ij, (blk, blk))      # OK
ti.root.pointer(ti.ijk, ...).dense(ti.ij, (blk, blk))     # ERROR
```

2D 分布函数(D2Q9 `f_comp`/D2Q5 `g_comp`)必须用独立的 2D 树(`box is ti.ij`),
每族一次 `.place(*list)`;宏量场(含 2D 流场的 rho/v)则挂 3D `_cell_root`,
用 3D 索引(`i[0], i[1], i[2]`,2D 时 `i[2]` 恒为 0)。

### 3.6 坑:2D 域(nz==1)稀疏块 z 维必须 `min(blk, nz)`

若按 `dense(blk, blk, blk)` 布局,`ti.grouped` 迭代会对每个 (x,y) 产出
z=0..blk-1 **共 blk 遍**;越界读 `solid` → 0,稀疏流场每个 (x,y) 被处理
blk 遍 → 损坏。`min(blk, nz)` 保证 z 块不超过逻辑厚度。
3D 域 nz 为 blk 倍数时 `min(blk, nz) == blk`,行为不变。

### 3.7 坑:3D 稀疏 nz 非 blk 倍数时 padding 区会被 grouped 访问

3D 根节点 z 块 = `min(blk, nz)`,若 nz 不是 blk 倍数(如 nz=6, blk=4),
`grouped` 迭代会覆盖 padding 区(z=6,7):`solid[]` 越界读 + padding 被当
流体处理 → 稀疏数值错误。**已修复**:
LBM3D 全部 10 处稀疏场 grouped 遍历加 `if i[2] >= self.nz: continue`
(`_sparse_iter`: collision_source_streaming / macro_flow_sparse /
sync_macro_from_f / _init_all_distributions;`rho`: slbm_macro_recovery /
aa_macro_recovery / init_scalar_g_comp / macro_scalar_dense;`S`:
default_init / init_g_from_S)。稠密模式遍历逻辑形状,守卫恒假,零影响。
验证:非 blk 倍数 nz 的全矩阵(dense/sparse 数值一致)。

---

## 4. 初始化时序设计(dense≡sparse 一致性的关键)

```python
def init_simulation(self):
    self.init_python                      # Python 侧矩阵/反应初始化
    if self.sparse_grid:
        self._activate_fluid_blocks       # ① 激活块 + 写默认宏量 + 平衡态
    self.reset_macro_for_init             # ② 稀疏时跳过(守卫)
    self.init_kernel                      # ③ 遍历已激活块 + init_boundary
```

`_activate_fluid_blocks` 激活三类格点并写初值:

1. **域边界格点**(BC 写入目标)
2. **流体-固体交界面 ghost 层**(反弹边界/邻近流体读取目标,必须写平衡态非 0)
3. **流体格点**(`_sparse_iter` 遍历用)

稀疏模式下对每个激活格点**先写 rho=1/v=0 再写平衡态**:本方法在
`init_boundary` 之前运行(BC v 未写),与稠密模式 `init_kernel` 计算
平衡态时 v=0 的语义一致 → **dense≡sparse**。

> 为什么必须 reset:一次运行后 BC 面携带旧速度(如 inlet v=0.05)。稠密模式
> 重初始化时旧平衡态残留;稀疏模式 `_activate_fluid_blocks` 会重写 v=0 平衡态
> ——不一致会在第一步发散。所以稀疏重初始化也要先重置宏量。

`default_init`/`reset_macro_for_init` 里 rho/v 写入都要加
`ti.static(not self.sparse_grid)` 守卫(§3.1)。

---

## 5. 测试模式(工厂预置 sparse_grid)

`sparse_grid` 必须在 `__init__` **之前**预置(`__new__` + 预设),因为
`_init_fields` 据此建稀疏/稠密布局:

```python
s = LBM2DSolver.__new__(LBM2DSolver)
s.sparse_grid = bool(sparse)                # ← 关键:必须在 __init__ 前
LBM2DSolver.__init__(s, X=..., streaming_model=sm)
s.collision_model = cm                      # LBM2D 构造器不收 collision_model
s._allocate_fields                        # MRT 需要 s_mrt
s.default_init
s.static_init_kernel
```

`_init_params`/`_init_fields` 用 `hasattr` 守卫保留预置值:

```python
if not hasattr(self, "sparse_grid"):
    self.sparse_grid = False
```

> **血的教训**:`sparse_grid` 在 `__init__` 之后设置 → 字段已按稠密 place,
> 稀疏**静默不生效**,测试全绿但根本没测到稀疏路径。工厂里必须放前面。

`_check` 统计前裁剪 padded 数组(§3.3 的简化版,按 solid 形状裁剪)。

---

## 6. 其他踩坑记录

- **SLBM 的 `u_slbm` 用 3D 索引**(`u_slbm[idx]`/`u_slbm[0,j,k]`),
  挂 `_cell_root` 与宏量场共享块激活;`_slbm_apply_bc` 写 rho/v/u_slbm
  用 3D 索引 → 稀疏时自动激活边界块。
- **SLBM step 内核遍历 `ti.grouped(lbm.rho)`**:稀疏时 = 激活块,兼容。
- **2D `_flow.py` 的 `macro_fluid` 无条件遍历
  `self.LBM._sparse_iter`**：稠密时 `_sparse_iter` 也是全格(place 在稠密树
  上)，天然兼容。**`sync_macro_from_f` 例外**：2026-12-05 起它只遍历边界
  平面（`ti.ndrange(ny)`/`ti.ndrange(nx)` + 周期面 `ti.static` 跳过），
  因为流场 BC 只在面平面重写分布（性能读数见
  `tests/docs/experiments/gpu_onsite_2d_1024x512_ab_kernel_profile_2026-12-05.json`）。
- **深固体宏量不更新**(已知限制):只有激活块内的宏量参与演化;深层固体
  块未激活时宏量保持初始值,读取到的是默认值。
- **稀疏快照 restore 需先激活**:to_numpy/from_numpy 只覆盖已分配块。
- **3D AA `step_aa_kernel` 遍历 `grouped(solid)` 稠密全格**:flow-only 时
  深固体无写入 → 保持稀疏;温度/化学开启时可能激活全块(已知限制)。

---

## 7. 验证状态(已完成)

- [x] `scripts/probe/complex_geometry_sparse_matrix.py` 全矩阵（`__main__` 脚本，不属 pytest 收集）
      (2D/3D/Ax × SPLIT/AA/SLBM × BGK/MRT × dense/sparse)
      — **全部 PASS**,且 dense 与 sparse 数值完全一致
- [x] 稠密回归(同矩阵 dense 半区,零行为变化,与 sparse 一致)
- [x] `tests/scalar/test_mrt_chemistry_regression.py`(化学回归)
      — **已修复**:taichi 1.7.4 在每次 kernel 编译后替换全局
      root FieldsBuilder(`taichi.lang.impl._root_fb`),构造期间对"之前捕获的
      builder"(`LBM2D._init_fields` 里保存的 `_cell_root`)的 late `.place`
      会静默丢字段 → 无 struct module → JIT 报 `Struct function
      get_ch_S27_to_S203 not found`。修复:`common/_snode.py` 的 `snode`
      改为返回 `_LiveSNode` 活代理,`.place` 前检查 `_root_fb` 身份,失效则
      从当前 `ti.root` 重建同构新树再 place。验证:SPLIT+MRT+热化学、BGK 化学、
      Lumped 反应、纯流动矩阵均无回归(见下)。
- [ ] LBM3D + 化学:构造已随代理修复(`get_ch_S27_to_S246` 消失),但
      `step_aa_kernel`(3D AA 流步)仍有**既有的** IR verifier 错误
      (`block->parent != current_container_stmt`),与 SNode 放置无关、修复前
      被构造崩溃掩盖;无 pytest 覆盖,记为独立已知阻塞(不在本次范围)。

### 稀疏 + 热/化学的共享激活语义变化(代理修复的副作用)

`_LiveSNode` 代理让晚放置的字段(S/dS/rhos/rho1/reactions.dS 等)落在从当前
`ti.root` 重建的**独立新树**上而非丢失。稠密模式完全正常;稀疏 + 热/化学时
这些字段不再与 rho/drho/v 共享块激活(共享激活依赖同一 3D 根节点),布局与
数值语义不变,但激活行为可能不同。当前**无稀疏 + 热/化学测试覆盖**该场景,
如需恢复共享激活需将构造函数 kernel-free 化(延迟 visco/shapeFactor/fill/
chem 标量写到首次用户调用),属后续工作。

### 3D sparse segfault 修复

全矩阵验证中发现 3D SPLIT(AB) sparse step 段错误,根因与修复:

- **根因**:`src/LBM/LBM3D/_evolution.py` `_css_fluid_streaming` OOB else 分支
  只对 periodic 面(z 方向)做 wrap。当格在非 periodic 面(x/y 边界)且方向同时
  越界 z 时(如 `i=(0,y,0)`, `e19[14]=(-1,0,-1)` → `ip=(-1,y,-1)`),只 wrap 了
  z,x 仍为 -1,但 `wrapped` 为 True → 写 `F_comp[14][-1,y,3]` 越界索引 →
  稀疏结构访问非法 → 段错误。dense 不崩只是连续数组恰好没触发保护页
  (同样越界写,污染相邻数据)。
- **修复**:else 分支改为逐面判断——periodic 面越界 → wrap;非 periodic 面越界 →
  `bounced=1`,写 `F_comp[LR[k]][i]`(bounce-back 到自身,镜像 in-bounds solid
  分支,含 TF.G_comp / specie.G_comp / TS.G_comp 处理);`elif wrapped:` 走原
  wrap 逻辑。同时修正 bc 索引:原代码用 bc[0]/bc[2]/bc[4] 判断双向越界,
  现改为 bc[0..5] 对应 6 个面。
- **验证**:修复后 3D SPLIT BGK sparse 与 dense 数值完全一致,全矩阵全部 PASS。

**测试方式**:全矩阵单进程会触发 LLVM `IMAGE_REL_AMD64_ADDR32NB`
崩溃(环境问题),必须**逐配置独立进程**跑;单配置 JIT 需要几十秒量级。

**测试尺寸注意**:现有夹具尺寸都是 blk 的倍数 → 无块 padding,
`_check`/`_logical_arr` 的裁剪路径不被触发但保留稳健。


---

## 8. 静默错误修复追记（S1-S6）

见 `tests/core/test_sparse_silent_errors.py`。要点：
S3 漏访以**运行期完整性自检**为权威门卫（坏几何直接 ValueError——审计的
{3,6,7} 黑名单经实测不完备，(3,2,2)/(4,3,2)/(5,3,2) 等也漏）；S1 的
from_numpy **写入会物化块**（与 fill 不同），IC/restart 改走 staging +
`apply_ic_sparse`/`restore_sparse_flow` 内核；S4 导出前 `sync_f_mirrors`、
导入回填 f_comp/F_comp；S5 checkpoint 存逻辑形状（dense/sparse 互 operable）；
S2 三轴 padding 守卫；S6 树分裂告警。热/化学 × 稀疏仍不支持（显式 warning）。
