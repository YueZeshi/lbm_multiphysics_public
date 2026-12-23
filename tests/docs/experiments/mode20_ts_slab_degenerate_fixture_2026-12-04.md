# 2026-12-04 mode20 固体 TS slab 退化夹具 A2 的 xfail 处置

## 1. 问题

测试 tests/axisym/test_ax_exchange_scalar.py::test_mode20_solid_ts_slab_conserves_energy
使用 _ts_solver(20)，夹具没有给 s.rhos 赋值（保持 0），于是固体—流体交换门与固体扩散率
同时退化；实测 60 步后 drift = 0.7466492061552461，远大于原判据 1e-4。
这是夹具退化，不是受支持的 AB+BGK 物理路径的结论。

## 2. 复现与旁证

- LBM 树 develop / 分支 fix-ts-slab-degenerate-fixture；本机 x64 Taichi，显式 R07 单线程环境。
- 修改前：-m slow -k slab → 1 failed, 2 passed，失败即上述 drift。
- 旁证 1：test_mode20_solid_ts_slab_conserves_energy_with_physical_rhos（rhos=630）通过 1e-3。
- 旁证 2：test_mode20_solid_ts_slab_conserves_energy_tight_bound（rhos=3000）通过 1e-4，
  实测 drift 约 9.889632502790846e-05。

## 3. 处置

给原测试加 pytest.mark.xfail(strict=True)，理由写明 rhos=0 使交换门和固体扩散率退化；
保留两条 physical-rhos 伴测试作为受支持路径的实际覆盖。xfail strict 保证如果退化夹具
以后意外变成通过，测试会转为 XPASS 失败并强制复审，不会被静默遗忘。

## 4. 验证

- 修改后：pytest -q -m slow tests/axisym/test_ax_exchange_scalar.py -k slab
  → 2 passed, 1 xfailed（19.09 s）。
- python scripts/check_syntax.py → Syntax OK — 0 error(s)。
- 没有修改求解器物理代码，没有放宽 companion 测试的阈值。

## 5. 边界

该处置只关闭 A2 夹具退化导致的红灯，不构成 mode20 固体能量守恒的物理新结论；
不写进 T03 质量/产物/物种账，也不与 633/688/879 K 仿真事实树混引。
