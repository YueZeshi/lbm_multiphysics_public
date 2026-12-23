# cpp/ — AOT 工件的 C++ 消费端(与 Python 接口共存)

`export_aot`(Python,`LBM.app`)产出的工件目录可由本目录的 C++ runner
直接消费——**两个接口共享同一工件,互不依赖对方进程**:

```
Python (build)                         C++ (consume)
lbm -c case.yaml --export-aot DIR  →   aot_runner.exe DIR
app.export_aot / manifest.json    →    ti_load_aot_module(DIR)
```

## 构建(无需源码编译 taichi——wheel 自带 C API)

```bash
g++ -O2 -std=c++17 \
    -I <taichi>/_lib/c_api/include \
    aot_runner.cpp \
    -L <taichi>/_lib/c_api/lib -l taichi_c_api \
    -o aot_runner.exe
# <taichi> = .venv/Lib/site-packages/taichi
```

## 运行

```bash
export TI_LIB_DIR=<taichi>/_lib/runtime     # runtime_x64.bc 所在(cuda 工件同理)
PATH=<taichi>/_lib/c_api/bin:$PATH          # taichi_c_api.dll
./aot_runner.exe <artifact_dir> [kernel_filter]
```

已验证:ax 薄层工件(45 kernels / 79 fields)→
`aot module loaded` + **45 found, 0 missing**。

## 下一步:kernel 发射(字段内存编组)

加载与句柄解析已闭环;实际发射 `ti_launch_kernel` 还需:

1. 按 metadata.json 的 `snode_metas.root_size` 分配根缓冲
   (`ti_allocate_memory`),kernels 的场参数以 TiNdArray 绑定;
2. **步进编排**:AOT 模块只含 kernel 不含调用顺序——顺序在
   Python 侧 `step` 里。正解 = Python 导出端加 **compute graph**
   (`ti.graph.GraphBuilder.dispatch(...)` + `module.add_graph`),
   C++ 端 `ti_launch_compute_graph` 一次调用完成一步;每个求解器
   家族的图构建器 = "显式管理各求解器"的最终形态;
3. **运行期数据更新**(BC 数值/solid/poro 参数):这些是工件里的
   场,C++ 侧拿到根缓冲偏移后可直接写——校验由 manifest 的
   fingerprint(`validate_aot_config`)在两侧共用。

## ABI 备注

- taichi 1.7.4 自带 `metadata.json` 含集合字面量(`{1,7,4}`),非严格
  JSON——C API 加载器用 `.tcb` 格式,不受影响;我方 `manifest.json`
  是严格 JSON。
- `TI_LIB_DIR` 必须设置,否则 `ti_create_runtime` 报 invalid state。
