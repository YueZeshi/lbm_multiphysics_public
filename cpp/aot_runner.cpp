// aot_runner.cpp — AOT 工件的 C++ 消费端适配器(最小验证 runner)。
//
// 用 taichi C API(随 wheel 分发:taichi/_lib/c_api/)加载 export_aot()
// 产出的工件目录,逐一解析 manifest.json 里登记的 kernel 句柄——验证
// "Python 导出 ↔ C++ 消费"契约。字段内存编组(运行期数据更新:BC 数值/
// solid/poro 参数)是下一步:需要按 metadata.json 的 snode_metas 布局分配
// 根缓冲并以 TiNdArray 绑定 kernel 参数。
//
// 构建(g++/mingw64):
//   g++ -O2 -std=c++17 -I<taichi>/_lib/c_api/include aot_runner.cpp ^
//       -L<taichi>/_lib/c_api/lib -ltaichi_c_api -o aot_runner.exe
// 运行:
//   aot_runner.exe <artifact_dir> [kernel_name_filter]

#include <taichi/taichi.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

// 极小 JSON 提取器:仅服务我方 manifest.json 的平铺字符串数组
// ("kernels"/"fields" 键),避免为验证 runner 引入 JSON 依赖。
std::vector<std::string> extract_string_array(const std::string &json,
                                              const std::string &key) {
    std::vector<std::string> out;
    std::string marker = "\"" + key + "\"";
    auto pos = json.find(marker);
    if (pos == std::string::npos) return out;
    pos = json.find('[', pos);
    if (pos == std::string::npos) return out;
    ++pos;
    while (pos < json.size() && json[pos] != ']') {
        auto q1 = json.find('"', pos);
        if (q1 == std::string::npos || q1 > json.find(']', pos)) break;
        auto q2 = json.find('"', q1 + 1);
        if (q2 == std::string::npos) break;
        out.emplace_back(json.substr(q1 + 1, q2 - q1 - 1));
        pos = q2 + 1;
    }
    return out;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: aot_runner <artifact_dir> [kernel_filter]\n");
        return 2;
    }
    const std::string dir = argv[1];
    const std::string filter = argc > 2 ? argv[2] : "";

    // 读我方 manifest.json(严格 JSON)——taichi 自带 metadata.json 含
    // 集合字面量({1,7,4}),不是严格 JSON,不在此解析。
    std::ifstream mf(dir + "/manifest.json");
    if (!mf) {
        std::fprintf(stderr, "manifest.json not found in %s\n", dir.c_str());
        return 2;
    }
    std::stringstream ss;
    ss << mf.rdbuf();
    const std::string manifest = ss.str();
    const auto kernels = extract_string_array(manifest, "kernels");
    const auto fields = extract_string_array(manifest, "fields");
    std::printf("manifest: %zu kernels, %zu fields\n", kernels.size(), fields.size());

    // 1) runtime(x64 CPU;cuda 工件用 TI_ARCH_CUDA)
    TiRuntime runtime = ti_create_runtime(TI_ARCH_X64, 0);
    if (!runtime) {
        std::fprintf(stderr, "ti_create_runtime failed\n");
        return 1;
    }

    // 2) 加载 AOT 模块(metadata.tcb + graphs.tcb + .ll)
    TiAotModule aot = ti_load_aot_module(runtime, dir.c_str());
    if (!aot) {
        char msg[1024]{};
        uint64_t msg_size = 1024;
        ti_get_last_error(&msg_size, msg);
        std::fprintf(stderr, "ti_load_aot_module failed: %s\n", msg);
        return 1;
    }
    std::printf("aot module loaded\n");

    // 3) 逐一解析 kernel 句柄(验证 Python 导出名 ↔ C++ 契约)
    std::size_t found = 0, missing = 0;
    for (const auto &name : kernels) {
        if (!filter.empty() && name.find(filter) == std::string::npos) continue;
        TiKernel k = ti_get_aot_module_kernel(aot, name.c_str());
        if (k) {
            ++found;
        } else {
            ++missing;
            std::printf("  MISSING kernel: %s\n", name.c_str());
        }
    }
    std::printf("kernels resolved: %zu found, %zu missing\n", found, missing);

    ti_destroy_aot_module(aot);
    ti_destroy_runtime(runtime);
    return missing == 0 ? 0 : 1;
}
