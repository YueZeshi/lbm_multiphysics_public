"""生成 Park 2010 开炉+辐射基准配置 (3 格式): 从 thick_particle_*.yaml 派生。

开炉改造 (与 examples/2D/pyrolysis/config.yaml 的 Park 参考一致):
  - module.radiation: true + radiationProperties (mean_temp, Tambient=879)
  - 流动: x/z 方向开通道 — left=入口 (inlet, u=0.01, TF 879K, N2 固定),
    right=出口 (outlet_pressure, TF/化学零梯度); 其余壁面 TF 固定 879K
    (ax: down=入口 +z, up=出口, left=轴对称, right=外壁)
  - 颗粒初始加入 emissivity 0.6 (辐射吸收)

输出: configs/park_open_{2d,ax,3d}.yaml
"""
import copy
import os

from ruamel.yaml import YAML

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
yaml = YAML()
yaml.preserve_quotes = True

TAMB = 879.0
U_IN = 0.01

INLET_TF = {"type": "fixedValue", "value": TAMB}
OUTLET_TF = {"type": "zeroGradient"}
WALL_TF = {"type": "fixedValue", "value": TAMB}


def patch(cfg, fmt):
    # 辐射 (三格式均支持; ax 于 补上 proxy radiation_surface 暴露 +
    # TS_isRadiation 激活, 见 CONTRIBUTING.md)
    cfg["module"]["radiation"] = True
    cfg["radiationProperties"] = {
        "type": "mean_temp",
        "Tambient": TAMB,
        "surfaceAreaMode": "analyticSphere",
    }
    # 颗粒 emissivity
    part = cfg["initialCondition"]["solid"]["particle"]
    part["emissivity"] = 0.6
    bc = cfg["boundaryCondition"]
    if fmt == "ax":
        # down (z=0) = 入口 (+z 轴向流), up (z=L) = 出口; left = 轴, right = 外壁
        bc["down"]["flow"] = {"type": "inlet", "velocity": [0.0, U_IN]}
        bc["down"]["thermalFluid"] = copy.deepcopy(INLET_TF)
        bc["down"]["chemical"] = {"type": "fixedValue", "N2": 1.0}
        bc["up"]["flow"] = {"type": "outlet_pressure", "rho": 1.0}
        bc["up"]["thermalFluid"] = copy.deepcopy(OUTLET_TF)
        bc["right"]["thermalFluid"] = copy.deepcopy(WALL_TF)
    else:
        # left = 入口 (+x), right = 出口; 其余壁面 (v_BC 为 3 分量, 2D 亦补齐)
        bc["left"]["flow"] = {"type": "inlet", "velocity": [U_IN, 0.0, 0.0]}
        bc["left"]["thermalFluid"] = copy.deepcopy(INLET_TF)
        bc["left"]["chemical"] = {"type": "fixedValue", "N2": 1.0}
        bc["right"]["flow"] = {"type": "outlet_pressure", "rho": 1.0}
        bc["right"]["thermalFluid"] = copy.deepcopy(OUTLET_TF)
        for face in ("down", "up") if fmt == "2d" else ("down", "up", "forward", "back"):
            bc[face]["thermalFluid"] = copy.deepcopy(WALL_TF)
    cfg["basic"]["name"] = f"park_open_{fmt}"
    # Keep generated sampling aligned with analyze_park_open.py.  These are
    # part of the config contract, not hand-edited output annotations.
    items = cfg.setdefault("sampling", {}).setdefault("items", [])
    fields = {str(item.get("field")) for item in items if isinstance(item, dict)}
    if fmt == "3d":
        outlet_fields = [("tar.raw_S", "tar_outlet"), ("syngas.raw_S", "syngas_outlet")]
    else:
        outlet_fields = [("tar.S", "tar_outlet"), ("syngas.S", "syngas_outlet")]
    for field, name in outlet_fields:
        if field not in fields:
            items.extend([
                {"type": "outlet_flux", "field": field, "name": name, "interval": 0.5},
            ])
    return cfg


def main():
    for fmt in ("2d", "ax", "3d"):
        src = os.path.join(REPO, "configs", f"thick_particle_{fmt}.yaml")
        with open(src, "r", encoding="utf8") as f:
            cfg = yaml.load(f)
        cfg = patch(cfg, fmt)
        dst = os.path.join(REPO, "configs", f"park_open_{fmt}.yaml")
        with open(dst, "w", encoding="utf8") as f:
            yaml.dump(cfg, f)
        print(f"wrote {dst}")


if __name__ == "__main__":
    main()
