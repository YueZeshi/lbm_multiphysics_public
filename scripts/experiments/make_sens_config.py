#!/usr/bin/env python
"""从粗网格基准配置 configs/ax_qz350_bed_ramp20_6rxn_coarse.yaml 派生
qz350 灵敏度变体配置（仅改"一个旋钮"，其余逐键与基准相同）。

用法:
  python scripts/experiments/make_sens_config.py OUT.yaml \
      [--porosity P] [--darcy D] [--kin K] [--bedR R] [--tubeR R]

  --porosity P : 改 bio 床孔隙率。为尽量隔离"孔隙率→气隙/渗透/固体份额"效应，
                 把 rho 按 体积密度 = rho*(1-porosity) ≈ 600*0.6=360 恒定 缩放：
                 rho = 360/(1-P)。wood IC 字段不变 ⇒ 质量归一口径不变。
                 （α 若随固体份额轻微变化，仅作筛查，结论会标注）
  --darcy D    : 改 bio 床 Darcy 阻力系数（变渗透/流场阻力）。
  --kin K      : 所有 6 反应 A 乘以 K（整体动力学快慢敏感性）。
  --bedR R     : 床/料柱半径（m）。把 qz_wool_1/bio_bed/qz_wool_2 三个盒的径向
                 跨度都设为 [0,R]（料柱整体缩小），管径 Lr 不变 ⇒ 出现 R..R_tube
                 的气环。测试"缩小床半径"这唯一便宜杠杆（滞后∝R²、时间∝R²）。
                 R 必须 < 当前管半径(0.0245)。
  --tubeR R    : 管/炉半径（m）。床+棉整体填满新管（盒径向跨度 [0,R]），
                 并据 DX 重算 Lr=(nr-1)*DX 使 R_eff≈R、nr=int(R/DX)。
                 测试"炉膛尺度"对壁→床距离/流场横截面的影响（与 bedR 耦合：
                 床即填满管）。注意 nr 必须 <60（viz 的 DX 判档阈值），故 R≤0.028。
"""
import sys
import yaml

BASE = "configs/ax_qz350_bed_ramp20_6rxn_coarse.yaml"
GEOM_BOXES = ("qz_wool_1", "bio_bed", "qz_wool_2")


def _set_box_rextent(cfg, r_extent):
    """把三个几何盒的径向跨度设为 [0, r_extent]（center[0]=r/2, size[0]=r）。"""
    for name in GEOM_BOXES:
        box = cfg["geometry"][name]
        box["center"][0] = r_extent / 2.0
        box["size"][0] = r_extent


def main():
    out = sys.argv[1]
    poro = darcy = kin = bedR = tubeR = None
    i = 2
    while i < len(sys.argv):
        a = sys.argv[i]
        if a == "--porosity" and i + 1 < len(sys.argv):
            poro = float(sys.argv[i + 1]); i += 2
        elif a == "--darcy" and i + 1 < len(sys.argv):
            darcy = float(sys.argv[i + 1]); i += 2
        elif a == "--kin" and i + 1 < len(sys.argv):
            kin = float(sys.argv[i + 1]); i += 2
        elif a == "--bedR" and i + 1 < len(sys.argv):
            bedR = float(sys.argv[i + 1]); i += 2
        elif a == "--tubeR" and i + 1 < len(sys.argv):
            tubeR = float(sys.argv[i + 1]); i += 2
        else:
            i += 1

    with open(BASE) as f:
        cfg = yaml.safe_load(f)

    changed = []
    if poro is not None:
        bio = cfg["initialCondition"]["solid"]["bio"]
        old = bio.get("porosity")
        bio["porosity"] = poro
        bio["rho"] = 360.0 / (1.0 - poro)          # 保体积密度恒定
        changed.append(f"porosity {old}->{poro}, rho->{bio['rho']:.1f}")

    if darcy is not None:
        old = cfg["initialCondition"]["solid"]["bio"]["darcy"]
        cfg["initialCondition"]["solid"]["bio"]["darcy"] = darcy
        changed.append(f"darcy {old}->{darcy:g}")

    if kin is not None:
        for r in cfg["chemicalProperties"]["reactions"]:
            oldA = r["rate-constant"]["A"]
            r["rate-constant"]["A"] = float(oldA) * kin
        changed.append(f"all reaction A *{kin:g}")

    if bedR is not None:
        tube_r = cfg["spaceControl"]["geometry"][0]   # 当前 Lr (=R_tube 近似)
        if bedR >= tube_r:
            raise SystemExit(f"--bedR {bedR} 必须 < 管半径 {tube_r}")
        _set_box_rextent(cfg, bedR)
        changed.append(f"bedR(三盒 r 跨度)->{bedR*1000:.1f}mm (管 Lr 固定 {tube_r*1000:.1f}mm)")

    if tubeR is not None:
        DX = cfg["spaceControl"]["DX"]
        nr = int(round(tubeR / DX))
        if nr >= 60:
            raise SystemExit(f"--tubeR {tubeR} -> nr={nr} >=60，viz DX 判档会错；请 ≤0.028")
        Lr = (nr - 1) * DX
        cfg["spaceControl"]["geometry"][0] = Lr
        _set_box_rextent(cfg, tubeR)
        changed.append(f"tubeR Lr->{Lr*1000:.1f}mm nr={nr} (床+棉填满管)")

    with open(out, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False)
    print(f"wrote {out}  |  " + "  ".join(changed))


if __name__ == "__main__":
    main()
