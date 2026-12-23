"""Role: guard the alpha-parity identity between the reference OF case and our solid config.

Callers: make test-fast / CI-adjacent static gates; audit 5.216; design 8.78.9.

Why this exists: the KR arm (design 8.71) swapped our wood conductivity 0.2046 -> 0.341,
called it a "parity parameter from the reference case", and closed the k axis on that reading.
The reference pair is (K 0.341, rho 1050) and ours is (k 0.2046, rho 630): both give
alpha = 1.804e-07 m^2/s, so the parity transform is k_ours = 0.6 * K_ref = 0.2046 -- i.e. no
change. Setting k = K_ref therefore inflates alpha by 1/0.6 = 1.667, which is what the KR/KDH
arms actually measured. This gate fails if anyone re-declares the K_ref swap as parity.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
REF_YAML = ROOT / "docs/of/of_reference_case_parameters.yaml"
BASE_CFG = ROOT / "configs/park6_3d_2026-11-01/parity/T783_co05_3d150_fv.yaml"
KR_CFG = ROOT / "configs/park6_3d_2026-11-01/parity/T783_kr_refk_3d150_fv.yaml"
KDH_CFG = ROOT / "configs/park6_3d_2026-11-01/parity/T783_kdh_ref_3d150_fv.yaml"

SOLID_FRACTION = 0.6  # 1 - porosity 0.4, both configs and the reference decomposition


def _load(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _solid_zone(cfg):
    solid = cfg.get("initialCondition", {}).get("solid", {})
    for entry in solid.values():
        if isinstance(entry, dict) and entry.get("rho"):
            return entry
    raise AssertionError("no solid zone with an explicit rho in %s" % BASE_CFG.name)


def _species_k(cfg, name):
    species = cfg["chemicalProperties"]["species"]
    return float(species[name]["thermal"]["conductivity"]), float(
        species[name]["thermal"]["capacity"]
    )


def ref_numbers():
    ref = _load(REF_YAML)["solidThermophysicalProperties"]["wood"]
    return float(ref["K"]), float(ref["Cp"]), float(ref["rho"])


def our_numbers():
    cfg = _load(BASE_CFG)
    k, cp = _species_k(cfg, "wood")
    rho = float(_solid_zone(cfg)["rho"])
    return k, cp, rho


def test_reference_yaml_is_read_not_defaulted():
    k_ref, cp_ref, rho_ref = ref_numbers()
    assert (k_ref, cp_ref, rho_ref) == (0.341, 1800.0, 1050.0)
    # the /0.6 comment in the file is the whole point: K_ref is a bed-scale number
    text = REF_YAML.read_text(encoding="utf-8")
    assert "0.6" in text.splitlines()[0] or "/0.6" in text


def test_alpha_parity_holds_between_the_two_decompositions():
    k_ref, cp_ref, rho_ref = ref_numbers()
    k_our, cp_our, rho_our = our_numbers()
    alpha_ref = k_ref / (cp_ref * rho_ref)
    alpha_our = k_our / (cp_our * rho_our)
    assert alpha_ref == pytest.approx(1.8042e-07, rel=5e-3)
    assert alpha_our == pytest.approx(alpha_ref, rel=5e-3), (alpha_our, alpha_ref)


def test_our_k_is_the_parity_transform_not_the_reference_number():
    k_ref, _cp_ref, _rho_ref = ref_numbers()
    k_our, _cp, _rho = our_numbers()
    assert k_our == pytest.approx(SOLID_FRACTION * k_ref, rel=2e-3)
    assert k_our != pytest.approx(k_ref, rel=1e-2)


def test_the_kr_swap_inflates_alpha_by_one_over_solid_fraction():
    k_ref, _cp_ref, _rho_ref = ref_numbers()
    k_base, _cp, _rho = our_numbers()
    inflation = k_ref / k_base
    assert inflation == pytest.approx(1.0 / SOLID_FRACTION, rel=1e-2), inflation
    for path in (KR_CFG, KDH_CFG):
        cfg = _load(path)
        k_arm, _cp = _species_k(cfg, "wood")
        assert k_arm == pytest.approx(k_ref, rel=1e-3), path.name
        assert float(_solid_zone(cfg)["rho"]) == pytest.approx(_rho, rel=1e-3), (
            "%s also changed rho; the inflation argument only holds while rho is fixed"
            % path.name
        )


def test_gate_has_teeth_when_the_base_config_is_missing(tmp_path):
    missing = tmp_path / "nope.yaml"
    with pytest.raises(OSError):
        _load(missing)
