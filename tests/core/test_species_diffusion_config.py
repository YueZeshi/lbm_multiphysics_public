"""Configuration-only diffusion contract tests; never construct a solver."""

import logging
from types import SimpleNamespace

import pytest

from LBM.config._case_factory import build_case
from LBM.config._config_loader import load_chemical_properties
from LBM.config._config_validator import validate_config
from LBM.config._species_diffusion import species_diffusion_form


@pytest.fixture(scope="session", autouse=True)
def init_taichi():
    """Override the repository's runtime fixture: these tests need no ti.init."""
    yield


@pytest.fixture(autouse=True)
def forbid_taichi_init(monkeypatch):
    import taichi as ti

    def forbidden(*args, **kwargs):
        raise AssertionError("Configuration tests must not initialize Taichi")

    monkeypatch.setattr(ti, "init", forbidden)


def case(form="mass_fraction"):
    cfg = build_case(chemistry=True)
    cfg["chemicalProperties"] = {
        "type": "input", "diffusionForm": form, "inertSpecie": "N2",
        "species": {"N2": {"molemass": 28}, "A": {"state": "fluid"}},
    }
    return cfg


class RecordingSolver:
    def __init__(self):
        self.events = []

    def set_chemistry_delay(self, value):
        pass

    def set_chemistry_subcycle(self, value):
        pass

    def add_species(self, name, *, fixed=False, molar_mass=1.0, is_solid=False):
        self.events.append(("species", name, fixed))

    def set_inert_specie(self, name):
        self.events.append(("inert", name))

    def set_species_diffusion_form(self, form):
        self.events.append(("form", form))

    def load_cantera(self, path):
        self.events.append(("cantera", path))


def load(cfg, solver):
    load_chemical_properties(cfg, solver, True, False, logging.getLogger(__name__))


@pytest.mark.parametrize("equation", ["N2 => A", "A => N2", "A + N2 => A + 2 N2"])
def test_inert_net_reaction_rejected(equation):
    cfg = case()
    cfg["chemicalProperties"]["reactions"] = [{"equation": equation}]
    with pytest.raises(ValueError, match="zero net reaction coefficient"):
        species_diffusion_form(cfg)


def test_inert_zero_net_catalyst_allowed_without_kinetics_claim():
    cfg = case()
    cfg["chemicalProperties"]["reactions"] = [{"equation": "A + N2 => A + N2"}]
    assert species_diffusion_form(cfg) == "mass_fraction"


@pytest.mark.parametrize("boundary", ["convective", "unknown", None])
def test_app_unknown_mass_fraction_bc_raises(boundary):
    from types import SimpleNamespace

    from LBM.app import _load_chemical_bc

    solver = SimpleNamespace(species_diffusion_form="mass_fraction")
    with pytest.raises(ValueError, match="Unsupported mass_fraction chemical BC"):
        _load_chemical_bc(0, {"chemical": {"type": boundary}}, solver, logging.getLogger(__name__))


class ConcentrationBcSolver:
    """Stub for the `concentration` branch of app._load_chemical_bc (no solver built)."""

    species_diffusion_form = "concentration"

    def __init__(self, names, inert=("N2",), fixed=()):
        self.specieName = list(names)
        self.species = [SimpleNamespace(name=n, isInert=n in inert, fix=n in fixed)
                        for n in names]
        self.bc = {}
        self.value = {}

    def set_specie_BC(self, name, face, bc_type):
        self.bc[(name, face)] = int(bc_type)

    def set_specie_BC_value(self, name, face, value):
        self.value[(name, face)] = float(value)


def test_concentration_fixedValue_honours_listed_reactive_species(caplog):
    """A declared fixedValue inlet must not silently recirculate the domain's products.

    Before only *inert* species got stamped; every reactive species fell
    through to zeroGradient, so an inflow carried the interior concentration (ax
    macro-TGA: inlet tar flux 5.07e-4 kg/s inward vs outlet 4.55e-4 outward, net
    evacuation ~0 over 600 s — report 13.a).
    """
    from LBM.app import _load_chemical_bc
    from LBM.util.flag import BC

    solver = ConcentrationBcSolver(["N2", "wood", "tar", "syngas"], fixed=("wood",))
    block = {"chemical": {"type": "fixedValue", "N2": 1.0, "tar": 0.0}}
    with caplog.at_level(logging.WARNING):
        _load_chemical_bc(2, block, solver, logging.getLogger(__name__))

    assert solver.bc[("N2", 2)] == int(BC.fixedValue)
    assert solver.value[("N2", 2)] == 1.0
    assert solver.bc[("tar", 2)] == int(BC.fixedValue)
    assert solver.value[("tar", 2)] == 0.0
    # unlisted reactive species: behaviour unchanged (zeroGradient) but now announced
    assert solver.bc[("syngas", 2)] == int(BC.zeroGradient)
    assert "syngas" in caplog.text and "fall back to zeroGradient" in caplog.text
    # FIX species are not face-stamped at all
    assert ("wood", 2) not in solver.bc


def test_concentration_fixedValue_silent_when_every_species_listed(caplog):
    from LBM.app import _load_chemical_bc
    from LBM.util.flag import BC

    solver = ConcentrationBcSolver(["N2", "tar", "syngas"])
    block = {"chemical": {"type": "fixedValue", "N2": 1.0, "tar": 0.0, "syngas": 0.0}}
    with caplog.at_level(logging.WARNING):
        _load_chemical_bc(2, block, solver, logging.getLogger(__name__))

    assert [solver.bc[(n, 2)] for n in ("N2", "tar", "syngas")] == [int(BC.fixedValue)] * 3
    assert caplog.text == ""


def test_open_zero_gradient_contract_is_explicit():
    from types import SimpleNamespace

    from LBM.LBM2D._core import LBM2DBase
    from LBM.util.flag import BC, BC_FLOW

    solver = SimpleNamespace(species_diffusion_form="mass_fraction",
                             species=[SimpleNamespace(fix=False, BC=[BC.zeroGradient])],
                             bc=[BC_FLOW.outlet])
    with pytest.raises(ValueError, match="closed wall"):
        LBM2DBase._validate_species_boundary_contract(solver)


def test_default_mass_fraction():
    cfg = case("concentration")
    del cfg["chemicalProperties"]["diffusionForm"]
    assert species_diffusion_form(cfg) == "mass_fraction"
    solver = RecordingSolver()
    load(cfg, solver)
    assert solver.events[-2:] == [("inert", "N2"), ("form", "mass_fraction")]
    assert build_case(chemistry=True)["chemicalProperties"]["diffusionForm"] == "mass_fraction"


def porous_case(**over):
    cfg = case()
    cfg["chemicalProperties"]["diffusionForm"] = "mass_fraction_porous"
    cfg["module"]["porous_media"] = True
    cfg["initialCondition"]["solid"] = {
        "solid1": {"zone": "ALL", "type": "poro", "porosity": 0.4}}
    for key, value in over.items():
        if key == "module":
            cfg["module"].update(value)
        else:
            cfg[key] = value
    return cfg


def test_porous_form_accepted_with_porous_block():
    cfg = porous_case()
    assert species_diffusion_form(cfg) == "mass_fraction_porous"
    assert validate_config(cfg) == 0
    solver = RecordingSolver()
    load(cfg, solver)
    assert solver.events[-1] == ("form", "mass_fraction_porous")
    assert solver._porous_config_request == {}


def test_porous_form_stages_explicit_request():
    cfg = porous_case()
    cfg["chemicalProperties"]["porous"] = {
        "rho_g": 1.2, "q": [0.01, 0.0], "diffusionBasis": "bulk"}
    assert species_diffusion_form(cfg) == "mass_fraction_porous"
    solver = RecordingSolver()
    load(cfg, solver)
    assert solver._porous_config_request == {
        "rho_g": 1.2, "q": [0.01, 0.0], "diffusionBasis": "bulk"}


@pytest.mark.parametrize("module", [{"porous_media": False}, {"porous_media": None}])
def test_porous_form_falls_back_without_porous_module(module, caplog):
    cfg = porous_case(module=module)
    with caplog.at_level(logging.WARNING):
        assert species_diffusion_form(cfg) == "mass_fraction"
    assert "falling back" in caplog.text


def test_porous_form_falls_back_without_porous_media_key(caplog):
    cfg = porous_case()
    del cfg["module"]["porous_media"]
    with caplog.at_level(logging.WARNING):
        assert species_diffusion_form(cfg) == "mass_fraction"
    assert "falling back" in caplog.text


def test_porous_form_falls_back_without_porous_block(caplog):
    cfg = porous_case()
    del cfg["initialCondition"]["solid"]
    with caplog.at_level(logging.WARNING):
        assert species_diffusion_form(cfg) == "mass_fraction"
    assert "falling back" in caplog.text
    # An explicit chemicalProperties.porous block is the accepted alternative.
    cfg["chemicalProperties"]["porous"] = {"rho_g": 1.2}
    assert species_diffusion_form(cfg) == "mass_fraction_porous"


def porous_case_3d():
    """A 3D porous chemistry case through the real factory (six faces, nz)."""
    cfg = case3d("mass_fraction_porous")
    cfg["module"]["porous_media"] = True
    cfg["initialCondition"]["solid"] = {
        "solid1": {"zone": "ALL", "type": "poro", "porosity": 0.4}}
    return cfg


def test_porous_form_3d_config_path_accepted():
    """3D asks for mass_fraction_porous → accepted since the 3D solver ports
    `_auto_build_porous_fields` : validate passes and the loader
    stages the porous request exactly like the 2D path.  Before that port a
    3D yaml asking for the porous form was rejected here ("field-level API")
    because the R fields would never have been injected."""
    cfg = porous_case_3d()
    assert species_diffusion_form(cfg) == "mass_fraction_porous"
    assert validate_config(cfg, dim=3) == 0
    solver = RecordingSolver()
    load(cfg, solver)
    assert solver.events[-1] == ("form", "mass_fraction_porous")
    assert solver._porous_config_request == {}


def test_porous_form_3d_config_path_stages_explicit_request():
    cfg = porous_case_3d()
    cfg["chemicalProperties"]["porous"] = {
        "rho_g": 1.2, "q": [0.01, 0.0, 0.0], "diffusionBasis": "bulk"}
    assert species_diffusion_form(cfg) == "mass_fraction_porous"
    solver = RecordingSolver()
    load(cfg, solver)
    assert solver._porous_config_request == {
        "rho_g": 1.2, "q": [0.01, 0.0, 0.0], "diffusionBasis": "bulk"}


def test_porous_form_3d_still_rejects_axisym_aa_mrt():
    """The 3D acceptance keeps the shared AB-BGK-non-axisym capability core."""
    cfg = porous_case_3d()
    cfg["basic"]["collision"] = "mrt"
    with pytest.raises(ValueError, match="2D/3D AB BGK"):
        species_diffusion_form(cfg)
    cfg2 = porous_case_3d()
    cfg2["basic"]["streaming"] = "aa"
    with pytest.raises(ValueError, match="2D/3D AB BGK"):
        species_diffusion_form(cfg2)


@pytest.mark.parametrize("form", ["mass_fraction", "concentration"])
def test_loader_order_and_valid_config(form):
    cfg = case(form)
    assert validate_config(cfg) == 0
    solver = RecordingSolver()
    load(cfg, solver)
    assert solver.events == [
        ("species", "N2", False), ("species", "A", False),
        ("inert", "N2"), ("form", form),
    ]


@pytest.mark.parametrize("form", ["unknown", "MASS_FRACTION", "", None, [], {}])
def test_unknown_enum_rejected(form, capsys):
    cfg = case(form)
    assert validate_config(cfg) == 1
    assert "diffusionForm" in capsys.readouterr().out
    with pytest.raises(ValueError, match="diffusionForm"):
        load(cfg, RecordingSolver())


@pytest.mark.parametrize("overrides", [
    {"axisym": True, "streaming": "ab-pattern"},
    {"streaming": "aa"},
    {"streaming": "aa-pattern"}, {"collision": "mrt"},
    {"streaming": "slbm"}, {"streaming": "nonsense"},
    {"collision": "nonsense"}, {"streaming": "", "arch": "cuda"},
])
def test_unsupported_modes(overrides, capsys):
    cfg = case()
    cfg["basic"].update(overrides)
    assert validate_config(cfg) == 1
    assert "requires 2D/3D AB BGK" in capsys.readouterr().out
    solver = RecordingSolver()
    with pytest.raises(ValueError, match="requires 2D/3D AB BGK"):
        load(cfg, solver)
    assert solver.events == []


def case3d(form="mass_fraction"):
    """A 3D AB BGK chemistry case built through the real factory (six faces,
    nz, space control) — overriding `basic.dimension` on a 2D config would not
    be a config a validator ever sees."""
    cfg = build_case(dim=3, chemistry=True)
    cfg["basic"].update(arch="cpu", streaming="ab", collision="bgk")
    cfg["chemicalProperties"] = {
        "type": "input", "diffusionForm": form, "inertSpecie": "N2",
        "species": {"N2": {"molemass": 28}, "A": {"state": "fluid"}},
    }
    return cfg


def test_3d_ab_bgk_is_supported_by_explicit_mass_fraction():
    """The 3D port is opt-IN: an explicit diffusionForm is honoured, validate
    passes, and the loader reaches the solver setter."""
    cfg = case3d()
    assert species_diffusion_form(cfg) == "mass_fraction"
    assert validate_config(cfg, dim=3) == 0
    solver = RecordingSolver()
    load(cfg, solver)
    assert solver.events[-1] == ("form", "mass_fraction")


@pytest.mark.parametrize("overrides", [
    {"streaming": "aa"},
    {"collision": "mrt"},
    {"streaming": "", "arch": "cuda"},
])
def test_3d_non_ab_bgk_still_rejected(overrides, capsys):
    """Opening 3D does not open 3D AA / MRT / cuda-defaulted-aa."""
    cfg = case3d()
    cfg["basic"].update(**overrides)
    assert validate_config(cfg, dim=3) == 1
    assert "requires 2D/3D AB BGK" in capsys.readouterr().out
    with pytest.raises(ValueError, match="requires 2D/3D AB BGK"):
        load(cfg, RecordingSolver())


def test_3d_omitted_key_keeps_concentration():
    """DEFAULT-vs-CAPABILITY split: 3D can run mass_fraction when asked, but an
    OMITTED diffusionForm must not switch the law that every archived 3D
    chemistry number was produced with."""
    cfg = case3d()
    del cfg["chemicalProperties"]["diffusionForm"]
    assert species_diffusion_form(cfg) == "concentration"
    assert validate_config(cfg, dim=3) == 0
    solver = RecordingSolver()
    load(cfg, solver)
    assert solver.events[-1] == ("form", "concentration")


def test_3d_porous_form_config_path_now_accepted():
    """Formerly the 2D-only gate ("the 3D solver cannot build the R fields
    from a config yet") — the `_auto_build_porous_fields` port
    turned this into the documented accept leg (see
    test_porous_form_3d_config_path_accepted)."""
    cfg = case3d("mass_fraction_porous")
    cfg["module"]["porous_media"] = True
    cfg["initialCondition"]["solid"] = {
        "solid1": {"zone": "ALL", "type": "poro", "porosity": 0.4}}
    assert species_diffusion_form(cfg) == "mass_fraction_porous"
    assert validate_config(cfg, dim=3) == 0
    solver = RecordingSolver()
    load(cfg, solver)
    assert solver.events[-1] == ("form", "mass_fraction_porous")


def test_axisym_explicit_mass_fraction_supported():
    """: ax/axisym + AB + BGK 明确 opt-in mass_fraction 被接受
    （碰撞侧 Y·∇ρ 修正 + 分数形式径向 F_des，LBM_ax/_flow.py）；缺省仍为
    concentration（归档对齐）。"""
    cfg = case("mass_fraction")
    cfg["basic"]["axisym"] = True
    assert validate_config(cfg) == 0
    solver = RecordingSolver()
    load(cfg, solver)
    assert ("form", "mass_fraction") in solver.events


def test_axisym_omitted_form_defaults_to_concentration(capsys):
    cfg = case()
    cfg["chemicalProperties"].pop("diffusionForm")  # omitted key = the default path
    cfg["basic"]["axisym"] = True
    assert validate_config(cfg) == 0
    solver = RecordingSolver()
    load(cfg, solver)
    assert ("form", "concentration") in solver.events


def test_axisym_porous_form_config_path_rejected():
    """The porous form has no ax implementation at all (the solver setter only
    accepts concentration/mass_fraction), so the config path must refuse it by
    name rather than declare a mode whose fields are never injected."""
    cfg = porous_case()
    cfg["basic"]["axisym"] = True
    with pytest.raises(ValueError, match="field-level API"):
        species_diffusion_form(cfg)


@pytest.mark.parametrize("overrides", [
    {"streaming": "AB-pattern", "collision": "BGK"},
    {"streaming": "", "arch": "cpu"},
])
def test_supported_defaults_and_aliases(overrides):
    cfg = case()
    cfg["basic"].update(overrides)
    assert species_diffusion_form(cfg) == "mass_fraction"


@pytest.mark.parametrize("inert", [None, "", " ", "missing", ["N2"], ["N2", "A"], 0])
def test_exactly_one_valid_inert(inert, capsys):
    cfg = case()
    cfg["chemicalProperties"]["inertSpecie"] = inert
    assert validate_config(cfg) == 1
    assert "inertSpecie" in capsys.readouterr().out
    with pytest.raises(ValueError, match="inertSpecie"):
        load(cfg, RecordingSolver())


@pytest.mark.parametrize("entry", [{"state": "solid"}, {"type": "solid"}, {"state": "invalid"}])
def test_fixed_or_invalid_inert(entry):
    cfg = case()
    cfg["chemicalProperties"]["species"]["N2"] = entry
    with pytest.raises(ValueError, match="non-FIX"):
        species_diffusion_form(cfg)
    assert validate_config(cfg) == 1


def test_legacy_concentration_3d_without_setter():
    cfg = case("concentration")
    cfg["basic"]["dimension"] = 3
    solver = RecordingSolver()
    solver.set_species_diffusion_form = None
    load(cfg, solver)
    assert solver.events[-1] == ("inert", "N2")


def test_missing_mass_fraction_setter():
    solver = RecordingSolver()
    solver.set_species_diffusion_form = None
    with pytest.raises(ValueError, match="solver.set_species_diffusion_form"):
        load(case(), solver)


@pytest.mark.parametrize("name", ["N2", "wood(S)", "missing"])
def test_cantera_inert_validation(tmp_path, name):
    path = tmp_path / "mechanism.yaml"
    path.write_text("species:\n  - name: N2\n  - name: wood(S)\n", encoding="utf-8")
    cfg = case()
    cfg["chemicalProperties"].update(type="cantera", path=str(path), inertSpecie=name)
    solver = RecordingSolver()
    if name == "N2":
        assert validate_config(cfg) == 0
        load(cfg, solver)
        assert solver.events == [
            ("cantera", str(path)), ("inert", "N2"), ("form", "mass_fraction")]
    else:
        assert validate_config(cfg) == 1
        with pytest.raises(ValueError, match="non-FIX"):
            load(cfg, solver)
        assert solver.events == []


def test_missing_inert_key():
    cfg = case()
    del cfg["chemicalProperties"]["inertSpecie"]
    with pytest.raises(ValueError, match="exactly one"):
        species_diffusion_form(cfg)
    assert validate_config(cfg) == 1


@pytest.mark.parametrize("contents", [None, "species: [", "{}", "species: null"])
def test_invalid_cantera_mechanism(tmp_path, contents):
    path = tmp_path / "invalid.yaml"
    if contents is not None:
        path.write_text(contents, encoding="utf-8")
    cfg = case()
    cfg["chemicalProperties"].update(type="cantera", path=str(path))
    assert validate_config(cfg) == 1
    with pytest.raises(ValueError):
        load(cfg, RecordingSolver())


def test_inactive_chemistry_still_validates_enum():
    cfg = case("typo")
    cfg["module"]["chemistry"] = False
    assert validate_config(cfg) == 1
    with pytest.raises(ValueError, match="diffusionForm"):
        load_chemical_properties(cfg, object(), False, False, logging.getLogger(__name__))


@pytest.mark.parametrize("enabled", [False, None, 0, 1, "true"])
def test_mass_fraction_requires_explicit_chemistry_true(enabled, capsys):
    cfg = case()
    cfg["module"]["chemistry"] = enabled
    assert validate_config(cfg) == 1
    assert "requires module.chemistry=true" in capsys.readouterr().out
    with pytest.raises(ValueError, match=r"module\.chemistry=true"):
        load_chemical_properties(cfg, object(), False, False, logging.getLogger(__name__))


@pytest.mark.parametrize("module", [{}, {"chemical": False}, {"chemical_reaction": True}, None])
def test_mass_fraction_requires_chemistry_key(module):
    cfg = case()
    cfg["module"] = module
    with pytest.raises(ValueError, match=r"module\.chemistry=true"):
        species_diffusion_form(cfg)


def test_mass_fraction_rejects_disabled_loader_argument():
    cfg = case()
    assert cfg["module"]["chemistry"] is True
    with pytest.raises(ValueError, match="requires isChemical=True"):
        load_chemical_properties(cfg, object(), False, False, logging.getLogger(__name__))


def test_disabled_explicit_concentration_preserves_early_return():
    cfg = case("concentration")
    cfg["module"]["chemistry"] = False
    assert species_diffusion_form(cfg) == "concentration"
    assert validate_config(cfg) == 0
    load_chemical_properties(cfg, object(), False, False, logging.getLogger(__name__))


def test_default_mass_fraction_rejected_when_chemistry_disabled():
    cfg = case("concentration")
    del cfg["chemicalProperties"]["diffusionForm"]
    cfg["module"]["chemistry"] = False
    with pytest.raises(ValueError, match=r"module\.chemistry=true"):
        species_diffusion_form(cfg)
    assert validate_config(cfg) == 1


def test_disabled_without_chemical_properties_preserves_early_return():
    load_chemical_properties(
        {"module": {"chemistry": False},
         "chemicalProperties": {"diffusionForm": "concentration"}},
        object(), False, False, logging.getLogger(__name__))

