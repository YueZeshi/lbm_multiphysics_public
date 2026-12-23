"""Pure configuration contract for species diffusion (no solver/Taichi import)."""

import logging
from collections.abc import Mapping

from ..util.validation import require_zero_net_reaction

logger = logging.getLogger(__name__)

# Forms sharing the mass-fraction law (Y=C/R with gradient correction);
# mass_fraction_porous also consumes prescribed porous fields (R=eps*rho_g, u=q/eps).
MASS_FRACTION_FORMS = ("mass_fraction", "mass_fraction_porous")


def _mass_fraction_ab_bgk(config) -> bool:
    """Shared capability core: AB streaming + BGK collision, chemistry on.

    Reads the loader's streaming/collision defaults (omitted ``streaming`` is
    ``aa`` on cuda, ``ab`` otherwise), so the predicates below differ only in the
    dimension/axisym they accept.  AX is wired for ``ab`` only.
    """
    if (config.get("module") or {}).get("chemistry") is not True:
        return False
    basic = config.get("basic") or {}
    streaming = basic.get("streaming", "")
    streaming = streaming.lower() if isinstance(streaming, str) else streaming
    if streaming == "":
        streaming = "aa" if basic.get("arch", "cpu") == "cuda" else "ab"
    collision = basic.get("collision", "bgk")
    collision = collision.lower() if isinstance(collision, str) else collision
    if collision != "bgk":
        return False
    if basic.get("axisym", False):
        return streaming == "ab"
    return streaming in ("ab", "ab-pattern")


def _mass_fraction_supported(config, form="mass_fraction") -> bool:
    """True when this config can run the requested form when ASKED for it.

    The plain ``mass_fraction`` law runs on AB+BGK in 2D Cartesian (D2Q5), 3D
    (D3Q7) and AX; AA, ET/SLBM and MRT use concentration.  An explicit
    ``diffusionForm`` the solver cannot honour must raise (no silent downgrade).
    ``mass_fraction_porous`` needs the porous R=eps*rho_g fields; AX has no porous
    form at all (its setter accepts concentration/mass_fraction only).
    """
    basic = config.get("basic") or {}
    dimension = basic.get("dimension")
    axisym = bool(basic.get("axisym", False))
    if form == "mass_fraction_porous":
        return dimension in (2, 3) and not axisym and _mass_fraction_ab_bgk(config)
    return dimension in (2, 3) and _mass_fraction_ab_bgk(config)


def _mass_fraction_default(config) -> bool:
    """True when an OMITTED ``diffusionForm`` key means mass_fraction.

    Narrower than :func:`_mass_fraction_supported`: only the 2D Cartesian default
    shipped as a migration, while the 3D chemistry and ax benchmark families were
    archived under the concentration law -- they get the form only by name.
    """
    basic = config.get("basic") or {}
    return basic.get("dimension") == 2 and not basic.get("axisym", False) and _mass_fraction_ab_bgk(config)


def _has_porous_block(config):
    """True when the config carries a porous block.

    Sources: an explicit ``chemicalProperties.porous`` mapping (rho_g / q / basis),
    or any ``initialCondition.solid`` entry of type ``poro``.
    """
    chem = config.get("chemicalProperties") or {}
    explicit = chem.get("porous")
    if isinstance(explicit, Mapping) and len(explicit) > 0:
        return True
    solids = (config.get("initialCondition") or {}).get("solid")
    if isinstance(solids, Mapping):
        for entry in solids.values():
            if isinstance(entry, Mapping) and entry.get("type") == "poro":
                return True
    return False


def _parse_inert_net_coefficient(reactions, inert):
    """Validate that `inert` has zero net stoichiometric coefficient."""
    for reaction in reactions or []:
        equation = reaction.get("equation", "") if isinstance(reaction, Mapping) else ""
        sides = equation.replace("<=>", "|").replace("=>", "|").replace("=", "|").split("|")
        if len(sides) != 2:
            raise ValueError("mass_fraction reaction equation must have two sides")
        coefficients = []
        for side in sides:
            coefficient = 0.0
            for term in side.split("+"):
                tokens = term.split()
                if tokens and tokens[-1] == inert:
                    coefficient += float(tokens[0]) if len(tokens) == 2 else 1.0
            coefficients.append(coefficient)
        require_zero_net_reaction(
            "mass_fraction inertSpecie", (coefficients[1] - coefficients[0],))


def _load_cantera_mechanism(chem):
    """Read the cantera mechanism YAML; raise an actionable error when absent."""
    import ruamel.yaml

    path = chem.get("path")
    if not isinstance(path, str) or not path:
        raise ValueError(
            "chemicalProperties.diffusionForm=mass_fraction with type=cantera "
            "requires a mechanism file path"
        )
    try:
        with open(path, encoding="utf-8") as handle:
            return ruamel.yaml.YAML(typ="safe").load(handle) or {}
    except OSError as exc:
        raise ValueError(f"cantera mechanism {path!r} unreadable: {exc}") from exc
    except ruamel.yaml.YAMLError as exc:
        raise ValueError(f"cantera mechanism {path!r} is not valid YAML: {exc}") from exc


def _validate_cantera_inert(chem):
    """Validate inertSpecie against the mechanism: one existing fluid species.

    Cantera solid species carry the ``(S)``/``(s)`` suffix; they are FIX
    inventories and cannot act as the dependent gas-phase carrier.
    """
    mechanism = _load_cantera_mechanism(chem)
    inert = chem.get("inertSpecie")
    species_list = mechanism.get("species")
    if not isinstance(species_list, list) or not species_list:
        raise ValueError("cantera mechanism must define a nonempty species list")
    names = set()
    for entry in species_list:
        if isinstance(entry, Mapping) and isinstance(entry.get("name"), str):
            names.add(entry["name"])
    if inert not in names:
        raise ValueError(
            f"chemicalProperties.inertSpecie={inert!r} must identify exactly one "
            "existing non-FIX (fluid) species for diffusionForm=mass_fraction"
        )
    if inert.lower().endswith("(s)"):
        raise ValueError(
            f"chemicalProperties.inertSpecie={inert!r} must identify exactly one "
            "existing non-FIX (fluid) species for diffusionForm=mass_fraction"
        )
    reactions = mechanism.get("reactions")
    if isinstance(reactions, list):
        _parse_inert_net_coefficient(reactions, inert)


def species_diffusion_form(config):
    """Return the diffusion form or raise an actionable configuration error."""
    chem = config.get("chemicalProperties") or {}
    if not chem:
        # No chemical section: nothing to diffuse.  The mass-fraction default only
        # governs *configured* chemistry blocks.
        return "concentration"
    if not isinstance(chem, Mapping):
        # ``chemicalProperties: cantera.yaml`` (a path where a mapping belongs) used
        # to die with a bare ``AttributeError: 'str' object has no attribute 'get'``.
        raise ValueError(
            "chemicalProperties must be a mapping of keys (type/species/...), "
            f"got {type(chem).__name__} ({chem!r})"
        )
    if "diffusionForm" not in chem:
        # The mass-fraction DEFAULT only applies where the SOLVER can run it AND
        # the family's archived parity allows the flip: Cartesian 2D AB BGK defaults
        # to mass_fraction, while 3D and AX keep concentration (their archived digits
        # were produced with it); an explicit ``diffusionForm: mass_fraction`` always
        # raises where the solver cannot honour it.
        if (config.get("basic") or {}).get("axisym", False):
            logger.info(
                "chemicalProperties.diffusionForm not set: the axisymmetric "
                "family keeps the legacy concentration default (archived "
                "parity); set diffusionForm: mass_fraction explicitly to "
                "opt in"
            )
            return "concentration"
        if ((config.get("module") or {}).get("chemistry") is True
                and not _mass_fraction_default(config)):
            logger.info(
                "chemicalProperties.diffusionForm not set and mass_fraction is "
                "not the default for this solver (the default applies only to "
                "2D Cartesian AB BGK): using the legacy concentration form"
            )
            return "concentration"
        form = "mass_fraction"
    else:
        form = chem["diffusionForm"]
    if form not in ("concentration",) + MASS_FRACTION_FORMS:
        raise ValueError(
            f"chemicalProperties.diffusionForm={form!r}: expected concentration, "
            "mass_fraction or mass_fraction_porous"
        )
    if form == "concentration":
        return form

    if form == "mass_fraction_porous":
        module = config.get("module") or {}
        if module.get("porous_media") is not True or not _has_porous_block(config):
            logger.warning(
                "chemicalProperties.diffusionForm=mass_fraction_porous requires "
                "module.porous_media=true and a porous block (eps/rho_g/q); "
                "falling back to mass_fraction on the bulk inventory"
            )
            form = "mass_fraction"

    if (config.get("module") or {}).get("chemistry") is not True:
        raise ValueError(
            "chemicalProperties.diffusionForm=mass_fraction requires module.chemistry=true"
        )

    if not _mass_fraction_supported(config, form):
        if form == "mass_fraction_porous":
            raise ValueError(
                "chemicalProperties.diffusionForm=mass_fraction_porous requires "
                "a 2D/3D AB BGK non-axisym chemistry config; AX/axisym has no "
                "porous form at all, and AA, MRT and other streaming/collision "
                "modes are unsupported (in 3D the porous mode is field-level "
                "API set_porous_transport_fields() only for non-config paths)"
            )
        raise ValueError(
            "chemicalProperties.diffusionForm=mass_fraction requires 2D/3D AB BGK "
            "(2D Cartesian, AX/axisym or 3D; axisym needs streaming: ab); "
            "AA, MRT and other streaming/collision modes are unsupported"
        )

    inert = chem.get("inertSpecie")
    if not isinstance(inert, str) or not inert.strip():
        raise ValueError(
            "chemicalProperties.inertSpecie must name exactly one valid non-FIX species "
            "for diffusionForm=mass_fraction"
        )
    kind = chem.get("type")
    if kind == "input":
        species = chem.get("species") or {}
        entry = species.get(inert) if isinstance(species, Mapping) else None
        valid = (isinstance(entry, Mapping)
                 and entry.get("state", entry.get("type", "fluid")) == "fluid")
        if not valid:
            raise ValueError(
                f"chemicalProperties.inertSpecie={inert!r} must identify exactly one "
                "existing non-FIX (fluid) species for diffusionForm=mass_fraction"
            )
        _parse_inert_net_coefficient(chem.get("reactions"), inert)
    elif kind == "cantera":
        _validate_cantera_inert(chem)
    else:
        raise ValueError(
            "chemicalProperties.diffusionForm=mass_fraction requires type=input or cantera"
        )
    return form
