# Error Reference Guide

**Status:** ✅ Complete  
**Last Updated:**  
**Version:** v.2

---

## 📖 Overview

This guide provides a comprehensive reference for all validation errors that can occur during LBM configuration loading and simulation initialization. Use this to diagnose and fix issues in your configs.

### Quick Navigation

| Category | Errors | Section |
|----------|--------|---------|
| Basic Config | 6 | [Basic Configuration Errors](#basic-config-errors) |
| Flow Properties | 8 | [Flow Properties Errors](#flow-properties-errors) |
| Module Dependencies | 12 | [Module Dependency Errors](#module-dependency-errors) |
| Geometry & Porous Media | 10 | [Geometry & Porous Media Errors](#geometry--porous-media-errors) |
| Boundary Conditions | 15 | [Boundary Condition Errors](#boundary-condition-errors) |
| Thermal Properties | 9 | [Thermal Property Errors](#thermal-property-errors) |
| Chemical Properties | 11 | [Chemical Property Errors](#chemical-property-errors) |
| Radiation Properties | 7 | [Radiation Property Errors](#radiation-property-errors) |
| Output Control | 4 | [Output Control Errors](#output-control-errors) |
| Time Step Issues | 5 | [Time Step Stability Errors](#time-step-stability-errors) |

---

## 🔧 Using This Guide

### Reading Error Messages

Errors appear in the format:
```
ERROR: [Section] [Field]: [Description] [Reference]
```

Example:
```python
ERROR: 'flowProperties.viscosity.value' missing (required for type=constant)
See: docs/dev/validation_guide.md#flow-properties-constraints
```

### Getting Full Diagnostics

For detailed error information:
```bash
lbm -c my_config.yaml --verbose --check-config
```

Or programmatically:
```python
from LBM.config._config_validator import validate_config
errors, warnings = validate_config(config_dict)
for err in errors:
    print(f"✗ {err}")
```

---

## Basic Configuration Errors

### B01: Invalid Units Specification

```yaml
# ❌ ERROR
basic:
  units: SI        # Case-sensitive
  # or
  units: default   # Not recognized
```

**Error Message**:
```
ERROR: basic.units must be either 'si' or 'lattice', got: 'SI'
```

**Solution**:
```yaml
basic:
  units: si      # Correct (lowercase)
  # or
  units: lattice # For grid-based coordinates
```

**References**: 
- [`validation_guide.md`](./validation_guide.md#basic-section-requirements)
- [`units_guide.md`](../dev/units_guide.md)

---

### B02: Invalid Dimension Specified

```yaml
# ❌ ERROR
basic:
  dimension: 1    # Only 2 or 3 allowed
  # or
  dimension: 4    # Too high
```

**Error Message**:
```
ERROR: basic.dimension must be 2 or 3, got: 1
```

**Solution**:
```yaml
basic:
  dimension: 2     # For planar flows
  # or
  dimension: 3     # For 3D flows
```

**Notes**:
- `dimension: 2` requires `arch` compatible with 2D求解器
- `dimension: 3` requires sufficient memory (see preflight check)

---

### B03: Unknown Arch Field

```yaml
# ❌ ERROR
basic:
  arch: cpu-gpu       # Multi-architecture not supported
  # or
  arch: unknown       # Typo
```

**Error Message**:
```
ERROR: basic.arch unknown: 'cpu-gpu', use: cpu or gpu
```

**Solution**:
```yaml
basic:
  arch: cpu    # CPU only (default)
  # or
  arch: gpu    # GPU accelerated (if available)
```

---

### B04: Axisymmetric Flag Without Ax Solver

```yaml
# ❌ ERROR
basic:
  axisym: true    # Only valid for ax solver
  dimension: 2    # And using non-ax solver
```

**Error Message**:
```
ERROR: axisym=true but using LBM2D/LBM3D solver (requires LBM_ax)
See: docs/config/multiphysics.md
```

**Solution**:
```yaml
basic:
  dimension: 2    # Keep as 2D
  # OR if you need axisymmetric:
  # Use LBM_ax solver instead of LBM2D
```

---

### B05: Missing Required Basic Fields

```yaml
# ❌ ERROR
basic:
  # All required fields missing
```

**Error Message**:
```
ERROR: basic section incomplete: units/dimension/arch required
```

**Solution**:
```yaml
basic:
  units: si
  dimension: 2
  arch: cpu
```

---

### B06: Deprecated Field Found

```yaml
# ❌ ERROR
basic:
  solverType: lbm2d     # Old field name
```

**Error Message**:
```
ERROR: basic.solverType deprecated, removed in v
```

**Solution**:
```yaml
# Remove this field entirely
# The solver is selected automatically from config
```

---

## Flow Properties Errors

### F01: Invalid Equation of State

```yaml
# ❌ ERROR
flowProperties:
  eos: ideal       # Typo
  # or
  eos: perfect     # Wrong name
```

**Error Message**:
```
ValueError: Unknown EOS 'ideal': use compressible | incompressible | vanderwaals
            (legacy alias: ideal_gas / weakly_compressible)
```

**Valid EOS Options**:
| Value | Description | When to Use |
|-------|-------------|-------------|
| `incompressible` | Standard incompressible flow | Most common choice |
| `compressible` | rho-carrying equilibrium + dynamic-viscosity branch (weakly compressible); it does **not** close `p = ρRT` | Thermal simulations |
| `vanderwaals` | Real gas equation | Specialized applications |

Legacy spellings `ideal_gas` / `weakly_compressible` (and `idealgas` /
`weaklycompressible`) still load to the same flag as `compressible`, but the
loader names them once per process (`"… is a legacy spelling of
'compressible'"`). Write `compressible` in new configs.

---

### F02: Missing Viscosity Type

```yaml
# ❌ ERROR
flowProperties:
  viscosity: {}
```

**Error Message**:
```
ERROR: flowProperties.viscosity.type missing
```

**Solution**:
```yaml
flowProperties:
  viscosity:
    type: constant
    value: 1.8e-5
```

---

### F03: Sutherland Viscosity Missing Value

```yaml
# ❌ ERROR
flowProperties:
  viscosity:
    type: sutherland
    # Missing value field
```

**Error Message**:
```
ERROR: flowProperties.viscosity.value missing for type=sutherland
```

**Solution**:
```yaml
flowProperties:
  viscosity:
    type: sutherland
    value: 1.8e-5     # Reference viscosity at reference temp
```

**Additional Required Fields for Sutherland**:
```yaml
flowProperties:
  viscosity:
    type: sutherland
    value: 1.8e-5              # µ_ref at T_ref
    referenceTemperature: 293   # K
```

---

### F04: Permeability Coefficient Zero

```yaml
# ❌ ERROR
flowProperties:
  porousMedia:
    coefDarcy: 0    # Zero resistance means no porous media
```

**Error Message**:
```
ERROR: porousMedia.coefDarcy must be > 0, got: 0
```

**Solution**:
```yaml
flowProperties:
  porousMedia:
    coefDarcy: 1e6      # Typical range: 1e5 to 1e9
```

---

### F05: Forchheimer Coefficient Negative

```yaml
# ❌ ERROR
flowProperties:
  porousMedia:
    coefForchheimer: -100    # Cannot be negative
```

**Error Message**:
```
ERROR: porousMedia.coefForchheimer must be >= 0, got: -100
```

**Solution**:
```yaml
flowProperties:
  porousMedia:
    coefForchheimer: 100    # Non-negative value
```

---

### F06: Eos Incompatible with Viscosity

```yaml
# ❌ ERROR
flowProperties:
  eos: vanderwaals          # Only supports constant viscosity
  viscosity:
    type: sutherland        # Incompatible
```

**Error Message**:
```
ERROR: eos='vanderwaals' incompatible with viscosity.type='sutherland', use 'constant'
```

**Solution**:
```yaml
flowProperties:
  eos: vanderwaals
  viscosity:
    type: constant        # Changed from sutherland
    value: 1.8e-5
```

---

### F07: Body Force with Missing Components

```yaml
# ❌ ERROR
flowProperties:
  bodyForce: [0.1]        # Only 1 component for 3D case
```

**Error Message**:
```
ERROR: flowProperties.bodyForce must have 3 components for 3D, got: 1
```

**Solution**:
```yaml
flowProperties:
  bodyForce: [0.1, 0.0, 0.0]    # 3 components: x, y, z
```

---

### F08: Scalar Outflow Mode Invalid

```yaml
# ❌ ERROR
flowProperties:
  scalarOutflowIncomingOnly: falsey    # Invalid boolean
```

**Error Message**:
```
ERROR: flowProperties.scalarOutflowIncomingOnly must be boolean, got: falsey
```

**Solution**:
```yaml
flowProperties:
  scalarOutflowIncomingOnly: true   # Valid boolean values only
```

---

## Module Dependency Errors

### M01: Radiation Without Temperature

```yaml
# ❌ ERROR
module:
  radiation: true
  # temperature: false (or missing)
```

**Error Message**:
```
ERROR: module.radiation=true requires module.temperature=true first
```

**Solution**:
```yaml
module:
  temperature: true    # Enable thermal module FIRST
  radiation: true      # Then enable radiation
```

---

### M02: Chemistry Without Species

```yaml
# ❌ ERROR
module:
  chemistry: true

chemicalProperties:
  reactions:
    - Wood => Gas
      A: 1e10
  species:
    # Wood/Gas NOT declared here
```

**Error Message**:
```
ERROR: chemicalProperties.reactions reference undefined species: Wood, Gas
```

**Solution**:
```yaml
module:
  chemistry: true

chemicalProperties:
  reactions:
    - Wood => Gas
      A: 1e10
  species:
    Wood:
      is_solid: true
      molar_mass: 100.0
    Gas:
      molar_mass: 30.0
```

---

### M03: Porous Evolution Without Solid Density

```yaml
# ❌ ERROR
solid:
  particle:
    porosityEvolution: true
    
geometry:
  zones:
    - properties:
        porosity: 0.6
        # density MISSING
```

**Error Message**:
```
ERROR: solid.particle.porosityEvolution=true requires geometry.zones[].properties.density
```

**Solution**:
```yaml
solid:
  particle:
    porosityEvolution: true
    
geometry:
  zones:
    - properties:
        porosity: 0.6
        density: 614.3    # REQUIRED for evolution
        capacity: 1500.0
```

---

### M04: UDF Syntax Error

```yaml
# ❌ ERROR
solid:
  particle:
    darcyUdf: "invalid expression(   # Unbalanced parenthesis
```

**Error Message**:
```
ERROR: solid.particle.darcyUdf parse error: Unbalanced parentheses in: invalid expression(
```

**Solution**:
```yaml
solid:
  particle:
    darcyUdf: "1/((1-X)/2.5e6 + X/1.25e4)"    # Balanced expression
```

**Allowed Functions**: `+`, `-`, `*`, `/`, `^`, `min`, `max`, `exp`, `log`, `sqrt`

**Allowed Variables**: `T`, `X`, `eps`, `rho`

---

### M05: Multiple Conflicting Models

```yaml
# ❌ ERROR
solid:
  particle:
    darcyUdf: "..."           # User-defined function
    # AND
    porosityEvolution: true   # AND built-in evolution
    # These conflict without special handling
```

**Error Message**:
```
ERROR: darcyUdf and porosityEvolution both set—ensure they are compatible
```

**Solution**:
```yaml
solid:
  particle:
    porosityEvolution: true
    # Remove darcyUdf OR implement it carefully to avoid conflicts
```

---

### M06: Fluid Capacity Model Without Temperature

```yaml
# ❌ ERROR
thermalPropertiesFluid:
  conductivity:
    type: mixture           # Requires model lookup
    # But temperature module NOT enabled
```

**Error Message**:
```
ERROR: thermalPropertiesFluid.conductivity.type=mixture requires module.temperature=true
```

**Solution**:
```yaml
module:
  temperature: true        # Enable thermal module

thermalPropertiesFluid:
  conductivity:
    type: polynomial       # Alternative if T not needed
    data: [...]            # Polynomial coefficients
```

---

### M07: Mass Fraction Form Without Supported Solver

```yaml
# ❌ ERROR
initialCondition:
  diffusionForm: mass_fraction    # Only supported for 2D AB BGK
```

**Error Message**:
```
ERROR: initialCondition.diffusionForm=mass_fraction only supported for 2D AB BGK solver
```

**Solution**:
```yaml
initialCondition:
  diffusionForm: concentration    # Universally supported
  # or for 2D AB BGK only:
  # diffusionForm: mass_fraction
```

---

### M08: Volume Projection Without Pyro Source

```yaml
# ❌ ERROR
basic:
  pyroVolumeProjection: true
  # But pyroMassSource NOT enabled
```

**Error Message**:
```
ERROR: basic.pyroVolumeProjection=true requires basic.pyroMassSource=true
```

**Solution**:
```yaml
basic:
  pyroMassSource: true           # Enable mass source first
  pyroVolumeProjection: true     # Then enable volume projection
```

---

### M09: OpenZ Scalar BC Without Z Direction

```yaml
# ❌ ERROR
flowProperties:
  openZScalarBC: true             # Requires z-direction
dimension: 2                      # 2D has no z-direction
```

**Error Message**:
```
ERROR: flowProperties.openZScalarBC=true requires dimension=3
```

**Solution**:
```yaml
basic:
  dimension: 3     # Change to 3D
flowProperties:
  openZScalarBC: true
```

---

### M10: Isothermal with Thermal Properties

```yaml
# ❌ ERROR
module:
  temperature: false      # No thermal

thermalPropertiesFluid:   # But still defined
  conductivity: {...}
```

**Error Message**:
```
WARNING: module.temperature=false but thermalPropertiesFluid defined—these will be ignored
```

**Note**: This is a warning, not an error, but config is inconsistent.

**Solution**:
```yaml
module:
  temperature: false      # Stay isothermal

# Remove thermal property sections entirely to avoid confusion
# Or comment them out:
# thermalPropertiesFluid:
#   conductivity: {...}
```

---

### M11: Grid Scale Inconsistency

```yaml
# ❌ ERROR
spaceControl:
  geometry: [100, 100]    # Large domain
  DX: 1e-10               # Extremely small cells
```

**Error Message**:
```
ERROR: spaceControl.DX too small relative to geometry: 1e-10 → infinite cell count
```

**Solution**:
```yaml
spaceControl:
  geometry: [0.1, 0.1]    # Reasonable physical size
  DX: 1e-4                # Reasonable resolution
```

---

### M12: Initial Velocity Outside Physical Bounds

```yaml
# ❌ ERROR
initialCondition:
  flow:
    velocity: [10000, 0, 0]    # Unrealistic velocity
```

**Error Message**:
```
ERROR: initialCondition.flow.velocity[0]=10000 violates stability bounds (estimate: max ~100 m/s)
```

**Solution**:
```yaml
initialCondition:
  flow:
    velocity: [0.1, 0, 0]     # Reasonable initial guess
```

---

## Geometry & Porous Media Errors

### G01: Zone Extends Beyond Domain

```yaml
# ❌ ERROR
geometry:
  zones:
    - center: [1.5, 0.5, 0.0]    # Outside [0, Lx] where Lx=1.0
      size: [0.1, 0.1, 0.1]
```

**Error Message**:
```
ERROR: Zone 'solid_oxide' center exceeds domain boundary at x=1.5 (domain ends at x=1.0)
```

**Solution**:
```yaml
geometry:
  zones:
    - center: [0.5, 0.5, 0.0]    # Within domain bounds
      size: [0.1, 0.1, 0.1]
```

---

### G02: Invalid Zone Type

```yaml
# ❌ ERROR
geometry:
  zones:
    - type: triangle         # Not supported
```

**Error Message**:
```
ERROR: geometry.zones.type unrecognized: 'triangle', expected: box|sphere|cylinder|polyhedron
```

**Solution**:
```yaml
geometry:
  zones:
    - type: box              # Supported primitive shape
      # or
      - type: sphere
```

---

### G03: Porosity Outside Valid Range

```yaml
# ❌ ERROR
geometry:
  zones:
    - properties:
        porosity: 1.5        # > 1 impossible
```

**Error Message**:
```
ERROR: geometry.zones[].properties.porosity must be in (0,1), got: 1.5
```

**Solution**:
```yaml
geometry:
  zones:
    - properties:
        porosity: 0.95       # Valid range (0,1)
```

---

### G04: Overlapping Zones Without Conflict Resolution

```yaml
# ❌ ERROR
geometry:
  zones:
    - name: zone1
      center: [0.5, 0.5, 0.0]
      size: [0.5, 0.5, 0.1]
    - name: zone2              # Overlaps with zone1
      center: [0.5, 0.5, 0.0]
      size: [0.5, 0.5, 0.1]
```

**Error Message**:
```
WARNING: Zone 'zone2' overlaps with 'zone1'—use last-defined properties
```

**Solution**:
```yaml
geometry:
  zones:
    - name: outer_zone
      center: [0.5, 0.5, 0.0]
      size: [0.5, 0.5, 0.1]
    - name: inner_zone
      center: [0.5, 0.5, 0.0]
      size: [0.3, 0.3, 0.1]    # Smaller, contained within
```

---

### G05: Zero Volume Zone

```yaml
# ❌ ERROR
geometry:
  zones:
    - size: [0, 0, 0]          # Can't have zero size
```

**Error Message**:
```
ERROR: geometry.zones[].size cannot be zero in any dimension
```

**Solution**:
```yaml
geometry:
  zones:
    - size: [0.1, 0.1, 0.1]    # Non-zero dimensions
```

---

### G06: STL File Not Found

```yaml
# ❌ ERROR
geometry:
  stlFile: nonexistent.stl     # Doesn't exist
```

**Error Message**:
```
ERROR: STl file 'nonexistent.stl' not found—check path
```

**Solution**:
```yaml
geometry:
  stlFile: models/wheel.stl    # Valid path to STL file
```

---

### G07: Inconsistent Coordinate Systems

```yaml
# ❌ ERROR
geometry:
  zones:
    - center: [1.0, 1.0, 0.0]  # Center outside domain
      # But axisymmetric flag set
      axisym: true              # Inconsistent for 3D
```

**Error Message**:
```
ERROR: axisym=true incompatible with 3D geometry definition
```

**Solution**:
```yaml
basic:
  dimension: 2         # Or remove axisym flag
axisym: true           # Only for 2D cases
```

---

### G08: Missing Solid Density for Fixed Species

```yaml
# ❌ ERROR
chemicalProperties:
  species:
    Wood:
      is_solid: true
      # But no solid density defined anywhere
```

**Error Message**:
```
ERROR: Fixed species 'Wood' requires solid density—define via geometry.zones[] or basic.properties
```

**Solution**:
```yaml
# Option 1: Via geometry zones
geometry:
  zones:
    - properties:
        density: 614.3    # Define here

# Option 2: Globally
basic:
  solidDensity: 614.3     # Or define globally
```

---

### G09: Empty Zone List

```yaml
# ❌ ERROR
geometry:
  zones: []               # No zones defined
```

**Error Message**:
```
ERROR: geometry.zones cannot be empty—at least one zone required for porous modeling
```

**Solution**:
```yaml
geometry:
  zones:
    - name: empty_domain   # At minimum, define full domain as empty
      type: box
      center: [0.5, 0.5, 0.0]
      size: [1.0, 1.0, 0.1]
      properties:
        porosity: 1.0       # Completely empty (gas only)
```

---

### G10: Poro Model Undefined with VolumeFraction

```yaml
# ❌ ERROR
geometry:
  zones:
    - volumeFraction: true     # Uses porosityPorousModel by default
      # But no porousMedia.model defined
```

**Error Message**:
```
ERROR: geometry.volumesFraction=true requires flowProperties.porousMedia.model
```

**Solution**:
```yaml
geometry:
  zones:
    - volumeFraction: true
    
flowProperties:
  porousMedia:
    model: spherical          # Must define model
```

---

## Boundary Condition Errors

### BC01: Face Not Defined for All Directions

```yaml
# ❌ ERROR
boundaryCondition:
  left: ...
  right: ...
  # down/up missing for 2D case
```

**Error Message**:
```
ERROR: boundaryCondition missing required faces for dimension=2: down, up
```

**Solution**:
```yaml
boundaryCondition:
  left: ...
  right: ...
  down: ...                   # Required
  up: ...                     # Required
```

---

### BC02: Missing Flow BC Type

```yaml
# ❌ ERROR
boundaryCondition:
  left:
    flow:
      # type not specified
```

**Error Message**:
```
ERROR: boundaryCondition.left.flow.type missing
```

**Solution**:
```yaml
boundaryCondition:
  left:
    flow:
      type: inlet             # Required for all flow BCs
```

---

### BC03: Inlet Velocity Missing

```yaml
# ❌ ERROR
boundaryCondition:
  left:
    flow:
      type: inlet
      # velocity missing
```

**Error Message**:
```
ERROR: boundaryCondition.left.flow.velocity missing for type=inlet
```

**Solution**:
```yaml
boundaryCondition:
  left:
    flow:
      type: inlet
      velocity: [0.1, 0.0]    # Required
```

---

### BC04: Outlet Density Missing

```yaml
# ❌ ERROR
boundaryCondition:
  right:
    flow:
      type: outlet
      # rho missing
```

**Error Message**:
```
ERROR: boundaryCondition.right.flow.rho missing for type=outlet
```

**Solution**:
```yaml
boundaryCondition:
  right:
    flow:
      type: outlet
      rho: 1.0                # Required for outlet
```

---

### BC05: Invalid BC Type

```yaml
# ❌ ERROR
boundaryCondition:
  bottom:
    flow:
      type: walltype          # Not recognized
```

**Error Message**:
```
ERROR: boundaryCondition.bottom.flow.type unrecognized: 'walltype', expected: inlet|outlet|wall|symmetric|periodic
```

**Solution**:
```yaml
boundaryCondition:
  bottom:
    flow:
      type: wall              # Valid type
```

---

### BC06: Wall Velocity Provided

```yaml
# ❌ ERROR
boundaryCondition:
  top:
    flow:
      type: wall
      velocity: [0.1, 0.0]    # Walls don't accept velocity (no-slip)
```

**Error Message**:
```
ERROR: boundaryCondition.top.flow.velocity not allowed for type=wall
```

**Solution**:
```yaml
boundaryCondition:
  top:
    flow:
      type: wall              # No velocity field
```

---

### BC07: Periodic Faces Mismatched

```yaml
# ❌ ERROR
boundaryCondition:
  left:
    flow:
      type: periodic
  right:
    flow:
      type: wall              # Periodic must come in pairs
```

**Error Message**:
```
ERROR: periodic faces must be paired: left-right or front-back or top-bottom
```

**Solution**:
```yaml
boundaryCondition:
  left:
    flow:
      type: periodic
  right:
    flow:
      type: periodic          # Pair with left
```

---

### BC08: Symmetry Axis Missing

```yaml
# ❌ ERROR
boundaryCondition:
  bottom:
    flow:
      type: symmetric         # Symmetric needs axis specification
      # But no axis field provided
```

**Error Message**:
```
ERROR: boundaryCondition.bottom.flow.symmetry.axis required for type=symmetric
```

**Solution**:
```yaml
boundaryCondition:
  bottom:
    flow:
      type: symmetric
      axis: [0, 1, 0]         # Specify symmetry axis direction
```

---

### BC09: Concentration Boundary Without Species

```yaml
# ❌ ERROR
boundaryCondition:
  left:
    chemical:
      type: fixedValue
      Tar: 0.5                # Species Tar not declared
```

**Error Message**:
```
ERROR: chemical properties Tar not declared in chemicalProperties.species
```

**Solution**:
```yaml
# Declare the species first
chemicalProperties:
  species:
    Tar:
      molar_mass: 100.0

# Then use in boundary condition
boundaryCondition:
  left:
    chemical:
      type: fixedValue
      Tar: 0.5                # Now valid
```

---

### BC10: Mixed Boundary Types Not Compatible

```yaml
# ❌ ERROR
boundaryCondition:
  left:
    flow:
      type: inlet
    thermalFluid:
      type: none              # No thermal BC while flow inlet has velocity
    # Should specify thermal for inlet
```

**Error Message**:
```
WARNING: inlet face without corresponding thermal boundary—may cause issues with temperature module
```

**Solution**:
```yaml
boundaryCondition:
  left:
    flow:
      type: inlet
      velocity: [0.1, 0.0]
    thermalFluid:
      type: fixedValue
      T: 300                  # Add thermal BC for inlet
```

---

### BC11: Outlet Convective Velocity Profile Incompatible

```yaml
# ❌ ERROR
boundaryCondition:
  right:
    flow:
      type: outlet_convective
      uconv: 1.0              # uconv only for convective outlets
    velocityProfile: ...      # But also trying to set profile
```

**Error Message**:
```
ERROR: outlet_convective incompatible with velocityProfile—only use with type=inlet
```

**Solution**:
```yaml
boundaryCondition:
  right:
    flow:
      type: outlet_convective
      uconv: 1.0
    # Remove velocityProfile from outlet_convective
```

---

### BC12: Channel Inlet Pressure Mismatch

```yaml
# ❌ ERROR
boundaryCondition:
  left:
    flow:
      type: pressure_inlet
      pressure: 101325         # Absolute pressure, but expecting gauge
```

**Error Message**:
```
ERROR: pressure_inlet expects gauge pressure (Pa), got absolute (101325 Pa)
```

**Solution**:
```yaml
boundaryCondition:
  left:
    flow:
      type: pressure_inlet
      pressure: 0.0           # Gauge pressure (relative to ambient)
```

---

### BC13: Fixed Value Temperature Below Absolute Zero

```yaml
# ❌ ERROR
boundaryCondition:
  top:
    thermalFluid:
      type: fixedValue
      T: -50                  # Impossible (absolute zero is 0 K)
```

**Error Message**:
```
ERROR: boundaryCondition.top.thermalFluid.T=-50 below absolute zero (0 K)
```

**Solution**:
```yaml
boundaryCondition:
  top:
    thermalFluid:
      type: fixedValue
      T: 300                  # Positive Kelvin temperature
```

---

### BC14: Heat Flux Boundary With Neumann Type Mismatch

```yaml
# ❌ ERROR
boundaryCondition:
  top:
    thermalFluid:
      type: zeroGradient      # Neumann doesn't use heatFlux
      heatFlux: 100.0         # Irrelevant for zeroGradient
```

**Error Message**:
```
WARNING: boundaryCondition.top.thermalFluid.heatFlux not used with type=zeroGradient
```

**Solution**:
```yaml
boundaryCondition:
  top:
    thermalFluid:
      type: fixedValue        # Use Dirichlet for prescribed T
      T: 688
      # or keep zeroGradient without heatFlux
```

---

### BC15: Radial Boundary Without Axisymmetric

```yaml
# ❌ ERROR
boundaryCondition:
  radial:
    flow:
      type: wall              # radial only valid for axisymmetric
```

**Error Message**:
```
ERROR: boundaryCondition.radial only valid for axisymmetric (axisym=true)
```

**Solution**:
```yaml
basic:
  axisym: true        # Enable axisymmetry

boundaryCondition:
  radial:
    flow:
      type: wall        # Now valid
```

---

## Thermal Property Errors

### T01: Missing Conductivity Type

```yaml
# ❌ ERROR
thermalPropertiesFluid:
  conductivity: {}
```

**Error Message**:
```
ERROR: thermalPropertiesFluid.conductivity.type missing
```

**Solution**:
```yaml
thermalPropertiesFluid:
  conductivity:
    type: constant        # Required
    value: 0.026
```

---

### T02: Constant Conductivity Missing Value

```yaml
# ❌ ERROR
thermalPropertiesFluid:
  conductivity:
    type: constant
    # value missing
```

**Error Message**:
```
ERROR: thermalPropertiesFluid.conductivity.value missing for type=constant
```

**Solution**:
```yaml
thermalPropertiesFluid:
  conductivity:
    type: constant
    value: 0.026          # Required
```

---

### T03: Polynomial Data Missing

```yaml
# ❌ ERROR
thermalPropertiesFluid:
  conductivity:
    type: polynomial
    # data array missing
```

**Error Message**:
```
ERROR: thermalPropertiesFluid.conductivity.data missing for type=polynomial
```

**Solution**:
```yaml
thermalPropertiesFluid:
  conductivity:
    type: polynomial
    data:                 # Required coefficient list
      - 0.026             # Constant term
      - 0.0001            # Linear term
      - 1e-7              # Quadratic term
```

---

### T04: NASA7 Coefficients Incomplete

```yaml
# ❌ ERROR
thermalPropertiesFluid:
  capacity:
    type: NASA7
    coefficients: [1.0]   # Need 7 coefficients
```

**Error Message**:
```
ERROR: thermalPropertiesFluid.capacity.NASA7.coefficients must have 7 elements, got: 1
```

**Solution**:
```yaml
thermalPropertiesFluid:
  capacity:
    type: NASA7
    coefficients:         # Exactly 7 coefficients required
      - 1.0
      - 2.0
      - 3.0
      - 4.0
      - 5.0
      - 6.0
      - 7.0
```

---

### T05: Mixture Model Without Component List

```yaml
# ❌ ERROR
thermalPropertiesFluid:
  conductivity:
    type: mixture
    # components array missing
```

**Error Message**:
```
ERROR: thermalPropertiesFluid.conductivity.mixture.components required
```

**Solution**:
```yaml
thermalPropertiesFluid:
  conductivity:
    type: mixture
    components:           # Required component list
      - name: N2
        fraction: 0.79
      - name: O2
        fraction: 0.21
```

---

### T06: Radiative Absorption Layer Thickness Zero

```yaml
# ❌ ERROR
radiationProperties:
  absorptionLayerThickness: 0    # Cannot be zero
```

**Error Message**:
```
ERROR: radiationProperties.absorptionLayerThickness must be > 0, got: 0
```

**Solution**:
```yaml
radiationProperties:
  absorptionLayerThickness: 0.01   # Typical: 0.001 to 0.1 meters
```

---

### T07: Ambient Temperature Below Absolute Zero

```yaml
# ❌ ERROR
radiationProperties:
  Tambient: -50      # Impossible
```

**Error Message**:
```
ERROR: radiationProperties.Tambient=-50 below absolute zero (0 K)
```

**Solution**:
```yaml
radiationProperties:
  Tambient: 293.15     # Room temperature in Kelvin
```

---

### T08: Specific Heat Capacity Model Unsupported

```yaml
# ❌ ERROR
thermalPropertiesFluid:
  capacity:
    type: unsupported_model    # Not implemented
```

**Error Message**:
```
ERROR: thermalPropertiesFluid.capacity.type='unsupported_model' not recognized
```

**Solution**:
```yaml
thermalPropertiesFluid:
  capacity:
    type: constant        # Or: constant|NASA7|polynomial|mixture
    value: 1005
```

---

### T09: Thermal Diff Model Without Basis

```yaml
# ❌ ERROR
thermalPropertiesSolid:
  thermalDiff: derived     # Requires fluid properties
  # But thermalPropertiesFluid missing
```

**Error Message**:
```
ERROR: thermalPropertiesSolid.thermalDiff=derived requires thermalPropertiesFluid to be fully defined
```

**Solution**:
```yaml
thermalPropertiesFluid:
  conductivity: {...}
  capacity: {...}

thermalPropertiesSolid:
  thermalDiff: derived      # Now valid since fluid properties defined
```

---

## Chemical Property Errors

### C01: Reaction Without Activation Energy

```yaml
# ❌ ERROR
chemicalProperties:
  reactions:
    - Wood => Gas
      A: 1e10
      Ea:               # Missing
```

**Error Message**:
```
ERROR: chemicalProperties.reactions[].Ea (activation energy) missing
```

**Solution**:
```yaml
chemicalProperties:
  reactions:
    - Wood => Gas
      A: 1e10
      Ea: 150000        # Required activation energy (J/mol)
```

---

### C02: Invalid Pre-exponential Factor Sign

```yaml
# ❌ ERROR
chemicalProperties:
  reactions:
    - Reactant => Product
      A: -1e10           # Negative rate constant
```

**Error Message**:
```
ERROR: chemicalProperties.reactions[].A must be positive, got: -1e10
```

**Solution**:
```yaml
chemicalProperties:
  reactions:
    - Reactant => Product
      A: 1e10            # Positive rate constant required
```

---

### C03: Reaction Products Not Declared

```yaml
# ❌ ERROR
chemicalProperties:
  reactions:
    - Wood => Tar + Gas
  species:
    Wood: {...}
    # Tar/Gas missing
```

**Error Message**:
```
ERROR: reaction products Tar, Gas not declared in chemicalProperties.species
```

**Solution**:
```yaml
chemicalProperties:
  reactions:
    - Wood => Tar + Gas
  species:
    Wood: {...}
    Tar: {...}           # Declare all products
    Gas: {...}
```

---

### C04: Rate Unit Mismatch

```yaml
# ❌ ERROR
chemicalProperties:
  reactions:
    - Reactant => Product
      unit: mole-based    # But Ea given in kJ/mol
      Ea: 150              # Wrong magnitude for J/mol units
```

**Error Message**:
```
WARNING: reaction unit=mole-based but Ea=150 seems inconsistent (expected J/mol range)
```

**Solution**:
```yaml
chemicalProperties:
  reactions:
    - Reactant => Product
      unit: mole-based     # Explicitly declare
      Ea: 150000           # Match units (J/mol for mole-based)
```

---

### C05: Fixed Species Without Solid Marking

```yaml
# ❌ ERROR
chemicalProperties:
  species:
    Wood:
      fixed: true         # Marked as fixed
      is_solid: false     # But not marked as solid
```

**Error Message**:
```
ERROR: species Wood fixed=true requires is_solid=true
```

**Solution**:
```yaml
chemicalProperties:
  species:
    Wood:
      fixed: true
      is_solid: true      # Fixed species must be solid
```

---

### C06: Gas Species Without Diffusivity

```yaml
# ❌ ERROR
chemicalProperties:
  species:
    Gas:
      molar_mass: 30.0
      # diff: missing (required for mobile species)
```

**Error Message**:
```
ERROR: mobile species 'Gas' missing diffusivity (diff parameter required)
```

**Solution**:
```yaml
chemicalProperties:
  species:
    Gas:
      molar_mass: 30.0
      diff: 1e-5          # Diffusivity required for mobile species
```

---

### C07: Reaction Stoichiometry Imbalance

```yaml
# ❌ ERROR
chemicalProperties:
  reactions:
    - H2 + O2 => H2O       # Not balanced (2H, 2O vs 2H, 1O)
```

**Error Message**:
```
WARNING: reaction stoichiometry may be unbalanced—verify coefficients
```

**Solution**:
```yaml
chemicalProperties:
  reactions:
    - 2H2 + O2 => 2H2O     # Balanced reaction
```

---

### C08: Multiple Reactions Same Name

```yaml
# ❌ ERROR
chemicalProperties:
  reactions:
    - name: r1
      Reactant => Product
      A: 1e10
    - name: r1             # Duplicate name
      Reactant => Product
      A: 2e10
```

**Error Message**:
```
ERROR: chemicalProperties.reactions duplicate name 'r1'
```

**Solution**:
```yaml
chemicalProperties:
  reactions:
    - name: r1
      Reactant => Product
      A: 1e10
    - name: r2             # Unique names
      Reactant => Product
      A: 2e10
```

---

### C09: Inert Species Without Molecular Weight

```yaml
# ❌ ERROR
chemicalProperties:
  species:
    N2:
      inert: true
      # molar_mass missing
```

**Error Message**:
```
ERROR: inert species 'N2' missing molar_mass
```

**Solution**:
```yaml
chemicalProperties:
  species:
    N2:
      inert: true
      molar_mass: 28.0      # Required even for inert species
```

---

### C10: Reaction Order Negative

```yaml
# ❌ ERROR
chemicalProperties:
  reactions:
    - Reactant => Product
      order: -1            # Negative reaction order
```

**Error Message**:
```
ERROR: chemicalProperties.reactions[].order must be >= 0, got: -1
```

**Solution**:
```yaml
chemicalProperties:
  reactions:
    - Reactant => Product
      order: 1             # Positive reaction order
```

---

### C11: Pressure Dependence Invalid Exponent

```yaml
# ❌ ERROR
chemicalProperties:
  reactions:
    - Reactant => Product
      b: 2.5               # High pressure dependence exponent
```

**Error Message**:
```
WARNING: chemicalProperties.reactions[].b=2.5 unusually high (typically -1 to 1 for most reactions)
```

**Solution**:
```yaml
chemicalProperties:
  reactions:
    - Reactant => Product
      b: 0                 # Typically 0 for pressure-independent reactions
```

---

## Radiation Property Errors

### R01: Emissivity Outside Valid Range

```yaml
# ❌ ERROR
radiationProperties:
  emissivity: 1.5          # > 1 impossible
```

**Error Message**:
```
ERROR: radiationProperties.emissivity must be in [0,1], got: 1.5
```

**Solution**:
```yaml
radiationProperties:
  emissivity: 0.8          # Typical range: 0 to 1
```

---

### R02: Absorption Coefficient Negative

```yaml
# ❌ ERROR
radiationProperties:
  absorptionCoeff: -100     # Cannot be negative
```

**Error Message**:
```
ERROR: radiationProperties.absorptionCoeff must be >= 0, got: -100
```

**Solution**:
```yaml
radiationProperties:
  absorptionCoeff: 100      # Non-negative value
```

---

### R03: Radiation Model Disabled But Properties Set

```yaml
# ❌ ERROR
module:
  radiation: false          # Disabled

radiationProperties:        # But properties still defined
  emissivity: 0.8
```

**Error Message**:
```
WARNING: radiationProperties defined but module.radiation=false—will be ignored
```

**Solution**:
```yaml
module:
  radiation: true           # Enable radiation to use properties
  
radiationProperties:
  emissivity: 0.8
```

---

### R04: View Factor Matrix Incomplete

```yaml
# ❌ ERROR
radiationProperties:
  viewFactors:              # Incomplete matrix
    - [0.5, 0.5]
    # Missing second row for 2x2 matrix
```

**Error Message**:
```
ERROR: radiationProperties.viewFactors matrix incomplete—for N surfaces need N×N entries
```

**Solution**:
```yaml
radiationProperties:
  viewFactors:              # Complete square matrix
    - [0.5, 0.5]
    - [0.5, 0.5]
```

---

### R05: Black Body Emissivity Zero

```yaml
# ❌ ERROR
radiationProperties:
  emissivity: 0             # Perfect reflector (black body would be 1)
```

**Error Message**:
```
INFO: radiationProperties.emissivity=0 specifies perfect reflector (not black body)—verify intent
```

**Solution**:
```yaml
# If you want absorber:
radiationProperties:
  emissivity: 1.0           # Black body (perfect absorber)
# Or if truly want perfect reflector:
radiationProperties:
  emissivity: 0.0           # OK for mirrored surfaces
```

---

### R06: Spectral Band Width Invalid

```yaml
# ❌ ERROR
radiationProperties:
  spectralBandWidth: 0      # Cannot be zero
```

**Error Message**:
```
ERROR: radiationProperties.spectralBandWidth must be > 0, got: 0
```

**Solution**:
```yaml
radiationProperties:
  spectralBandWidth: 1.0    # Positive bandwidth value
```

---

### R07: Scattering Albedo Inconsistent

```yaml
# ❌ ERROR
radiationProperties:
  scatteringAlbedo: 1.5     # > 1 implies emission from scattering
```

**Error Message**:
```
ERROR: radiationProperties.scatteringAlbedo must be in [0,1], got: 1.5
```

**Solution**:
```yaml
radiationProperties:
  scatteringAlbedo: 0.8     # Valid range: 0 to 1
```

---

## Output Control Errors

### O01: VTK Path Not Relative

```yaml
# ❌ ERROR
outputControl:
  vtk:
    path: /home/user/results/vtk    # Absolute path
```

**Error Message**:
```
ERROR: outputControl.vtk.path must be relative (starts with './'), got: '/home/user/results/vtk'
```

**Solution**:
```yaml
outputControl:
  vtk:
    path: ./results/vtk    # Relative path starting with './'
```

---

### O02: Snapshot Interval Zero

```yaml
# ❌ ERROR
outputControl:
  snapshot:
    interval: 0           # Can't save every step
```

**Error Message**:
```
ERROR: outputControl.snapshot.interval must be > 0, got: 0
```

**Solution**:
```yaml
outputControl:
  snapshot:
    interval: 10.0        # Save every 10 seconds
```

---

### O03: Log Frequency Non-positive

```yaml
# ❌ ERROR
outputControl:
  log:
    interval: -100        # Negative frequency
```

**Error Message**:
```
ERROR: outputControl.log.interval must be > 0, got: -100
```

**Solution**:
```yaml
outputControl:
  log:
    interval: 1000        # Every 1000 steps
```

---

### O04: Checkpoint Path Violates Naming Convention

```yaml
# ❌ ERROR
outputControl:
  checkpoint:
    path: ../data/checkpoints.npz    # Goes outside project
```

**Error Message**:
```
ERROR: outputControl.checkpoint.path must stay within project directory structure
```

**Solution**:
```yaml
outputControl:
  checkpoint:
    path: runs/checkpoint      # Inside project tree
```

---

## Time Step Stability Errors

### TS01: CFL Condition Violated

```yaml
# ❌ ERROR
timeControl:
  DT: 1e-3      # Large time step
  # Combined with high velocity
```

**Error Message**:
```
ERROR: Time step DT=1e-3 likely violates CFL condition (estimated limit: 5e-4)
```

**Solution**:
```yaml
timeControl:
  DT: 5e-4      # Reduce time step to satisfy CFL
```

---

### TS02: Maximum Steps Exceeded Warning

```yaml
# ❌ ERROR
timeControl:
  steps: 100000000    # Very large number
  endTime: 1000
```

**Error Message**:
```
WARNING: timeControl.steps=100000000 unusually large—verify intended simulation duration
```

**Solution**:
```yaml
timeControl:
  steps: 100000       # Reasonable number
  endTime: 1000        # Consistent with steps
```

---

### TS03: DT Too Small for Numerical Precision

```yaml
# ❌ ERROR
timeControl:
  DT: 1e-15           # Effectively zero due to precision limits
```

**Error Message**:
```
ERROR: timeControl.DT=1e-15 too small—below numerical precision threshold
```

**Solution**:
```yaml
timeControl:
  DT: 1e-6            # Minimum practical time step
```

---

### TS04: Time Start After End

```yaml
# ❌ ERROR
timeControl:
  startTime: 1000
  endTime: 500        # Backward in time?
```

**Error Message**:
```
ERROR: timeControl.startTime=1000 > endTime=500—start must be ≤ end
```

**Solution**:
```yaml
timeControl:
  startTime: 0
  endTime: 1000       # Forward in time
```

---

### TS05: Negative Total Duration

```yaml
# ❌ ERROR
timeControl:
  startTime: 100
  endTime: 50         # Net negative
```

**Error Message**:
```
ERROR: total simulation time (endTime-startTime) must be positive, got: -50
```

**Solution**:
```yaml
timeControl:
  startTime: 0
  endTime: 1000       # Ensure endTime > startTime
```

---

## 📚 Related Documentation

- [Validation Rules](./validation_guide.md) - Comprehensive validation rules
- [YAML Best Practices](../config/YAML_best_practices.md) - Configuration syntax
- [Units Guide](./units_guide.md) - Unit conversion rules
- [Multiphysics Coupling](../config/multiphysics.md) - Multi-physics setup

---

**Last Updated**:  
**Version**: v.2  
**References**: [`_config_validator.py`](../../src/LBM/config/_config_validator.py), [`app.py::load_all`](../../src/LBM/app.py#1100)
