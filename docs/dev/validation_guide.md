# Configuration Validation Guide

**Status:** ✅ Complete  
**Last Updated:**  
**Version:** v.2

---

## 📖 Overview

This guide explains how configuration validation works in LBM solver, what rules are enforced, and how to diagnose and fix validation errors.

### Quick Start

```bash
# Validate your config before running
lbm -c my_config.yaml --check-config

# Get detailed diagnostic report
lbm -c my_config.yaml --verbose --preflight

# Run simulation with real-time validation
lbm -c my_config.yaml --verify
```

---

## 🔍 Validation Architecture

### Two-Layer Validation System

The solver uses a two-layer validation approach:

#### Layer 1: Schema/Structure Validation (Compile Time)
- **When**: During config loading (`yaml.load`)
- **What**: Checks YAML structure, required keys, basic types
- **Error Type**: Immediate `ValueError` or `KeyError`
- **Location**: `src/LBM/config/_config_loader.py`

#### Layer 2: Physics/Logic Validation (Runtime)
- **When**: During solver initialization and first steps
- **What**: Checks physical consistency, parameter ranges, model compatibility
- **Error Type**: `Warning`, `Info`, or `ValueError` based on severity
- **Location**: `src/LBM/config/_config_validator.py` + various domain validators

---

## ✅ Mandatory Validation Rules

### Basic Section Requirements

```yaml
basic:
  units: si|lattice      # Must be one of these two
  dimension: 2|3         # Only 2D or 3D allowed
  arch: cpu|gpu          # Hardware target
  
  # Optional but recommended
  axisym: true           # Only valid if dimension: 2 AND using ax solver
```

**Validation Errors**:
```
ERROR: 'units' must be either 'si' or 'lattice', got: 'SI'
ERROR: 'dimension' must be 2 or 3, got: 4
ERROR: 'arch' unknown: 'cpu-gpu-multi', use: cpu or gpu
```

### Flow Properties Constraints

```yaml
flowProperties:
  eos: incompressible|compressible|vanderwaals
  viscosity: {type: constant|sutherland, value: ...}
```

**Valid Values by Eos**:
| EOS | Valid Viscosity Types | Notes |
|-----|----------------------|-------|
| `incompressible` | `constant`, `sutherland` | Most common |
| `compressible` | `constant`, `sutherland` | Requires temperature module |
| `vanderwaals` | `constant` only | Experimental, limited use |

**Common Errors**:
```yaml
# ❌ WRONG
eos: ideal   # Typo, should be: compressible

viscosity: 
  type: sutherland    # Need value too when using sutherland
  # Missing 'value' field

# ✅ CORRECT
eos: incompressible
viscosity: {type: constant, value: 1.8e-5}
```

---

## ⚠️ Conditional Rules (Module Dependencies)

Some validation rules only apply when certain modules are enabled.

### Temperature Module Requirements

When `module.temperature: true`:

```yaml
module:
  temperature: true

# MUST have these sections:
thermalPropertiesFluid:
  conductivity: {...}
  capacity: {...}

thermalPropertiesSolid:
  conductivity: {...}
  capacity: {...}

initialCondition:
  flow:
    rho: 1.0
  thermalFluid: {T: 300}     # Or initial TF temperature
  thermalSolid: {T: 300}     # Or initial TS temperature

boundaryCondition:
  left:
    thermalFluid: {type: fixedValue, T: 300}    # OR other BC types
```

**Validation Error Messages**:
```
ERROR: module.temperature=true requires 'thermalPropertiesFluid.conductivity'
ERROR: module.temperature=true requires 'thermalPropertiesFluid.capacity'
ERROR: initialCondition.thermalFluid.T missing (required for temperature module)
ERROR: boundaryCondition.left.thermalFluid missing (required for all faces)
```

### Chemistry Module Requirements

When `module.chemistry: true`:

```yaml
module:
  chemistry: true

chemicalProperties:
  reactions:                         # At least one reaction required
    - Reactant => Product
      A: 1e10
      Ea: 150000
  
  species:                           # All reactants/products listed
    Reactant:
      is_solid: true
      molar_mass: 100.0
    
    Product:
      molar_mass: 50.0

initialCondition:
  chemical:                          # Initial composition required
    N2: 1.0                          # Mole fractions summing to ~1
```

**Critical Validation Checks**:
```yaml
# ❌ ERROR: Reaction without all species declared
reactions:
  - Wood => Gas
    A: 1e10

species:
  Wood: {}                            # OK
  # Gas not listed → ERROR

# ✅ FIXED
species:
  Wood: {is_solid: true, molar_mass: 100.0}
  Gas: {molar_mass: 30.0}             # Both declared
```

### Radiation Module Dependencies

Radiation requires temperature module:

```yaml
module:
  temperature: true      # REQUIRED FIRST
  radiation: true        # Then radiation

# Radiation-specific requirements:
radiationProperties:
  emissivity: 0.8                    # Wall emissivity
  absorptionLayerThickness: 0.01     # In meters
  Tambient: 300                      # Environment temperature
```

**Conditional Validation**:
```
ERROR: module.radiation=true requires module.temperature=true
ERROR: radiationProperties.emissivity must be in [0,1], got: 1.5
ERROR: radiationProperties.absorptionLayerThickness must be > 0
```

---

## 🧪 Geometry & Porous Media Validation

### Volume Fraction Zones

```yaml
geometry:
  zones:
    - name: biomass_bed
      type: box
      center: [0.5, 0.5, 0.05]
      size: [1.0, 1.0, 0.1]
      volumeFraction: true           # Critical for porous media
      
      properties:                   # Required with volumeFraction
        porosity: 0.4
        density: 614.3
        capacity: 1500.0
```

**Validation Rules**:

1. **Zone geometry must fit in domain**:
```
WARNING: Zone 'solid_oxide' center [1.5, 0.5, 0.0] exceeds domain size [1.0, 0.1]
```

2. **Porosity bounds**:
```yaml
# ❌ INVALID
porosity: 1.5       # > 1 means negative solid fraction

# ✅ VALID  
porosity: 0.99      # Close to 1 = very open, OK

# ⚠️ WARNING (but valid)
porosity: 0.05      # Very dense, may cause numerical issues
```

3. **Properties consistency**:
```yaml
# When volumeFraction=true, ALL three required:
properties:
  porosity: 0.4
  density: 614.3        # Required
  capacity: 1500.0      # Required
```

---

## 🔬 Boundary Conditions Validation

### Flow BC Requirements

```yaml
boundaryCondition:
  left:
    flow:
      type: inlet              # One of: inlet|outlet|wall
      velocity: [0.01, 0.0]    # Required for inlet
      rho: 1.0                 # Required for inlet/outlet
```

**Required Fields by Type**:

| BC Type | Required Fields | Notes |
|---------|-----------------|-------|
| `inlet` | `velocity`, `rho` | Plus optional `velocityProfile` |
| `outlet` | `rho` | Velocity auto-computed from internal field |
| `wall` | None | No-slip condition applied |
| `symmetric` | None | Mirror symmetry |

**Common Errors**:
```yaml
# ❌ Missing velocity on inlet
left:
  flow:
    type: inlet
    # velocity missing → ERROR

# ❌ Wrong number of velocity components
right:
  flow:
    type: outlet
    velocity: [0.01]          # Needs 2 or 3 components

# ✅ Correct
bottom:
  flow:
    type: inlet
    velocity: [0.01, 0.0]     # 2 components for 2D
    rho: 1.0
```

### Thermal BC Consistency

```yaml
boundaryCondition:
  top:
    thermalFluid:
      type: fixedValue
      T: 300                  # Physical temperature in Kelvin

# Alternative BC types (temperature module):
thermalFluid:
  type: none                  # No thermal BC (adiabatic)
  type: periodic              # Periodic temperature
  type: zeroGradient          # Neumann BC (dT/dn = 0)
```

**Validation Logic**:
```python
if module.temperature:
    for each_face:
        if thermalFluid.type != 'none':
            if thermalFluid.type == 'fixedValue':
                assert thermalFluid.T exists           # Required
                assert thermalFluid.T >= 0             # Physical bound
```

**Typical Errors**:
```
ERROR: thermalFluid.T missing for fixedValue type
ERROR: T must be positive (K), got: -50
WARNING: T=0 K will cause normalization singularity
```

---

## 🧮 Parameter Range Validators

### Diffusion Coefficient Limits

For scalar transport (heat, species):

```yaml
thermalPropertiesFluid:
  conductivity: {type: constant, value: 0.026}  # W/m·K

# Or diffusivity form:
flowProperties:
  # Implicitly validated against omega clamping
  viscosity: {type: constant, value: 1.8e-5}
```

**Computed Omega Check**:
```python
# After loading:
omega = 1 / (3 * D_lu + 0.5)
if omega > OMEGA_MAX:
    raise ValueError(f"Diffusivity D={D:.6e} gives ω={omega:.4f} > max")
```

**Safe Ranges**:
| Parameter | Typical Range | Max Allowed |
|-----------|---------------|-------------|
| Kinematic viscosity ν | 1e-6 to 1e-3 m²/s | Limited by stability |
| Thermal conductivity k | 0.01 to 10 W/m·K | No hard limit |
| Species diffusivity D | 1e-5 to 1e-4 m²/s | Same as ν |

### Time Step Stability

```yaml
timeControl:
  DT: 5e-4                      # Time step (seconds)
  endTime: 240.0                # Total simulation time
```

**CFL Condition Check**:
```python
dt_cfl = dx / u_max / 3    # Rough CFL estimate
if DT > dt_cfl * 0.3:
    warning(f"DT={DT:.2e} may violate CFL condition (estimate: {dt_cfl:.2e})")
```

**Recommended Values**:
```yaml
# Conservative (safe):
DT: 1e-4                   # Smaller = more stable

# Aggressive (faster but riskier):
DT: 5e-4                   # Larger = fewer steps

# Very aggressive (only for simple flows):
DT: 1e-3                   # Risk of instability increases
```

---

## 🔧 Common Validation Failures & Fixes

### Failure: "Unknown key in section X"

```yaml
# ❌ ERROR
basic:
  unit: si                    # Typo: should be 'units' (plural)
  dims: 2                     # Unknown key: should be 'dimension'

# ✅ FIXED
basic:
  units: si
  dimension: 2
```

**Fix Strategy**:
1. Read exact error message for invalid key name
2. Check config template/examples for correct spelling
3. Verify indentation levels match expected structure

### Failure: "Required field missing in section Y"

```yaml
# ❌ ERROR: 'conductivity' missing in 'thermalPropertiesFluid'
thermalPropertiesFluid:
  capacity: {type: constant, value: 1005}
  # conductivity missing

# ✅ FIXED
thermalPropertiesFluid:
  conductivity: {type: constant, value: 0.026}
  capacity: {type: constant, value: 1005}
```

**Debug Tip**: Use verbose mode to see full list of missing fields:
```bash
lbm -c my_config.yaml --verbose 2>&1 | grep -A 20 "Missing required"
```

### Failure: "Parameter out of range: Z"

```yaml
# ❌ ERROR: emissivity must be in [0,1], got: 1.5
radiationProperties:
  emissivity: 1.5               # Invalid

# ✅ FIXED
radiationProperties:
  emissivity: 0.8               # Valid range [0,1]
```

**Common Bounds**:
| Field | Valid Range | Notes |
|-------|-------------|-------|
| emissivity | [0, 1] | Blackbody = 1, perfect reflector = 0 |
| porosity | (0, 1) | Can't be exactly 0 or 1 |
| temperature | > 0 | Absolute temperature in K |
| activation energy | > 0 | Physical constraint |

---

## 🔬 Advanced Validation Diagnostics

### Using Preflight Analysis

Before running simulation, check crash risks:

```bash
lbm -c my_config.yaml --preflight
```

**Output Includes**:
```
=== Preflight Analysis ===
Memory Usage Estimate: 1.2 GB (OK)
Stability Risks:
  - High Darcy resistance detected (coefDarcy=1e9)
    Recommendation: Verify this value matches experiment
  - Small cells near solid interface (DX=1e-4)
    Consider increasing to DX=5e-4 for efficiency
  
✅ Passed all checks, ready to run
```

### Verbose Mode Detailed Diagnostics

```bash
lbm -c my_config.yaml --verbose --check-config
```

Shows:
- Each validation rule executed
- Pass/fail status for each check
- Suggested fixes for failures

Example Output:
```
[VALIDATE] Checking basic.units... PASS
[VALIDATE] Checking flowProperties.eos... PASS
[VALIDATE] Checking module.temperature dependencies...
  ✓ thermalPropertiesFluid.conductivity present
  ✗ thermalPropertiesFluid.capacity MISSING
[VALIDATE] Result: FAIL (1 critical error)
```

---

## 📝 Best Practices for Validation

### 1. Always Validate Before Running

```bash
# Quick validation (just check config)
lbm -c my_config.yaml --check-config

# Full validation + preflight
lbm -c my_config.yaml --preflight --verify
```

### 2. Keep Config Templates Organized

Validated configs live under `configs/`; name them `[physics]_[geometry]_[dimension].yaml`
so the physics, geometry and dimension are readable from the filename alone. One-off
working copies stay in the gitignored `configs/my_case.yaml`.

### 3. Use Template Generator First

Generate base config, then customize:

```bash
# Generate base template
lbm --template jet_2d_slot -o my_case.yaml

# Edit carefully (keep structure intact)
# ... edits here ...

# Validate before running
lbm -c my_case.yaml --check-config
```

### 4. Document Your Choices

Add comments explaining non-standard values:

```yaml
# My case: fast pyrolysis at high temp
basic:
  dimension: 2

flowProperties:
  # Increased diffusion for faster results (research trade-off)
  viscosity: {type: constant, value: 5e-5}  # Not typical, see notes

# See: docs/dev/validation_guide.md#parameter-tuning
```

---

## 🆘 Troubleshooting Checklist

If validation fails repeatedly:

### Step 1: Check for Typos
- `basic.units` vs `basic.unit`
- `dimension` vs `dimensions`
- `thermalFluid` vs `thermalfluid`

### Step 2: Verify Module Flag Activation
```yaml
# If using radiation, you need BOTH:
module:
  temperature: true    # Must be enabled
  radiation: true      # THEN enable radiation
```

### Step 3: Match Geometry to Domain
```yaml
# Zone coordinates relative to domain origin:
geometry:
  zones:
    - center: [0.5, 0.5, 0.0]   # Within [0, Lx] x [0, Ly] x [0, Lz]
```

### Step 4: Validate Units Consistency
```yaml
# With units: si, all lengths in meters
spaceControl:
  geometry: [0.1, 0.1]    # 10 cm × 10 cm
  DX: 5e-4                # 0.5 mm cells

# With units: lattice, all dimensionless
basic:
  units: lattice
spaceControl:
  geometry: [200, 200]    # 200 grid cells
  DX: 1                   # Cell size = 1 LU
```

### Step 5: Consult Examples

Check `/scripts/templates.py` for working examples:
```python
from scripts.templates import render_template
yaml_str = render_template("jet_2d_slot")
print(yaml_str)  # View generated valid config
```

---

## 📚 Related Documentation

- [YAML Best Practices](../config/YAML_best_practices.md) - Configuration syntax
- [Units Guide](units_guide.md) - Unit conversion rules
- [Velocity Profile Guide](../config/velocity_profile.md) - Boundary conditions
- [Template Generation](internal doc (unpublished)) - Auto-generate configs

---

## 🔧 Programmatic Validation

For advanced users who want custom validation logic:

```python
from LBM.config._config_validator import validate_config

def load_and_validate(config_path):
    """Load and validate config programmatically."""
    
    # Load YAML
    config = yaml.safe_load(open(config_path))
    
    # Validate
    errors, warnings = validate_config(config)
    
    # Report
    if errors:
        print("VALIDATION ERRORS:")
        for err in errors:
            print(f"  ✗ {err}")
    
    if warnings:
        print("\nWARNINGS:")
        for warn in warnings[:10]:  # Limit output
            print(f"  ⚠ {warn}")
    
    return len(errors) == 0 and len(warnings) < 5
```

---

**References**:
- Validation implementation: [`_validate_config`](../../src/LBM/config/_config_validator.py)
- Module flags: [`app.py::load_module_flags`](../../src/LBM/app.py#1148)
- CLI help for validation: `lbm --help-check-config`
