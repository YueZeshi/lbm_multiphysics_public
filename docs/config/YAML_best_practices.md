# YAML Configuration Best Practices

## Overview

This document provides comprehensive guidelines for creating and maintaining LBM simulation configurations. These practices ensure:

- **Reproducibility**: Configurations can be reliably regenerated and verified
- **Maintainability**: Clear structure and documentation enable easy updates
- **Machine-readability**: Structured format aids automated understanding and generation
- **Portability**: Platform-independent paths and units enhance cross-system compatibility

---

## 1. Configuration Structure

### Recommended Layout

```yaml
# ============================================
# SIMULATION CONFIGURATION
# ============================================

basic:
  dimension: 2 or 3 or "axial"
  # ax has exactly ONE flow format (strict transformed Guo2009) and ONE scalar
  # closure (per-link exchange), so there is no format/mode key.
  arch: "cpu" | "gpu" | "cuda" | "vulkan"
  
geometry:
  nx: <int>
  ny: <int>
  nz: <int> (for 3D only)
  DX: <float>  # Physical grid spacing in meters
  DT: <float>  # Time step in seconds
  
timeControl:
  endTime: <float>  # Total simulation time in physical seconds
  
LBM:
  viscosity: <float>  # m²/s
  
initialCondition:
  flow:
    type: "uniform" | "parabolic" | ...
    velocity: [u, v, w]
  
  solid:
    type: "uniform" | "cylinder" | "sphere" | ...
    center: [x, y, z]
    radius: <float>
    
boundaryCondition:
  left/right/up/down/forward/back:
    flow:
      type: "inlet" | "outlet" | "wall" | ...
      velocity: [u, v, w]
    
outputControl:
  checkpoint:
    enabled: true
    interval: <steps>
    path: "./output/checkpoints"
    
  vtk:
    enabled: true
    interval: <steps>
    path: "./output/vtk"
    
  sampling:
    enabled: false
    path: "./output/sampling"
```

---

## 2. Path Management

### Absolute vs Relative Paths

**ALWAYS USE RELATIVE PATHS:**

❌ **WRONG - Absolute path:**
```yaml
outputControl:
  vtk:
    path: "/home/user/project/output/vtk"
```

✅ **CORRECT - Relative path:**
```yaml
outputControl:
  vtk:
    path: "./output/vtk"
```

### Cross-Platform Considerations

When using `./` prefix:
- Works on all platforms (Windows/Linux/Mac)
- Relative to project root directory
- Independent of working directory where CLI is executed

**Best Practice:** Organize output directories by simulation type:
```bash
output/
├── checkpoints/
│   ├── case1/
│   └── case2/
├── vtk/
│   ├── case1/
│   └── case2/
└── sampling/
    └── case1.csv
```

---

## 3. Units and Scaling

### Declaration Convention

All configurations must declare their unit system:

```yaml
basic:
  units: "si"  # OR "lattice"
```

### SI Unit Conversions

Physical quantities automatically converted to lattice units:

| Physical Quantity | Formula | Example |
|------------------|---------|---------|
| Velocity | `u_lu = u_si × (dt/dx)` | 0.01 m/s → 0.01 LU |
| Viscosity | `ν_lu = ν_si × (dt/dx²)` | 1e-6 m²/s → 1 LU |
| Density | `ρ_lu = ρ_si / ρ_ref` | 1000 kg/m³ → 1 LU |
| Temperature | `T_lu = (T_si - T_ref) / T_scale` | 300K → 0 LU |

**Example Configuration with Correct Scaling:**

```yaml
basic:
  units: "si"  # Critical declaration!
  dimension: 2
  
geometry:
  NX: 100
  NY: 50
  DX: 1e-3  # 1 mm grid spacing
  DT: 1e-4  # 0.1 ms time step

LBM:
  viscosity: 1e-6  # water-like in m²/s
  
initialCondition:
  flow:
    velocity: [0.01, 0]  # 0.01 m/s
```

---

## 4. Common Patterns

### Pattern 1: Poiseuille Flow Channel

```yaml
basic:
  units: "si"
  dimension: 2
  
geometry:
  NX: 200
  NY: 100
  DX: 1e-4
  DT: 1e-5

initialCondition:
  flow:
    type: "parabolic"
    velocity: [0.02, 0]
    
boundaryCondition:
  left:
    flow: {type: inlet, velocity: [0.02, 0]}
    thermalFluid: {type: zeroGradient}
  right:
    flow: {type: outlet}
    thermalFluid: {type: zeroGradient}
  up:
    flow: {type: wall}
    thermalFluid: {type: fixedValue, value: 300}
  down:
    flow: {type: wall}
    thermalFluid: {type: fixedValue, value: 300}
```

### Pattern 2: Cylinder Wake

```yaml
basic:
  units: "si"
  dimension: 2
  
geometry:
  NX: 400
  NY: 200
  DX: 2e-4
  DT: 1e-5

initialCondition:
  solid:
    type: cylinder
    axis: [0, 0, 1]
    center: [0.1, 0.1, 0]  # Position in meters
    radius: 0.02
    porosity: 0
    
boundaryCondition:
  left:
    flow: {type: inlet, velocity: [0.03, 0]}
  right:
    flow: {type: outlet}
  up:
    flow: {type: symmetric}
  down:
    flow: {type: symmetric}
```

---

## 5. Template System Usage

### Generating Configurations

Use Python API for systematic config generation:

```python
from LBM.config._case_factory import build_case, write_case

# Build standard Poiseuille config
config = build_case(
    dim=2,
    nx=200,
    ny=100,
    dx=1e-4,
    dt=1e-5,
    viscosity=1e-6,
    temperature=False)

# Customize boundaries
config['boundaryCondition']['left'] = {
    'flow': {'type': 'inlet', 'velocity': [0.02, 0]},
    'thermalFluid': {'type': 'zeroGradient'}
}

# Save
write_case(config, "configs/my_case.yaml")
```

### Using Templates

```bash
# List available templates
python scripts/templates.py --list

# Generate specific template
python scripts/templates.py jet_2d_slot my_jet.yaml

# With parameters
python scripts/templates.py \
    jet_2d_slot \
    my_jet.yaml \
    slot_width=3mm \
    channel_height=20mm
```

---

## 6. Validation Checklist

Before running simulations, verify:

- ✅ `basic.units` declared as either `"si"` or `"lattice"`
- ✅ Grid resolution sufficient for Reynolds number target
- ✅ Boundary conditions consistent (no contradictory BCs)
- ✅ Output paths are relative (start with `./`)
- ✅ Initial conditions compatible with boundary conditions
- ✅ Physical parameters within stability limits
  - Mach number < 0.3 (weakly compressible constraint)
  - Courant number appropriate for explicit scheme

---

## 7. Advanced Features

### Velocity Profiles

Non-uniform inlet profiles enable realistic setups:

```yaml
boundaryCondition:
  left:
    flow:
      type: inlet
      velocityProfile:
        type: parabolic  # Built-in profiles
      
      # Or discrete array (custom profile)
        values: [0.0, 0.1, 0.3, 0.5, 0.3, 0.1, 0.0]
        
      # Window profile (jet-like)
      profile: window
        center: 0.5
        width: 0.2
        edge: 0.0
```

### Thermal Coupling

Multi-physics configurations:

```yaml
module:
  temperature: true
  
boundaryCondition:
  walls:
    thermalFluid: {type: fixedValue, value: 310}
    thermalSolid: {type: none}  # Air-solid interface

initialCondition:
  TF: {type: uniform, value: 300}  # Fluid temp (K)
  TS: {type: uniform, value: 300}  # Solid temp (K)
```

### Porous Media

Darcy flow through porous regions:

```yaml
initialCondition:
  solid:
    type: cylinder
    porosity: 0.4  # Porosity fraction
    perm: 1e-10  # Permeability (m²)

LBM:
  viscosity: 1e-6
    
porousMedia:
  model: spherical  # Ergun formula
  particleRadius: 0.001
  surfaceArea: 100  # m²/m³
```

---

## 8. Debugging Tips

### When Simulation Fails

Common issues and solutions:

1. **NaN Values Appear Early**
   - Check: Ma > 0.3? → Reduce velocity or increase sound speed
   - Check: Courant number too high? → Decrease time step
   
2. **Mass Not Conserved**
   - Check: Periodic BCs match properly
   - Check: Outlet BC allows proper outflow
   - Verify: No mass sources/sinks without corresponding sinks
   
3. **Slow Convergence**
   - Check: Initial conditions too far from expected solution
   - Try: Start with coarser mesh, then refine
   - Use: Steady state detection if applicable

### Useful Diagnostic Commands

```bash
# Validate configuration syntax
uv run python -m cli -c config.yaml --check-config

# Run with verbose output
uv run python -m cli -c config.yaml --verbose

# Test with limited steps
uv run python -m cli -c config.yaml --steps 100 --verify
```

---

## 9. Version Control Strategy

### Repository Organization

Recommended directory structure (one file per case, grouped by study when a
family shares a base):

```
configs/
├── <case>.yaml           # Top-level: self-contained runnable cases
├── studies/
│   └── <study>/          # Variations of one base, e.g. a parameter sweep
│       └── <leg>.yaml
└── my_case.yaml          # Scratch file (gitignored, never referenced as a case)
```

Placeholders only: never hard-code a specific case filename into prose or into a
reusable snippet — a snippet must stand on its own.

### Git Best Practices

- Commit configs when they produce stable results
- Update config comments with key changes
- Tag significant milestone configurations
- Archive broken configs rather than deleting

---

## 10. Template Generator Examples

### Example 1: Parametric Study Setup

```python
def generate_parametric_study(base_config, param_name, param_values):
    """Generate multiple configs varying single parameter."""
    
    configs = []
    
    for i, value in enumerate(param_values):
        modified_cfg = base_config.copy
        
        # Modify specific parameter
        if param_name == "reynolds":
            new_velocity = value * base_config['LBM']['viscosity'] / base_config['geometry']['nx']
            modified_cfg['initialCondition']['flow']['velocity'] = [new_velocity, 0]
            
        configs.append(modified_cfg)
        
    return configs

# Usage
params = [100, 200, 500, 1000]  # Re numbers
configs = generate_parametric_study(
    base_config, 
    "reynolds", 
    params)

# Save each config
for i, cfg in enumerate(configs):
    filename = f"study_re_{params[i]}.yaml"
    write_case(cfg, filename)
```

---

## Resources

- [`velocity_profile.md`](./velocity_profile.md) - Detailed velocity profile specifications
- [`units_guide.md`](../dev/units_guide.md) - Comprehensive unit conversion guide
- [`scripts/templates.py`](../../scripts/templates.py) - Template generator source
- [`LBM/config/_case_factory.py`](../../src/LBM/config/_case_factory.py) - Config builder API

---

