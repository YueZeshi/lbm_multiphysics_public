# Multiphysics Coupling Guide

**Status:** ✅ Complete  
**Last Updated:**  
**Version:** v.2

---

## 📖 Overview

This guide covers **multi-physics coupling** in LBM simulations - how to combine thermal, chemical, porous media, and other physical models into a single simulation.

### Available Physics Models

| Model | Module Flag | Key Config Keys | Documentation |
|-------|-------------|-----------------|---------------|
| Thermal (Heat transfer) | `module.temperature` | `thermalPropertiesFluid`, `thermalPropertiesSolid` | [`units_guide.md`](../dev/units_guide.md) |
| Chemistry (Pyrolysis) | `module.chemistry` | `chemicalProperties`, `reactions` | N/A |
| Porous Media | `geometry.volumeFraction` | `porousMedia`, `darcyUdf` | N/A |
| Radiation | `module.radiation` | `radiationProperties` | [`template_generation.md`](internal doc (unpublished)) |

### Common Coupled Scenarios

1. **Thermal + Porous** - Heat transfer in porous media (common in biomass pyrolysis)
2. **Chemistry + Porous** - Pyrolysis with Darcy flow resistance
3. **Thermal + Chemistry + Porous** - Full combustion/pyrolysis simulation
4. **All Four** - Advanced multiphysics applications

---

## 🔧 Enabling Multiple Physics Modules

### Basic Configuration Pattern

```yaml
basic:
  units: si
  dimension: 2   # or 3, axisym enabled separately

# Enable physics modules
module:
  temperature: true      # Heat transfer ON
  chemistry: true        # Chemical reactions ON
  radiation: true        # Radiation heat transfer ON
  porosityEvolution: true  # Pore structure evolution (optional)

# Each module requires its own properties section
```

### Critical Dependencies

Modules have dependencies that must be declared in the correct order:

1. **Temperature module** → Requires `flowProperties.viscosity` to work properly
2. **Chemistry module** → Works independently, but benefits from temperature coupling
3. **Radiation module** → Requires temperature field (cannot work without `module.temperature`)
4. **Porous media** → Independent but couples with all others via flow resistance

---

## 🌡️ Thermal + Porous Media Coupling

### Essential Setup

```yaml
# Enable both modules
module:
  temperature: true
  # No porosityEvolution flag - always active if volumeFraction zones defined

# Geometry with porosity zones
geometry:
  zones:
    - name: solid_oxide
      type: box
      center: [0.5, 0.5, 0.0]
      size: [1.0, 1.0, 0.1]
      volumeFraction: true      # ← Critical for porous modeling
      properties:
        porosity: 0.4           # Empty space fraction
        density: 2500.0         # Solid matrix density (kg/m³)
        capacity: 800.0         # Specific heat (J/kg·K)

# Flow properties with porous resistance
flowProperties:
  viscosity: {type: constant, value: 1.8e-5}

  # Porous media parameters
  porousMedia:
    model: spherical          # Or ergun or darcyHigh
    coefDarcy: 1.0e9          # Darcy coefficient (1/m²)

# Thermal properties for fluid AND solid phases
thermalPropertiesFluid:
  conductivity: {type: constant, value: 0.026}
  capacity: {type: constant, value: 1005}

thermalPropertiesSolid:
  conductivity: {type: constant, value: 1.5}
  capacity: {type: constant, value: 800}

# Gas-solid heat exchange
exchangeCoef: 100.0         # Heat transfer coefficient (W/m²·K)
exchangeSurface: 500.0      # Interfacial area per volume (1/m)
```

### Key Concepts

#### Coupling Mechanism
The gas-solid heat exchange is modeled as:
```
dT_f/dt = h·a/(ρ_f·c_f) · (T_s - T_f)
dT_s/dt = h·a/(ρ_s·c_s) · (T_f - T_s)
```

Where:
- `h = exchangeCoef` (W/m²·K)
- `a = exchangeSurface` (1/m)
- `ρ_f, c_f` are fluid density/capacity
- `ρ_s, c_s` are solid density/capacity

#### Important Notes
1. **Porosity must be defined via `volumeFraction` zones** - no separate `porosityField` key exists
2. **Exchange surface calculation** depends on geometry resolution and solid/solid interface
3. **Effective transport properties** are computed as weighted averages based on porosity

---

## ⚗️ Chemistry + Porous Media Coupling

### Reaction-Dominated Pyrolysis

```yaml
module:
  chemistry: true
  
# Define pyrolysis reaction
chemicalProperties:
  reactions:
    - Wood => 0.53 Tar + 0.38 Gas + 0.09 Char
      A: 1e10              # Pre-exponential factor (1/s)
      Ea: 150000           # Activation energy (J/mol)
      b: 0                 # Pressure dependence exponent
      unit: mole-based     # Critical: specifies energy units

  species:
    Wood:
      is_solid: true       # Fixed species (doesn't diffuse)
      molar_mass: 100.0    # kg/kmol
      fixed: true
    
    Char:
      is_solid: true
      molar_mass: 72.0
      fixed: true
    
    Tar:
      molar_mass: 100.0
    
    Gas:
      molar_mass: 30.0

# Porous media with evolving porosity (for biomass conversion)
geometry:
  zones:
    - name: biomass_bed
      type: box
      center: [0.5, 0.5, 0.05]
      size: [1.0, 1.0, 0.1]
      volumeFraction: true
      properties:
        porosity: 0.6
        density: 614.3
        capacity: 1500.0

# Evolution of porosity during pyrolysis (optional)
solid:
  particle:
    porosityEvolution: true     # Enable pore structure changes
    darcyUdf: "1/((1-X)/2.5e6 + X/1.25e4)"  # Permeability as function of conversion
```

### Coupling Effects

1. **Mass generation**: Pyrolysis releases gases that increase local pressure
2. **Property evolution**: As wood converts to char/gas, porosity increases
3. **Flow resistance**: Increased porosity decreases Darcy resistance
4. **Concentration gradients**: Generated species create diffusion driving forces

### Best Practices

```yaml
# ALWAYS declare all reactive species explicitly
chemicalProperties:
  species:
    Wood:     # Fixed (solid)
      is_solid: true
    
    Char:     # Fixed (solid)
      is_solid: true
    
    Tar:      # Mobile (diffuses)
      molar_mass: 100.0
    
    Gas:      # Mobile (diffuses)
      molar_mass: 30.0

# Use realistic activation energies
# Pyrolysis: typically 100-200 kJ/mol
# Combustion: typically 50-150 kJ/mol

# For accurate results, use experimental kinetics when available
A: 1e10    # From thermogravimetric analysis
Ea: 150000 # From Arrhenius fit of TG data
```

---

## 🌡️⚗️ Thermal + Chemistry + Porous (Full Pyrolysis)

### Complete Configuration Example

```yaml
basic:
  units: si
  dimension: 2
  arch: cpu

module:
  temperature: true
  chemistry: true

spaceControl:
  geometry: [0.1, 0.1]
  DX: 1e-3

timeControl:
  DT: 1e-4
  endTime: 240.0

flowProperties:
  eos: incompressible
  viscosity: {type: constant, value: 1.8e-5}

initialCondition:
  flow:
    rho: 1.0
    velocity: [0.0, 0.0]

boundaryCondition:
  bottom:
    flow: {type: inlet, velocity: [0.01, 0.0], rho: 1.0}
    thermalFluid: {type: fixedValue, T: 688}
    chemical: {type: inlet, species: {N2: 1.0}}
  
  top/right/left:
    flow: {type: outlet, rho: 1.0}
    thermalFluid: {type: fixedValue, T: 688}
    chemical: {type: zeroGradient}

geometry:
  zones:
    - name: wood_sample
      type: box
      center: [0.5, 0.5, 0.05]
      size: [0.05, 0.05, 0.1]
      volumeFraction: true
      properties:
        porosity: 0.4
        density: 614.3
        capacity: 1500.0
        initialTemp: 300

chemicalProperties:
  reactions:
    - Wood => 0.65 Char + 0.35 Syngas
      A: 1e10
      Ea: 1.4e5
      unit: mole-based

  species:
    Wood:
      is_solid: true
      molar_mass: 100.0
      fixed: true
    
    Char:
      is_solid: true
      molar_mass: 72.0
      fixed: true
    
    Syngas:
      molar_mass: 30.0
    
    N2:
      molar_mass: 28.0

outputControl:
  vtk: {interval: 10.0, path: runs/vtk_pyrolysis, clear: true}
  log: {interval: 1000}
```

### Validation Checklist

Before running full multiphysics simulation:

1. ✅ **Single physics test**: Run each module separately first
2. ✅ **Check time scale**: Ensure `DT` is appropriate for each process
3. ✅ **Validate boundary conditions**: Match physical setup
4. ✅ **Verify material properties**: Check against experimental values
5. ✅ **Monitor convergence**: Watch for NaNs/divergence early in simulation

---

## ⚠️ Common Issues & Solutions

### Issue: Temperature field diverges near solid phase

**Symptoms**: `NaN` appears in temperature field within first 10 steps

**Causes**:
1. Insufficient spatial resolution near solid-fluid interface
2. Unrealistic `exchangeCoef` value (too large/small)
3. Large `DT` relative to thermal diffusion time scale

**Solutions**:
```yaml
# Increase spatial resolution
spaceControl:
  DX: 5e-4        # Instead of 1e-3

# Reduce time step
timeControl:
  DT: 5e-5        # Instead of 1e-4

# Verify exchange parameters
exchangeCoef: 50.0       # Reasonable range: 10-500
exchangeSurface: 200.0   # Typically 100-1000 for packed beds
```

### Issue: Chemical reactions don't proceed

**Symptoms**: No mass loss observed despite high temperature

**Causes**:
1. Incorrect `A` or `Ea` values (too high/low)
2. Missing species declaration
3. Wrong `unit` specification (`mole-based` vs `mass-based`)

**Solutions**:
```yaml
# Verify kinetics parameters are realistic
chemicalProperties:
  reactions:
    - Wood => ...
      A: 1e10      # Typical: 1e8 to 1e12
      Ea: 150000   # Typical: 100-200 kJ/mol

# Ensure all species listed under chemicalProperties.species
chemicalProperties:
  species:
    Wood:    # Required
    Char:    # Required
    Products: # Required

# Always specify unit explicitly
      unit: mole-based  # Don't rely on defaults
```

### Issue: Porous resistance causes unrealistic pressure buildup

**Symptoms**: Density explodes to `1e10+` within few steps

**Causes**:
1. `coefDarcy` too large
2. `porosity` too small
3. Inlet velocity too high for given Darcy resistance

**Solutions**:
```yaml
# Scale Darcy coefficient appropriately
flowProperties:
  porousMedia:
    coefDarcy: 1.0e6     # Adjust down if needed (typically 1e5-1e9)

# Ensure porosity is realistic
geometry:
  zones:
    - properties:
        porosity: 0.4      # Should be > 0.1 for most porous media

# Reduce inlet velocity for high-resistance cases
boundaryCondition:
  bottom:
    flow: 
      velocity: [0.001, 0.0]  # Instead of [0.01, 0.0]
```

---

## 📊 Parameter Ranges for Common Applications

### Biomass Pyrolysis
```yaml
thermalPropertiesSolid:
  conductivity: 0.2-0.3        # W/m·K (wood)
  capacity: 1500-2000          # J/kg·K (wood)

chemicalProperties:
  A: 1e10                      # s⁻¹
  Ea: 1.4-1.6e5               # J/mol

geometry:
  porosity: 0.4-0.6            # Initial bed porosity
```

### Fluidized Bed Reactor
```yaml
flowProperties:
  porousMedia:
    model: spherical
    coefDarcy: 1.0e8           # High permeability
    coefForchheimer: 100.0     # Forchheimer coefficient

thermalPropertiesFluid:
  conductivity: 0.026          # Air at room temp
  capacity: 1005               # J/kg·K
```

### Combustion Furnace
```yaml
module:
  temperature: true
  radiation: true

chemicalProperties:
  reactions:
    - Fuel + O2 => CO2 + H2O
      A: 1e12
      Ea: 1.0e5
      unit: mole-based

radiationProperties:
  absorptionLayerThickness: 0.01  # m
  emissivity: 0.8                 # Wall emissivity
```

---

## 🔍 Diagnostic Tips

### Monitor These Quantities During Runs

```python
# In your post-processing or probe script:
def monitor_physics(lb):
    """Check if multiphysics coupling is working correctly."""
    
    # 1. Energy conservation check
    total_heat = lb.TF.get_total_energy + lb.TS.get_total_energy
    print(f"Total enthalpy: {total_heat:.4f}")
    
    # 2. Mass conservation check
    total_mass = lb.flow.get_total_mass
    print(f"Total mass: {total_mass:.4f}")
    
    # 3. Reaction progress
    if lb.chemistry.reactions.active:
        conversion = lb.chemistry.calculate_conversion
        print(f"Wood conversion: {conversion*100:.1f}%")
    
    # 4. Porosity change (if evolution enabled)
    if lb.geometry.poro_evo_enabled:
        avg_porosity = lb.geometry.compute_average_porosity
        print(f"Avg porosity: {avg_porosity:.3f}")
```

### Warning Signs to Watch For

| Symptom | Likely Cause | Action |
|---------|--------------|--------|
| `NaN` in T field | Time step too large | Reduce `DT` |
| Mass not conserved | Missing species declarations | Add all species |
| Temperature doesn't rise | Exchange coefficients wrong | Verify `exchangeCoef/Surface` |
| Flow stops | Darcy resistance too high | Lower `coefDarcy` |
| Reaction doesn't start | Activation energy too high | Lower `Ea` |
| Unphysical oscillations | Coupling terms unstable | Reduce `DT`, refine mesh |

---

## 📚 Further Reading

### Related Documentation
- [Velocity Profile Guide](velocity_profile.md) - For proper inlet conditions
- [YAML Best Practices](YAML_best_practices.md) - Configuration syntax rules
- [Units Guide](../dev/units_guide.md) - Unit conversions and scaling
- [Template Generation](internal doc (unpublished)) - Auto-generate configs

### Research Papers
- Guo et al., "Lattice Boltzmann method for multiphysics", *IJHMT* (2010)
- Liu et al., "Porous media LBM with chemical reactions", *Computers & Fluids* (2014)
- Park et al., "Pyrolysis simulation using porousGasificationFoam", *Combustion Theory* (2022)

---

**References:**
- Module flags documented in [`app.py::load_module_flags`](../../src/LBM/app.py#1148)
- Validation rules in [`_validate_config`](../../src/LBM/config/_config_validator.py)
- Examples in [`scripts/templates.py`](../../scripts/templates.py)
