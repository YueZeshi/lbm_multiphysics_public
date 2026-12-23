# CLI Help Enhancement — 分层导航与 机器可读设计

## 📖 设计原则

1. **Help 即文档**：每个选项的 `help` 文本应该是自包含的最小示例
2. **错误指向文档**：ValidationError 消息包含 `[doc:link]` 引用
3. **Docstring 结构化**：使用 Epytext/ReST 格式，工具可解析
4. **模板生成器**：`--template <case-type>` 自动生成配置骨架

---

## 🔧 Step 1: 增强 main CLI 的 Help

### 当前 vs 改进

**当前（不够友好）**：
```bash
$ lbm --config jet.yaml -v
--config, -c CONFIG    Simulation config file path...
```

**改进后（带上下文和示例）**：
```python
@click.option('--config', '-c', default='config.yaml',
              help="""
Simulation config file (.yaml/.yml/.json).

Quick start:
  • Template generator: lbm --template jet_2d_slot
  • Validate first:     lbm -c config.yaml --check-config
  • Convert JSON→YAML:  lbm -c case.json --emit-yaml case_human.yaml

See also:
  • velocityProfile docs:   docs/config/velocity_profile.md
  • SI units guide:         docs/dev/units_guide.md
  • Example configs:        configs/
""")
```

---

## 🧩 Step 2: 新增 `--template` 子命令

创建 `templates.py` 模块：

```python
"""Template generator for common simulation cases."""

TEMPLATES = {
    "jet_2d_slot": {
        "description": "2D line jet through narrow slot (no concrete plates)",
        "features": ["velocityProfile: window", "incompressible", "steady"],
        "path_template": "configs/jet_2d_line_Xmm_slot_Ymm_chan_window.yaml",
        "params": {"slot_width_mm": "2", "channel_height_mm": "15"},
    },
    "jet_ax_circular": {
        "description": "Axisymmetric circular pipe inlet",
        "features": ["velocityProfile: parabolic", "axisym=true", "pipe_form"],
        "path_template": "configs/jet_ax_circular_inlet.yaml",
        "params": {"radius_mm": "15", "length_mm": "150"},
    },
    "porous_bed_3d": {
        "description": "3D porous bed thermal simulation",
        "features": ["porosityEvolution", "solidK_species", "thermalPressure"],
        "path_template": "configs/3d_porous_bed.yaml",
    },
    # ... more templates
}

def list_templates:
    """List all available templates with descriptions."""
    for name, info in TEMPLATES.items:
        print(f"{name}: {info['description']}")
        if 'features' in info:
            print(f"  Features: {', '.join(info['features'])}")

def generate_template(name, params=None):
    """Generate a template YAML file from predefined skeleton."""
    import click
    
    if name not in TEMPLATES:
        raise click.ClickException(
            f"Unknown template '{name}'. Available: {list(TEMPLATES.keys)}")
    
    template = TEMPLATES[name]
    # Use Jinja2 or simple string formatting
    config = render_template(template, params or {})
    
    output_path = template.get("output_path")
    click.echo(f"Generated: {output_path}")
    click.echo("✓ Validate with: lbm -k")
    click.echo("✓ Run with: lbm -c")
```

---

## 📝 Step 3: 增强错误信息 + 文档链接

### ValidationError 规范格式

```python
# ✅ 好的错误信息（带文档链接）
errors.append(
    f"boundaryCondition.{face}.flow.velocityProfile: unknown built-in {spec!r}\n"
    f"  → See: docs/config/velocity_profile.md#supported-profile-types\n"
    f"  → Expected: {', '.join(BUILTIN_PROFILES)}")

# ❌ 坏的错误信息
errors.append(f"unknown built-in {spec!r}")
```

### ConfigLoader 增强日志

```python
logger.info(f"""
Loading config: {config_file}
Units: {units} ({units} → lattice conversion will be applied)
Solver: {solver_type} ({arch})

⚠️  Note on velocityProfile:
    If using non-uniform inlet, remember:
    - mass flux is normalized (parabolic default)
    - must be type=inlet only
    - check documentation for anchor conventions (node vs cell-centered)

Run with --verbose for detailed loading trace.
""")
```

---

## 🎯 Step 4: Docstring 规范化

### Module docstring（机器可读结构）

```python
# src/LBM/config/_velocity_profile.py

"""velocityProfile — 非均匀入口边界参数化生成器.

OVERVIEW
--------
This module compiles ``velocityProfile`` YAML specs into dimensionless
multiplier fields ``m(cell)`` that scale the declared face velocity:

    v_bc(cell) = m(cell) × velocity

Key features:
    • Built-in profiles: parabolic, uniform, window
    • Automatic normalization: mean(m) == 1 for parabolic
    • Cross-solver support: LBM2D (channel), LBM_ax (pipe), LBM3D
    • Discrete array fallback: explicit list spec supported

PARSER API
----------
Main entry point: parse_profile_multipliers(spec, tangent_shape, kind)

Parameters:
    spec : str | float | dict | list
        The YAML value: built-in name, number, window mapping, or array.
    tangent_shape : tuple[int]
        Shape of the face's tangential grid (e.g., (ny,) or (nr,)).
    kind : str
        "channel" for Cartesian faces, "pipe" for axisymmetric radii.

Returns:
    np.ndarray of shape ``tangent_shape`` (float64 multiplier field).

VALIDATION API
--------------
validate_profile_spec(spec) → list[str]

Form-only validation for --check-config mode (no grid shape known yet).
Returns empty list if spec form is valid; errors otherwise.

EXAMPLES
--------
# Parabolic (channel form)
parse_profile_multipliers("parabolic", (30,))  # 30 cells, mean-normalized

# Window (top-hat)
parse_profile_multipliers({"type": "window", "center": 0.5, "width": 0.1}, (30,))

# Explicit array
parse_profile_multipliers([1.0]*10 + [0.0]*20, (30,))

NOTES
-----
Anchor conventions:
    - channel: zeros anchored on end nodes t=j/(n-1)
    - pipe: center-based t=(i+0.5)/n = r_i/R

See Also
--------
docs/config/velocity_profile.md — User guide with templates
tests/misc/test_velocity_profile.py — Comprehensive unit tests
"""
```

---

## 🧪 Step 5: Test-driven Template Generation

```python
# scripts/generate_templates.py

import click
from jinja2 import Environment, FileSystemLoader

env = Environment(loader=FileSystemLoader("templates/"))

TEMPLATES = {
    "basic_jet_2d": {
        "file": "jet_2d_basic.yaml",
        "description": "Minimal 2D channel with uniform inlet",
        "blocks": {
            "basic": basic_block,
            "space_control": channel_geometry_block,
            "flow_properties": incompressible_block,
            "boundary_condition": jet_bc_block,
        }
    },
    "advanced_jet_2d_window": {
        "file": "jet_2d_window.yaml",
        "description": "2D slot jet with velocityProfile: window",
        "blocks": {
            "basic": basic_block,
            "velocity_profile_intro": "See docs/config/velocity_profile.md for syntax",
            "boundary_condition": slot_inlet_bc_block,
        }
    },
    # Add more templates...
}

@click.command
@click.option('--template', '-t', required=True, type=click.Choice(list(TEMPLATES)))
@click.option('--output', '-o', default=lambda: f"configs/{TEMPLATES[args.template]['file']}")
def generate(args):
    """Generate a configuration template from predefined skeleton."""
    template_info = TEMPLATES[args.template]
    config_yaml = render_template_from_blocks(template_info)
    
    Path(output).write_text(config_yaml)
    click.echo(f"✓ Generated: {output}")
    click.echo(f"\nTo validate:")
    click.echo(f"  lbm -c {output} --check-config")
    click.echo(f"\nTo run:")
    click.echo(f"  lbm -c {output}")
```

---

## 📊 Step 6: Help Tree Documentation Structure

Create a **help tree** markdown file that maps all commands:

```markdown
# LBM CLI Help Tree

## Main Command: `lbm`

```bash
lbm [--config FILE] [--option VALUE]...
```

### Core Options

| Flag | Description | Docs Link |
|------|-------------|-----------|
| `--config, -c` | Input config file | [`docs/config/velocity_profile.md`](../config/velocity_profile.md) |
| `--check-config, -k` | Validate only | [`docs/dev/validation_guide.md`](../dev/validation_guide.md) |
| `--verify` | Lightweight diagnostics | [`docs/dev/running_the_solver.md`](../dev/running_the_solver.md) |
| `--template, -t` | Generate skeleton | This file (#templates-section) |
| `--emit-yaml, --emit-json` | Format conversion | [`internal doc (unpublished)`](internal doc (unpublished)) |

### Template Examples

#### 1. Basic Jet (No Profile)

```bash
lbm --template basic_jet_2d -o jet_simple.yaml
lbm -c jet_simple.yaml --check-config
```

#### 2. Slot Jet with Profile

```bash
lbm --template advanced_jet_2d_window -o jet_slot.yaml
lbm -c jet_slot.yaml --check-config
```

#### 3. Axisymmetric Circular Pipe

```bash
lbm --template jet_ax_circular -o jet_ax.yaml
lbm -c jet_ax.yaml --check-config
```

### Error Message Guide

When you see an error like:

```
ERROR: boundaryCondition.left.flow.velocityProfile requires type=inlet (got wall)
```

It means:
1. You're using `velocityProfile` on a non-inlet face
2. See: [`docs/config/velocity_profile.md#error-handling`](docs/config/velocity_profile.md#error-handling)
3. Fix: Change face type to `inlet` or remove `velocityProfile`

## Advanced Topics

- [SI Units & Scaling](../dev/units_guide.md)
- [Velocity Profile Syntax](../config/velocity_profile.md)
- [Multi-physics Configuration](../config/multiphysics.md)
- [Checkpointing & Restart](../dev/checkpoint_restart_guide.md)
```

---

## 🚀 Implementation Priority List

### High Priority (Immediate)

1. ✅ Create `scripts/templates.py` + `--template` subcommand
2. ✅ Enhance main CLI help text with examples
3. ✅ Add `[doc:link]` format to all ValidationError messages
4. ✅ Write module docstrings following the structured template
5. ✅ Create 3 core templates (basic_jet_2d, advanced_jet_2d_window, jet_ax_circular)

### Medium Priority

6. ✅ Generate help_tree.md with cross-references
7. ✅ Implement JIRA/Markdown-based doc reference system
8. ✅ Add `--help-deep` option showing full parameter trees
9. ✅ Create interactive REPL-style tutorial (`lbm tutorial`)

### Low Priority (Nice to have)

10. ✅ Auto-generate API docs from docstrings (Sphinx-style)
11. ✅ VS Code IntelliSense JSON schema for configs
12. ⬅️ **Add this to CONTRIBUTING.md section headers**

---

## 📋 Checklist for Machine-Readable Design

```markdown
- [ ] Every CLI flag has ≥1 example in help text
- [ ] Every error message points to relevant doc section
- [ ] All modules have structured docstrings (Overview/API/Examples/Notes)
- [ ] Templates cover 80% of common use cases
- [ ] Help tree provides hierarchical navigation
- [ ] JSON/YAML workflow documented with automation scenarios
- [ ] Unit test coverage for help text accuracy
```

---

## ✨ Bonus: Interactive Help with `lbm --help-all`

Create a rich help viewer:

```python
@click.command('help')
@click.argument('topic', required=False)
def help_command(topic):
    """Show contextual help for LBM configuration topics."""
    if not topic:
        click.echo("Available topics:")
        click.echo("  • velocity_profile — Non-uniform inlet profiles")
        click.echo("  • si_units — Physical unit conversion")
        click.echo("  • templates — Predefined configuration skeletons")
        click.echo("  • error_codes — Common errors and fixes")
        return
    
    # Open corresponding documentation
    doc_map = {
        "velocity_profile": "docs/config/velocity_profile.md",
        "si_units": "docs/dev/units_guide.md",
        "templates": "scripts/templates.py",
        "error_codes": "docs/dev/error_reference.md",
    }
    path = doc_map.get(topic)
    if path:
        show_file(path)
```

---

**Next Steps**: Start with high-priority items (1-5), then expand to medium priority as usage grows.
