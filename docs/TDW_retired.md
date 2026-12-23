# TDW (Temperature-Dependent Weights) — retired

## Status

The TDW book (temperature-dependent D2Q9 weights, `cs^2(theta) = theta/3` with `theta = T/TRef`)
is **not** a development path. It was deleted from the solver by user ruling; only the config
key's refusal survives.

## What the key does now

`flowProperties.variableSoundSpeed` is still RECOGNIZED, so that reaching for it raises a loud,
named error instead of a generic "unknown key". It has **no legal value on any format**.

```console
ValueError: flowProperties.variableSoundSpeed was retired and deleted from the solver:
the ax temperature-dependent sound-speed (TDW) book was removed. Remove the key -- it has
NO legal value on any format. ax keeps two temperature->flow carriers:
flowProperties.gasState (the mass source is converted with the derived rho_g(T)) and the
pyro volume-source projection.
```

Gate: `tests/axisym/test_ax_variable_sound_speed.py` — it asserts the refusal for every value
shape, asserts the armed machinery is absent from the sources, and asserts no shipped config or
experiment instrument re-arms it.

## Why it stays retired

1. **Numerical instability**: the step-3 divisor defect produced NaN at `theta > 1.8`; the armed
   uniform-field leg grew exponentially through the axis-row radial mode.
2. **Redundant physics**: the volume-source projection (`flowProperties.pyroVolumeProjection`) and
   the `gasState` mass conversion already carry chemical/thermal gas production into the flow, and
   they are strictly mass-conserving by construction.
3. **No production user**: no shipped config armed it.

## Surviving temperature -> flow carriers on ax

- `flowProperties.gasState` — converts the mass source with the derived `rho_g(T)`.
- `flowProperties.pyroVolumeProjection` — couples through the Poisson solve.
- `flowProperties.thermalPressure` also stays retired on ax; its refusal message says that its
  would-be replacement (TDW) is itself retired.

Design/measurement history: `tests/docs/experiments/ax_variable_sound_speed_*.md`,
`docs/devlog//.md`. Those are read-only records; do not quote their readings as
current.
