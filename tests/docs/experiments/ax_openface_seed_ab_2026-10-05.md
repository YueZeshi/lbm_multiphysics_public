# ax open z-face scalar closure: one real defect closed, one hypothesis killed

Date:
Branch: `develop` (parent `fe2e7389`)
Question asked: *"这个用 NEE 边界做不到严格守恒吗"* -> *"所以我们的开放边界还是差一点？帮我改成严格格式"*.

Short answer: the "strict" gap decomposes into three separable properties, only
one of them was real, and **the one I set out to fix turned out not to exist**.
What shipped instead is a genuine silent-wrong-result defect the investigation
turned up.

## 1. The three properties, and which are actually short

| property | flow side (Zou-He) | scalar side (`_open_z_scalar_missing`) |
|---|---|---|
| **consistency** (neutral by construction) | 3 unknowns / 3 exact moment constraints (`_flow.py:1404-1408`) | **no gap** -- one unknown, and phi is *defined* by it; there is no second independent constraint to spend |
| **rest-exactness** (uniform field at rest is a fixed point) | yes | **already true** (measured 0.999995 over 400 steps, below) |
| **accuracy** (order of the face reconstruction) | moment-exact | first-order equilibrium; residual realised/claim = 1.35, growing with diffusivity |

**There is no "strict" closure to write.** Writing the never-written slot is a
per-step source with no leaving counterpart, so

```
exact domain-inventory conservation  <=>  the write is identically 0
```

and 0 destroys the macro. Those are two mutually exclusive statements about
the SAME single unknown; a D2Q5 z face has one degree of freedom. A
non-equilibrium extrapolation -- including first-order NEE -- changes *which
number* is written, not *that* it is written; and on a uniform field
`f_neq == 0`, so it returns the very same equilibrium and does not even move
the rest-exactness reading.

## 2. The hypothesis I killed: "the outlet seed is depleted, so it compounds"

The shipped code seeds the rebuilt slot from the face's OWN recovered macro
(`_step_sources.py:1531`), which is itself recovered from a distribution that
is missing the very slot being rebuilt. That reads like a per-step double
deficit, and CONTRIBUTING.md parked "400 steps I/I0 = 0.9418 at rest" as the
symptom.

I changed the three outlet call sites (TF, species axis row, species `i != 0`)
to seed from the inboard neighbour column, then measured it on an isolated
worktree at the parent commit:

| regime | shipped (face seed) | experiment (neighbour seed) | delta |
|---|---|---|---|
| rest + uniform field, production inlet, 400 steps | **0.999995** | **0.999995** | **0** |
| clean-inlet through-flow, u_in = 0.02, 1600 steps | 0.231809 | 0.231552 | -0.11 % |
| production-inlet through-flow, 1600 steps | 0.729799 | 0.729708 | -0.012 % |

**The shipped closure is already an exact fixed point at rest on the repo's own
fixture, and the neighbour seed buys nothing.** The change was reverted
(`_step_sources.py` restored wholesale; it carried nothing else).

Two by-products worth keeping:

* **CONTRIBUTING.md's `I/I0 = 0.9418` does not reproduce on the current tree.**
  Unmodified HEAD reads 0.999995 on the same fixture with the same step count.
  It is a fourth retired reading in this area.
* **The stock probe cannot see this class of change at all.**
  `scripts/probe/ax_scalar_tracer_flush_probe.py` reads `I/I0 = 1.0000` on
  both trees -- it uses the production zeroGradient inlet, which is not the
  discriminating fixture. Both new instruments reuse the test module's own
  `_duct` instead.

## 3. The defect that WAS real: `openZScalarBC` + `streaming: aa`

`_open_z_scalar_missing` writes `g_comp[q_miss]` and nothing else. AA's in-place
substep reads the REVERSED (LR) layout, so the rebuild is invisible to half the
substeps. This is not speculative:

* `_reseed_scalar_face` mirrors into LR for exactly this reason, with a
  measured symptom: `scalar-lin-ax-aa R^2 = -1.3` against AB `0.99`.
* The sibling closure `_scalar_outflow_incoming_only` declares itself AB-only
  and **its caller gates on it** (`_step_sources.py:1559`).
* `openZScalarBC` had **no such gate**: 7 call sites, none testing the
  streaming model.

⇒ `openZScalarBC: true` with `streaming: aa` ran an incomplete closure and
returned a plausible field -- the failure mode this repo treats as worst.

Fix = loud rejection at load time (`AxialInput.set_open_z_scalar_bc`), matching
the policy `#18` already follows, rather than a per-call-site guard or a silent
degrade. The message names the knob, the remedy, and *why* (so nobody "fixes"
it by adding an LR mirror without knowing the AA layout needs its own
derivation).

## 4. Gate

`tests/axisym/test_ax_open_z_scalar_bc_streaming_gate.py`, 6 legs, zero JIT,
default lane:

* AA is rejected by name, and the message is checked for all three of knob /
  remedy / reason;
* the rejected state is left untouched;
* **AB still arms** -- the control that proves the rejection is the gate and not
  a blanket failure;
* `enabled=False` under AA stays reachable (blocking the default path would be a
  different defect);
* an **AST** leg pins the sibling's *call site* guard (`streaming_model ==
  STREAMING_MODEL.AB`) rather than a docstring-text check, so a renamed
  parameter or re-indented condition fails it while prose edits do not;
* a counter leg pins that `_open_z_scalar_missing` still has >= 6 unguarded
  call sites, so the two closures cannot silently converge.

**Planted-back verification**: the same module run against the unmodified
parent commit reports **2 failed / 4 passed**. The gate has teeth.

## 5. Docstring corrections (AST-proven executable-code-identical)

Three passages in the ax open-face / scalar-omega area were retired readings:

| file | was | now |
|---|---|---|
| `_io.py` `set_open_z_scalar_bc` | "OFF re-seeds the whole boundary column" (species-only; **TF at a zeroGradient z face is passed `BC.periodic`, so `_reseed_scalar_face` is a NO-OP and the slot is never written at all**) | both behaviours stated separately, with the measured consequences (440.6 K cold sink vs a mis-accounted export) |
| `_io.py` same | `I/I0 = 1.0000` frozen; `max|phi-1| = 2.3e-5` exact fixed point; flush `0.2450` (all wrap-tree numbers) | retired explicitly, replaced by the post-§17.4 readings |
| `_io.py` `_warn_open_outlet_scalar_zero_gradient` | "the checkpoint stores `TF_g_4[..., nz-1] == 0.0` to the bit" | **does not reproduce** (`|TF_g_4|` max at the outlet column is 1.568e-3, same order as one column inboard); recorded, not re-classified |
| `_collision.py` `bgk_collide_D2Q5_axial` | "the ACCURACY edge is unmeasured... do not quote a measured omega bound" | measured: `omega* in (1.99013, 1.99703)`; the two `test_ax_conduction_analytic` strict-xfails are real accuracy shortfalls, not an instrument gap |

`ast_docstring_only_diff.py HEAD` on `_collision.py`: **executable code
identical to HEAD**. `_io.py` carries one executable change by design (the
rejection) plus its docstring.

## 6. New instruments

| file | what it answers |
|---|---|
| `scripts/experiments/ax_openface_rest_fixed_point.py` | is an open face an exact fixed point at rest? (reuses the test module's `_duct`) |
| `scripts/experiments/ax_openface_seed_ab.py` | the same question across three regimes (rest / clean-inlet flow / production-inlet flow) for all three knob combinations |
| `scripts/experiments/ax_relaxation_rate_probe.py` | reads a config's actual D2Q5 rates from the solver and places them against the measured accuracy edge |
| `scripts/experiments/ax_output_cadence_census.py` | which configs cannot emit the field series their knobs imply |

## 7. Registered, not done

* **Second-order OBC** (extrapolated non-equilibrium part) -- the remaining
  accuracy gap. Research-grade; the repo defers strict re-derivations to a
  dedicated task (precedent in CONTRIBUTING.md, "LBM_ax 标量层拆分").
* **A per-step inventory-identity gate** `d(sum H)/dt == -sum_faces (H_arr −
  H_reb)`. It is the criterion any of the above would be judged against, and it
  does not exist.
* **2D / 3D temperature open-face rebuild.** 3D ported the species path on (plain `mass_fraction` form only; porous rejected by name); 2D
  still rejects the configuration at load time. Neither covers TF/TS, and the
  438 K sink this work measured is a *temperature* defect.
* **CONTRIBUTING.md line 2131's `0.9418`** -- retired reading, not rewritten (dated
  records are not edited back).
