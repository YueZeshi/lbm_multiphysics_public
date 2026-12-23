"""RETIRED 2026-11-15 -- the face-closure ORDER is no longer an arm.

What this instrument did
------------------------
It ran the `test_ax_tf_outlet_q4_closure` fixture at two settings of
`flowProperties.openZScalarSecondOrder` (first vs second order) and printed three
rulers side by side -- `TF_S` (stored macro), `Sum(g)/r` (bare recovery) and the
ring-weighted inventory -- because two of them disagreed about which order was
better.  The settlement: the bare/ruler-vs-neighbour reading was measuring a
moving reference (fixing the sink also warms the neighbour column), and the
rulers anchored on a KNOWN initial value (inventory, outlet-column deviation) are
the valid ones.  Measured: ring inventory kept 0.2585 (first order) -> 0.6730
(second), outlet column |phi - T_init| 387 K -> 265 K.

Why it is gone
--------------
`openZScalarSecondOrder` was retired: the rebuild always uses the full D2Q5
equilibrium factor, because the first-order form was not a model but an O(Ma^2)
per-step source at the face (face deficit -8.55 -> -2.73 K at 15 s).  With one
order left there is nothing to A/B, so this file would print the same numbers
twice.  The surviving contract -- including the two valid rulers -- is gated by
`tests/axisym/test_ax_tf_outlet_q4_closure.py`; an order switch re-introduced
there turns `tests/axisym/test_ax_open_z_scalar_closure_order.py` red.
"""

import sys

sys.exit(
    "ax_openface_order_bench.py is retired: openZScalarSecondOrder was folded "
    "into the standard path on 2026-11-15, so the closure has exactly one order "
    "and this bench has no second arm to compare. The measured settlement it "
    "produced is in the module docstring; the live contract is "
    "tests/axisym/test_ax_tf_outlet_q4_closure.py."
)
