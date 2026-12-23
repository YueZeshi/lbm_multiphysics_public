"""Console progress payload (`SimulationRunner._emit_progress`) unit gates.

The method wraps everything in a best-effort try/except (a console bug must
never abort a solver run), which also means a broken payload is invisible to an
end-to-end run — it would only surface at DEBUG level. These gates call the real
method with a stub solver so the steady-state increments are checked directly.

Pure Python: no Taichi import, no JIT.
"""

import json
from types import SimpleNamespace

from LBM.run.runner import SimulationRunner


def _capture(*, steady, du=None, dT=None):
    """Run `_emit_progress` and return the parsed payload dict."""
    lines = []

    class _Log:
        def info(self, msg):
            lines.append(msg)

        def debug(self, msg, **kw):
            lines.append(f"DEBUG {msg}")

    runner = SimpleNamespace(
        end_lu=100,
        logger=_Log(),
        steady_state_enabled=steady,
        _ss_du=du,
        _ss_dT=dT,
        _eta_s=None,
    )
    # a stub solver with no get_max_v / get_max_T (those branches are covered
    # by the runner integration lanes, not here)
    lb = SimpleNamespace(tLattice=42, dt=0.001)
    SimulationRunner._emit_progress(runner, lb, mlups=1.5, step=42)
    assert len(lines) == 1, lines
    text = lines[0]
    if text.startswith("DEBUG"):
        raise AssertionError(f"_emit_progress swallowed an exception: {text}")
    prefix = "__LBM_PROGRESS__ "
    assert text.startswith(prefix), text
    return json.loads(text[len(prefix):])


def test_steady_increments_are_reported_when_set():
    payload = _capture(steady=True, du=1e-6, dT=0.01)
    assert payload["steady"] is True
    assert payload["du"] == 1e-6
    assert payload["dT"] == 0.01
    assert payload["step"] == 42
    assert payload["total"] == 100
    assert payload["mlups"] == 1.5


def test_steady_increments_omitted_before_first_check():
    """_ss_du / _ss_dT are None until the first convergence check — float(None)
    would raise, so the keys must simply be absent."""
    payload = _capture(steady=True)
    assert payload["steady"] is True
    assert "du" not in payload
    assert "dT" not in payload


def test_steady_block_absent_when_disabled():
    payload = _capture(steady=False, du=1e-6, dT=0.01)
    assert "steady" not in payload
    assert "du" not in payload
