"""Pin the porous body-force epsilon book of the three formats (CONTRIBUTING.md L22).

Role:        Gate for the ONE remaining cross-format epsilon mismatch in the porous
             momentum book: 2D/3D leave the external acceleration UNSCALED while ax
             multiplies it by eps (Rong2010 intrinsic form).  Drag carries eps in all
             three, so the steady states are
                 body force     : 2D/3D u = F/(eps*nu*Dc)   ax u = F/(nu*Dc)   (1/eps apart)
                 pressure drive : all three u = dp/(eps*nu*Dc)                 (identical)
             park6 is pressure driven with ext_f = 0 => the park6 acceptance gap is NOT
             this channel.  The gate exists so the book cannot drift silently in either
             direction: if someone scales (or unscales) a drive, this test fails and
             points at L22 + docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md 5.11.
Callers:     make test-fast

No Taichi import: pure text/AST-free source scan plus a numeric replica of the two
books, so it stays in the fast lane.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "LBM"

# Each entry: (relative path, flattened snippet that must be present verbatim).
# "flattened" = every run of whitespace collapsed to one space.
BOOK = {
    "2d_drag": (
        "LBM2D/_flow.py",
        "F += -eps * nu * self.LBM.coefDarcy[i] * self.LBM.v[i] elif",
    ),
    "2d_drive": (
        "LBM2D/_flow.py",
        "def volume_force(self): return self.LBM.ext_f[None] @ti.func",
    ),
    "3d_drag": (
        "LBM3D/_evolution.py",
        "rate = eps * self.kinetic_viscosity(i) * self.coefDarcy[i] F +=",
    ),
    # 3D 现在把 F_out 全部通道一次汇总（F 初值 = 未缩放体力），不再是
    # 「F_ext 单独声明 + F = F_ext 注释」；锚点跟着实际语句走。
    "3d_drive": (
        "LBM3D/_evolution.py",
        "F = self.volume_force() F += self.thermal_pressure_force(i)",
    ),
    "ax_drag": ("LBM_ax/_flow.py", "beta = eps * nu * dc gamma = eps * fc"),
    "ax_drive": ("LBM_ax/_flow.py", "a *= eps beta = eps * nu * dc gamma = eps * fc"),
}


def _flatten(text: str) -> str:
    return " ".join(text.split())


def _read(rel: str) -> str:
    return _flatten((SRC / rel).read_text(encoding="utf-8"))


def missing_snippets(sources: dict[str, str]) -> list[str]:
    """Return the book entries whose anchor statement is gone from its source."""
    gone = []
    for name, (rel, snippet) in BOOK.items():
        if snippet not in sources[rel]:
            gone.append(f"{name} ({rel}): {snippet}")
    return gone


def test_the_three_formats_still_carry_the_documented_eps_book() -> None:
    sources = {rel: _read(rel) for rel in {rel for rel, _ in BOOK.values()}}
    # Teeth: the scan must read real files with real content.
    assert all(len(text) > 2000 for text in sources.values()), "sources not read"
    gone = missing_snippets(sources)
    assert not gone, (
        "porous momentum book changed -- update CONTRIBUTING.md L22 and the acceptance audit "
        "section 5.11 in the same commit:\n  " + "\n  ".join(gone)
    )


def test_a_scaled_drive_is_detected() -> None:
    """Teeth: scaling (or unscaling) a drive must be caught, not silently accepted."""
    sources = {rel: _read(rel) for rel in {rel for rel, _ in BOOK.values()}}
    tampered = dict(sources)
    tampered["LBM3D/_evolution.py"] = sources["LBM3D/_evolution.py"].replace(
        "F = self.volume_force()",
        "F = self.volume_force() * eps",
    )
    assert tampered["LBM3D/_evolution.py"] != sources["LBM3D/_evolution.py"]
    gone = missing_snippets(tampered)
    assert any(name.startswith("3d_drive") for name in gone), gone


def _steady(branch: str, *, body_force: float, dp: float, eps: float, nu: float, dc: float):
    """Replica of the two books' fixed points (no solver involved)."""
    if branch == "2d3d":
        # drive unscaled, drag eps*nu*dc
        return body_force / (eps * nu * dc) + dp / (eps * nu * dc)
    if branch == "ax":
        # drive scaled by eps, drag eps*nu*dc
        return (eps * body_force) / (eps * nu * dc) + dp / (eps * nu * dc)
    raise AssertionError(branch)


def test_body_force_is_one_over_eps_but_pressure_drive_agrees() -> None:
    eps, nu, dc = 0.4, 0.05, 1.0e7
    body = _steady("2d3d", body_force=1e-6, dp=0.0, eps=eps, nu=nu, dc=dc)
    body_ax = _steady("ax", body_force=1e-6, dp=0.0, eps=eps, nu=nu, dc=dc)
    assert body / body_ax > 2.4 and body / body_ax < 2.6, "L22 ratio should be 1/eps = 2.5"
    press = _steady("2d3d", body_force=0.0, dp=1e-6, eps=eps, nu=nu, dc=dc)
    press_ax = _steady("ax", body_force=0.0, dp=1e-6, eps=eps, nu=nu, dc=dc)
    assert press == press_ax
    # And the pressure channel itself is the non-standard 1/eps branch in all three
    # (porous_book.md 3.5): compare against the standard superficial form dp/(nu*dc).
    assert abs(press / (1e-6 / (nu * dc)) - 1.0 / eps) < 1e-12
