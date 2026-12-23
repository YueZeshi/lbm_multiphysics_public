"""Console bridge facade — public API plus historical ``bridge.<private>`` aliases.

The implementation lives in :mod:`._bridge_impl` (the develop-evolved bridge,
including the AX/AOT integrations) and in the 2026-10-24 remediation
submodules.  Re-exporting is done by copying names so existing callers that
reach private helpers through ``bridge`` keep working without a rewrite.
New code should import from the concrete submodule instead.
"""
from . import _bridge_impl as _impl

for _name in dir(_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_impl, _name)

# The remediation moved config loading into services/yamlio (codec-only read).
from .yamlio import load_config_file  # noqa: E402,F401

__all__ = [
    "BuildError",
    "FIELD_CATALOGUE",
    "build_config",
    "config_to_kwargs",
    "dump_yaml",
    "fields_for",
    "load_config_file",
    "load_yaml",
    "solver_available",
    "solver_health",
    "summarise_config",
    "validate_config",
    "write_config",
]
