"""LBM.config -- configuration loading, validation and programmatic case building.

- _config_codec.py -- the single YAML<->JSON codec
- _config_loader.py -- YAML config section parsers
- _config_validator.py -- validation + CLI helpers (--check-config)
- _case_factory.py -- build_case / write_case
- config.yaml -- default config template
"""
from ._config_codec import (  # noqa: F401
    ConfigCodecError,
    convert,
    dumps_json,
    dumps_yaml,
    load_config,
    load_config_text,
    loads_json,
    loads_yaml,
    sniff_format,
)

__all__ = [
    "ConfigCodecError",
    "convert",
    "dumps_json",
    "dumps_yaml",
    "load_config",
    "load_config_text",
    "loads_json",
    "loads_yaml",
    "sniff_format",
]
