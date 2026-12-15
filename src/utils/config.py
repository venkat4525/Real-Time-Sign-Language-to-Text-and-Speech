"""
Configuration loader: reads configs/config.yaml and exposes a typed
namespace object for all project settings.

Usage:
    from src.utils.config import load_config
    cfg = load_config()                       # default path
    cfg = load_config("configs/custom.yaml")  # override
    print(cfg.stream_a.hidden_units)          # dot-access
"""

from __future__ import annotations

import os
import yaml
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional


# ------------------------------------------------------------------ #
#  Helpers                                                            #
# ------------------------------------------------------------------ #

def _dict_to_namespace(d: Dict[str, Any]) -> SimpleNamespace:
    """Recursively convert a nested dict into a dot-accessible namespace."""
    ns = SimpleNamespace()
    for key, val in d.items():
        if isinstance(val, dict):
            setattr(ns, key, _dict_to_namespace(val))
        else:
            setattr(ns, key, val)
    return ns


def _namespace_to_dict(ns: SimpleNamespace) -> Dict[str, Any]:
    """Recursively convert a namespace back to a plain dict."""
    d: Dict[str, Any] = {}
    for key, val in vars(ns).items():
        if isinstance(val, SimpleNamespace):
            d[key] = _namespace_to_dict(val)
        else:
            d[key] = val
    return d


# ------------------------------------------------------------------ #
#  Public API                                                         #
# ------------------------------------------------------------------ #

_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "config.yaml"


def load_config(path: Optional[str] = None) -> SimpleNamespace:
    """Load YAML configuration and return a dot-accessible namespace.

    Parameters
    ----------
    path : str, optional
        Absolute or project-relative path to the YAML file.
        Defaults to ``configs/config.yaml`` at the project root.

    Returns
    -------
    SimpleNamespace
        Nested namespace mirroring the YAML structure.
    """
    config_path = Path(path) if path else _DEFAULT_CONFIG_PATH

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        raw: Dict[str, Any] = yaml.safe_load(f)

    return _dict_to_namespace(raw)


def get_config_dict(path: Optional[str] = None) -> Dict[str, Any]:
    """Load YAML configuration and return a plain dict."""
    config_path = Path(path) if path else _DEFAULT_CONFIG_PATH
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
