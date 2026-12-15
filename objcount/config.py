"""Configuration loading."""
from __future__ import annotations

import copy
import json
from typing import Any, Dict


def deep_update(base: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str, overrides: Dict[str, Any] = None) -> Dict[str, Any]:
    with open(path) as f:
        cfg = json.load(f)
    return deep_update(cfg, overrides or {})


def class_names(cfg: Dict[str, Any]):
    d = cfg["data"]
    return [str(c) for c in range(d["min_objects"], d["max_objects"] + 1)]
