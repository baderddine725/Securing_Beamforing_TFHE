from __future__ import annotations
from copy import deepcopy
from pathlib import Path
from typing import Any
import yaml


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def load_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing config file: {path}")
    with path.open('r', encoding='utf-8') as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a YAML dictionary: {path}")
    return data


def load_config(experiment: str, config_dir: str | Path = 'configs') -> dict[str, Any]:
    config_dir = Path(config_dir)
    base = load_yaml(config_dir / 'base.yaml')
    if experiment == 'synthetic_mrt':
        exp_cfg = load_yaml(config_dir / 'synthetic_mrt.yaml')
    elif experiment == 'deepmimo_tree':
        exp_cfg = load_yaml(config_dir / 'deepmimo_tree.yaml')
    else:
        raise ValueError(f"Unknown experiment: {experiment}")
    return deep_merge(base, exp_cfg)


def config_summary(cfg: dict[str, Any]) -> str:
    return yaml.safe_dump(cfg, sort_keys=False)
