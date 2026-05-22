from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import yaml


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(path: str | Path, data: dict[str, Any]) -> None:
    path = Path(path); ensure_dir(path.parent)
    with path.open('w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open('r', encoding='utf-8') as f:
        return json.load(f)


def save_yaml(path: str | Path, data: dict[str, Any]) -> None:
    path = Path(path); ensure_dir(path.parent)
    with path.open('w', encoding='utf-8') as f:
        yaml.safe_dump(data, f, sort_keys=False)


def save_numpy(path: str | Path, array: np.ndarray) -> None:
    path = Path(path); ensure_dir(path.parent); np.save(path, array)


def load_numpy(path: str | Path) -> np.ndarray:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing array file: {path}")
    return np.load(path, allow_pickle=False)


def save_npz(path: str | Path, **arrays: np.ndarray) -> None:
    path = Path(path); ensure_dir(path.parent); np.savez_compressed(path, **arrays)


def save_metrics_csv(path: str | Path, metrics: dict[str, Any]) -> None:
    path = Path(path); ensure_dir(path.parent); pd.DataFrame([metrics]).to_csv(path, index=False)


def copy_config_used(results_dir: str | Path, cfg: dict[str, Any]) -> None:
    save_yaml(Path(results_dir) / 'config_used.yaml', cfg)
