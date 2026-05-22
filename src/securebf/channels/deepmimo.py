from __future__ import annotations

"""DeepMIMO v4 channel loading utilities.

The project internal format is always:

    H.shape == (n_users, n_antennas)
    H.dtype == complex

Default order:
1. Load raw_h_path if a pre-extracted H.npy exists.
2. Use DeepMIMO v4: dm.download(), dm.load(), dataset.compute_channels().
3. If enabled, fallback to a sparse mmWave-like channel for debugging.
"""

from pathlib import Path
from typing import Any

import numpy as np

from securebf.core.io import ensure_dir, save_json
from securebf.core.logging import get_logger


def generate_deepmimo_like_channels(
    n_samples: int,
    n_antennas: int,
    n_paths: int = 4,
    seed: int | None = None,
) -> np.ndarray:
    if n_samples <= 0 or n_antennas <= 0:
        raise ValueError("n_samples and n_antennas must be positive")

    rng = np.random.default_rng(seed)
    antenna_idx = np.arange(n_antennas)
    h = np.zeros((n_samples, n_antennas), dtype=np.complex128)

    for i in range(n_samples):
        angles = rng.uniform(-1.0, 1.0, size=n_paths)
        gains = (rng.normal(size=n_paths) + 1j * rng.normal(size=n_paths)) / np.sqrt(2.0 * n_paths)
        for gain, u in zip(gains, angles):
            steering = np.exp(1j * np.pi * antenna_idx * u) / np.sqrt(n_antennas)
            h[i] += gain * steering

    return normalize_channels(h)


def normalize_channels(h: np.ndarray) -> np.ndarray:
    h = np.asarray(h, dtype=np.complex128)
    norm = np.sqrt(np.mean(np.abs(h) ** 2, axis=1, keepdims=True))
    return h / np.maximum(norm, 1e-12)


def _import_deepmimo_v4():
    try:
        import deepmimo as dm  # type: ignore
    except Exception as exc:
        raise RuntimeError("DeepMIMO v4 is not installed. Install it with `pip install deepmimo>=4.0.0`.") from exc

    required = ["download", "load", "ChannelParameters"]
    missing = [name for name in required if not hasattr(dm, name)]
    if missing:
        raise RuntimeError(
            "Installed DeepMIMO package is not v4-compatible. Missing: " + ", ".join(missing)
        )
    return dm


def _as_list_or_none(value: Any):
    if value is None:
        return None
    if isinstance(value, list):
        return value
    return [value]


def _selected_subcarrier(value: Any, total: int):
    if isinstance(value, str):
        v = value.lower()
        if v == "center":
            return [total // 2]
        if v == "first":
            return [0]
        if v == "last":
            return [total - 1]
    if isinstance(value, int):
        return [value]
    if isinstance(value, list):
        return value
    return [total // 2]


def _find_complex_array(obj: Any) -> np.ndarray | None:
    if isinstance(obj, np.ndarray):
        return obj if np.iscomplexobj(obj) else None
    if isinstance(obj, dict):
        for key in ["channel", "channels", "H", "h"]:
            if key in obj:
                found = _find_complex_array(obj[key])
                if found is not None:
                    return found
        for value in obj.values():
            found = _find_complex_array(value)
            if found is not None:
                return found
    if isinstance(obj, (list, tuple)):
        for value in obj:
            found = _find_complex_array(value)
            if found is not None:
                return found
    return None


def _try_dataset_attrs(dataset: Any) -> np.ndarray | None:
    for attr in ["channel", "channels", "H", "h"]:
        if hasattr(dataset, attr):
            found = _find_complex_array(getattr(dataset, attr))
            if found is not None:
                return found
    if hasattr(dataset, "__dict__"):
        return _find_complex_array(vars(dataset))
    return None


def _reduce_to_user_antenna_matrix(channels: np.ndarray, n_antennas: int, max_users: int) -> np.ndarray:
    arr = np.asarray(channels)
    if not np.iscomplexobj(arr):
        raise ValueError("DeepMIMO channel array must be complex-valued")

    arr = np.squeeze(arr)
    if arr.ndim < 2:
        raise ValueError(f"Cannot reduce DeepMIMO channel shape {arr.shape}")

    # Prefer user axis 0, which is the usual DeepMIMO layout. Find antenna axis among remaining axes.
    antenna_axes = [axis for axis in range(1, arr.ndim) if arr.shape[axis] == n_antennas]
    if antenna_axes:
        antenna_axis = antenna_axes[0]
    elif arr.shape[0] == n_antennas and arr.ndim >= 2:
        # Rare transposed layout: move antenna to the last axis and assume new axis 0 is users.
        arr = np.moveaxis(arr, 0, 1)
        antenna_axis = 1
    else:
        raise ValueError(f"Could not identify antenna axis of size {n_antennas} in shape {arr.shape}")

    arr = np.moveaxis(arr, antenna_axis, -1)  # (..., antennas)

    if arr.ndim > 2:
        reduce_axes = tuple(range(1, arr.ndim - 1))
        arr = np.mean(arr, axis=reduce_axes)

    if arr.ndim != 2 or arr.shape[1] != n_antennas:
        raise ValueError(f"Failed to reduce channel to (users, antennas). Got {arr.shape}")

    arr = arr[:max_users].astype(np.complex128)
    valid = np.isfinite(arr.real).all(axis=1) & np.isfinite(arr.imag).all(axis=1) & (np.linalg.norm(arr, axis=1) > 1e-12)
    arr = arr[valid]
    if arr.shape[0] == 0:
        raise RuntimeError("All extracted DeepMIMO channels are zero or invalid")
    return arr


def _maybe_trim_dataset(dataset: Any, max_users: int) -> Any:
    try:
        if hasattr(dataset, "get_idxs") and hasattr(dataset, "trim"):
            idxs = dataset.get_idxs()  # type: ignore
            if isinstance(idxs, np.ndarray):
                return dataset.trim(idxs=idxs[:max_users])  # type: ignore
    except Exception:
        pass
    return dataset


def _cache_path_for_real_deepmimo(cfg: dict[str, Any]) -> Path:
    dcfg = cfg["deepmimo"]
    scenario = str(dcfg.get("scenario", "unknown"))
    n_antennas = int(dcfg["n_antennas"])
    max_users = int(dcfg.get("max_users", 0))
    selected = str(dcfg.get("selected_subcarrier", "center"))
    data_dir = Path(cfg["project"]["data_dir"]) / cfg["paths"]["data_subdir"] / "raw"
    return data_dir / f"H_{scenario}_users{max_users}_ant{n_antennas}_{selected}.npy"


def extract_real_deepmimo_v4_channels(cfg: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    logger = get_logger()
    dm = _import_deepmimo_v4()
    dcfg = cfg["deepmimo"]

    scenario = str(dcfg.get("scenario", "asu_campus_3p5"))
    n_antennas = int(dcfg.get("n_antennas", 16))
    max_users = int(dcfg.get("max_users", 2000))
    cache_path = _cache_path_for_real_deepmimo(cfg)
    ensure_dir(cache_path.parent)

    raw_h_path = dcfg.get("raw_h_path")
    if raw_h_path:
        raw_path = Path(raw_h_path)
        if raw_path.exists():
            h = np.load(raw_path, allow_pickle=False)
            if not np.iscomplexobj(h):
                raise ValueError(f"raw_h_path must point to a complex H.npy file: {raw_path}")
            if h.ndim != 2:
                raise ValueError(f"raw_h_path must have shape (users, antennas), got {h.shape}")
            if bool(dcfg.get("normalize", True)):
                h = normalize_channels(h)
            return h.astype(np.complex128), {"source": "raw_h_path", "path": str(raw_path), "shape": list(h.shape)}

    if bool(dcfg.get("cache_extracted_h", True)) and cache_path.exists() and not bool(dcfg.get("force_reextract", False)):
        h = np.load(cache_path, allow_pickle=False)
        return h.astype(np.complex128), {
            "source": "deepmimo_v4_cache",
            "scenario": scenario,
            "cache_path": str(cache_path),
            "shape": list(h.shape),
        }

    if bool(dcfg.get("auto_download", True)):
        logger.info(f"Downloading DeepMIMO v4 scenario if needed: {scenario}")
        dm.download(scenario)

    load_kwargs: dict[str, Any] = {}
    tx_sets = _as_list_or_none(dcfg.get("tx_sets"))
    rx_sets = _as_list_or_none(dcfg.get("rx_sets"))
    if tx_sets is not None:
        load_kwargs["tx_sets"] = tx_sets
    if rx_sets is not None:
        load_kwargs["rx_sets"] = rx_sets

    logger.info(f"Loading DeepMIMO v4 scenario: {scenario}")
    dataset = dm.load(scenario, **load_kwargs)
    dataset = _maybe_trim_dataset(dataset, max_users)

    params = dm.ChannelParameters()
    params.bs_antenna.shape = [n_antennas, 1]
    params.bs_antenna.spacing = float(dcfg.get("antenna_spacing", 0.5))
    params.ue_antenna.shape = [1, 1]
    params.ue_antenna.spacing = float(dcfg.get("ue_antenna_spacing", 0.5))
    params.freq_domain = True
    params.doppler = False
    total_subcarriers = int(dcfg.get("ofdm_subcarriers", 512))
    params.ofdm.subcarriers = total_subcarriers
    params.ofdm.bandwidth = float(dcfg.get("bandwidth_hz", 10_000_000))
    params.ofdm.selected_subcarriers = _selected_subcarrier(dcfg.get("selected_subcarrier", "center"), total_subcarriers)

    logger.info("Computing DeepMIMO v4 channels...")
    result = dataset.compute_channels(params)
    channels = _find_complex_array(result)
    if channels is None:
        channels = _try_dataset_attrs(dataset)
    if channels is None:
        raise RuntimeError("Could not find complex channel array in DeepMIMO v4 compute_channels output")

    h = _reduce_to_user_antenna_matrix(channels, n_antennas=n_antennas, max_users=max_users)
    if bool(dcfg.get("normalize", True)):
        h = normalize_channels(h)

    if bool(dcfg.get("cache_extracted_h", True)):
        np.save(cache_path, h)
        save_json(cache_path.with_suffix(".metadata.json"), {
            "source": "deepmimo_v4",
            "scenario": scenario,
            "shape": list(h.shape),
            "n_antennas": n_antennas,
            "max_users": max_users,
            "selected_subcarriers": list(params.ofdm.selected_subcarriers),
            "cache_path": str(cache_path),
        })

    return h.astype(np.complex128), {
        "source": "deepmimo_v4",
        "scenario": scenario,
        "shape": list(h.shape),
        "cache_path": str(cache_path),
    }


def load_real_or_fallback_deepmimo(cfg: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    dcfg = cfg["deepmimo"]
    seed = int(cfg["project"]["seed"])

    if bool(dcfg.get("use_real_deepmimo", True)):
        try:
            return extract_real_deepmimo_v4_channels(cfg)
        except Exception as exc:
            if not bool(dcfg.get("fallback_if_unavailable", True)):
                raise
            h = generate_deepmimo_like_channels(
                n_samples=int(dcfg.get("max_users", 2000)),
                n_antennas=int(dcfg.get("n_antennas", 16)),
                n_paths=int(dcfg.get("n_paths", 4)),
                seed=seed,
            )
            return h, {
                "source": "fallback_after_deepmimo_v4_failure",
                "failure_reason": str(exc),
                "shape": list(h.shape),
            }

    h = generate_deepmimo_like_channels(
        n_samples=int(dcfg.get("max_users", 2000)),
        n_antennas=int(dcfg.get("n_antennas", 16)),
        n_paths=int(dcfg.get("n_paths", 4)),
        seed=seed,
    )
    return h, {
        "source": "fallback_mmwave_like",
        "note": "use_real_deepmimo=false; fallback channel generated.",
        "shape": list(h.shape),
    }
