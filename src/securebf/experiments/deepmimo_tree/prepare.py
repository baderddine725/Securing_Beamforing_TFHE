from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from securebf.channels.deepmimo import load_real_or_fallback_deepmimo
from securebf.core.io import ensure_dir, save_json, save_numpy
from securebf.wireless.beam_labeling import beam_gains, best_beam_labels
from securebf.wireless.codebook import dft_codebook


def _normalize_features(x: np.ndarray, normalize: bool) -> tuple[np.ndarray, dict[str, Any]]:
    meta: dict[str, Any] = {"normalize": bool(normalize)}
    if not normalize:
        return x.astype(np.float64), meta

    mean = x.mean(axis=0, keepdims=True)
    std = np.maximum(x.std(axis=0, keepdims=True), 1e-12)
    x_norm = (x - mean) / std
    meta["feature_mean"] = mean.reshape(-1).tolist()
    meta["feature_std"] = std.reshape(-1).tolist()
    return x_norm.astype(np.float64), meta


def make_features(
    h: np.ndarray,
    codebook: np.ndarray,
    representation: str = "beam_gains",
    normalize: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Create ML features for the beam-selection experiment.

    Recommended default: ``beam_gains``.

    Rationale:
    - Raw CSI real/imag features are possible but difficult for shallow trees.
    - Beam-gain/codebook-projection features are physically meaningful and make
      the classification task learnable with TFHE-friendly shallow trees.
    - This feature extraction is assumed to be performed on the UE side before
      encryption; the encrypted server only sees encrypted numerical features.
    """
    representation = representation.lower()
    gains = beam_gains(h, codebook)

    if representation == "real_imag":
        x = np.concatenate([h.real, h.imag], axis=1).astype(np.float64)
    elif representation == "beam_gains":
        # log1p stabilizes the dynamic range without changing the ordering.
        x = np.log1p(gains).astype(np.float64)
    elif representation == "real_imag_plus_gains":
        x = np.concatenate([h.real, h.imag, np.log1p(gains)], axis=1).astype(np.float64)
    else:
        raise ValueError(
            f"Unsupported feature representation: {representation}. "
            "Use real_imag, beam_gains, or real_imag_plus_gains."
        )

    x, norm_meta = _normalize_features(x, normalize=normalize)
    meta: dict[str, Any] = {
        "representation": representation,
        "n_features": int(x.shape[1]),
        **norm_meta,
    }
    return x, meta


def run_prepare(cfg: dict[str, Any]) -> dict[str, Any]:
    data_dir = Path(cfg["project"]["data_dir"]) / cfg["paths"]["data_subdir"] / "processed"
    meta_dir = Path(cfg["project"]["data_dir"]) / cfg["paths"]["data_subdir"] / "metadata"
    ensure_dir(data_dir)
    ensure_dir(meta_dir)

    h, source_meta = load_real_or_fallback_deepmimo(cfg)
    codebook = dft_codebook(h.shape[1], int(cfg["codebook"]["n_beams"]))
    y = best_beam_labels(h, codebook)
    gains = beam_gains(h, codebook)

    x, feature_meta = make_features(
        h,
        codebook,
        representation=str(cfg["features"].get("representation", "beam_gains")),
        normalize=bool(cfg["features"].get("normalize", True)),
    )

    metadata = {
        "experiment": "deepmimo_tree",
        "channel": source_meta,
        "H_shape": list(h.shape),
        "X_shape": list(x.shape),
        "y_shape": list(y.shape),
        "n_beams": int(codebook.shape[0]),
        "n_antennas": int(codebook.shape[1]),
        "class_histogram": np.bincount(y, minlength=codebook.shape[0]).astype(int).tolist(),
        "features": feature_meta,
    }

    save_numpy(data_dir / "H.npy", h)
    save_numpy(data_dir / "X.npy", x)
    save_numpy(data_dir / "y.npy", y)
    save_numpy(data_dir / "codebook.npy", codebook)
    save_numpy(data_dir / "beam_gains.npy", gains)
    save_json(meta_dir / "dataset_metadata.json", metadata)
    return metadata
