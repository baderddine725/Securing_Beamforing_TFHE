from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, top_k_accuracy_score
from sklearn.model_selection import train_test_split

from securebf.core.io import ensure_dir, load_numpy, save_json, save_numpy


def _safe_top_k_accuracy(y_true: np.ndarray, proba: np.ndarray, classes: np.ndarray, k: int = 3) -> float:
    """Top-k accuracy that remains correct even if some classes are absent in training."""
    k = min(k, proba.shape[1])
    return float(top_k_accuracy_score(y_true, proba, k=k, labels=classes))


def run_train(cfg: dict[str, Any]) -> dict[str, Any]:
    data_dir = Path(cfg["project"]["data_dir"]) / cfg["paths"]["data_subdir"] / "processed"
    results_dir = Path(cfg["project"]["results_dir"]) / cfg["paths"]["results_subdir"]
    ensure_dir(results_dir)

    x = load_numpy(data_dir / "X.npy")
    y = load_numpy(data_dir / "y.npy")

    test_size = float(cfg["model"].get("test_size", 0.2))
    seed = int(cfg["model"].get("random_state", cfg["project"]["seed"]))
    counts = np.bincount(y)
    stratify = y if counts.size > 0 and np.min(counts[counts > 0]) >= 2 else None

    x_train, x_test, y_train, y_test, idx_train, idx_test = train_test_split(
        x,
        y,
        np.arange(y.shape[0]),
        test_size=test_size,
        random_state=seed,
        stratify=stratify,
    )

    model = RandomForestClassifier(
        n_estimators=int(cfg["model"]["n_estimators"]),
        max_depth=int(cfg["model"]["max_depth"]),
        max_features=cfg["model"].get("max_features", "sqrt"),
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(x_train, y_train)

    pred_train = model.predict(x_train)
    pred_test = model.predict(x_test)
    proba_test = model.predict_proba(x_test)

    metrics = {
        "experiment": "deepmimo_tree",
        "model": "sklearn_random_forest",
        "feature_representation": str(cfg["features"].get("representation", "beam_gains")),
        "n_train": int(x_train.shape[0]),
        "n_test": int(x_test.shape[0]),
        "n_features": int(x.shape[1]),
        "n_estimators": int(cfg["model"]["n_estimators"]),
        "max_depth": int(cfg["model"]["max_depth"]),
        "train_accuracy": float(accuracy_score(y_train, pred_train)),
        "test_accuracy": float(accuracy_score(y_test, pred_test)),
        "top3_accuracy": _safe_top_k_accuracy(y_test, proba_test, model.classes_, k=3),
    }

    for name, arr in [
        ("X_train", x_train),
        ("X_test", x_test),
        ("y_train", y_train),
        ("y_test", y_test),
        ("idx_train", idx_train),
        ("idx_test", idx_test),
    ]:
        save_numpy(data_dir / f"{name}.npy", arr)

    save_numpy(results_dir / "predictions_plain.npy", pred_test.astype(np.int64))
    joblib.dump(model, results_dir / "model_sklearn.joblib")
    save_json(results_dir / "train_metrics.json", metrics)
    return metrics
