from __future__ import annotations
from typing import Any
import numpy as np


def import_concrete_ml_rf():
    try:
        from concrete.ml.sklearn import RandomForestClassifier
        return RandomForestClassifier
    except Exception as exc:
        raise RuntimeError('Concrete ML unavailable. Install concrete-ml in Linux/WSL or run with --skip-fhe.') from exc


def train_compile_concrete_rf(x_train: np.ndarray, y_train: np.ndarray, n_estimators: int, max_depth: int, max_features: str | None, n_bits: int = 6, random_state: int = 42) -> Any:
    ConcreteRF = import_concrete_ml_rf()
    try:
        model = ConcreteRF(n_estimators=n_estimators, max_depth=max_depth, max_features=max_features, n_bits=n_bits, random_state=random_state)
    except TypeError:
        model = ConcreteRF(n_estimators=n_estimators, max_depth=max_depth, max_features=max_features, random_state=random_state)
    model.fit(x_train, y_train)
    model.compile(x_train)
    return model


def predict_concrete_model(model: Any, x: np.ndarray, fhe_mode: str) -> np.ndarray:
    return np.asarray(model.predict(x, fhe=fhe_mode)).reshape(-1)
