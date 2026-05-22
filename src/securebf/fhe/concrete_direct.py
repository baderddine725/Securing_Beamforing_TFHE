from __future__ import annotations
import time
from typing import Any
import numpy as np


def import_concrete_fhe():
    try:
        import concrete.fhe as fhe
        return fhe
    except Exception as exc:
        raise RuntimeError('Concrete FHE unavailable. Install concrete-python in Linux/WSL or run with --skip-fhe.') from exc


def fhe_mrt_function(h_real, h_imag):
    return h_real, -h_imag


def build_integer_inputset(n_antennas: int, qmin: int, qmax: int, inputset_size: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    return [(rng.integers(qmin, qmax + 1, size=(n_antennas,), dtype=np.int64), rng.integers(qmin, qmax + 1, size=(n_antennas,), dtype=np.int64)) for _ in range(inputset_size)]


def compile_mrt_circuit(n_antennas: int, qmin: int, qmax: int, inputset_size: int = 50, seed: int = 42) -> tuple[Any, dict[str, float]]:
    fhe = import_concrete_fhe()
    inputset = build_integer_inputset(n_antennas, qmin, qmax, inputset_size, seed)
    start = time.perf_counter()
    compiler = fhe.Compiler(fhe_mrt_function, {'h_real': 'encrypted', 'h_imag': 'encrypted'})
    circuit = compiler.compile(inputset)
    return circuit, {'compile_time_sec': float(time.perf_counter() - start)}


def run_mrt_circuit_sample(circuit: Any, h_real_int: np.ndarray, h_imag_int: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    start = time.perf_counter()
    w_real_int, w_imag_int = circuit.encrypt_run_decrypt(h_real_int, h_imag_int)
    return np.asarray(w_real_int), np.asarray(w_imag_int), {'encrypt_run_decrypt_sec': float(time.perf_counter() - start)}


def run_integer_simulation(h_real_int: np.ndarray, h_imag_int: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return h_real_int.copy(), -h_imag_int.copy()
