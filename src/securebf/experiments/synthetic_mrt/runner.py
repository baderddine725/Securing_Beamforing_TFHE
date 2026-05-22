from __future__ import annotations
from typing import Any
from securebf.core.io import copy_config_used, ensure_dir
from securebf.experiments.synthetic_mrt.evaluate import run_evaluate
from securebf.experiments.synthetic_mrt.fhe import run_fhe
from securebf.experiments.synthetic_mrt.plaintext import run_plaintext
from securebf.experiments.synthetic_mrt.prepare import run_prepare


def run_synthetic_mrt(cfg: dict[str, Any], mode: str = 'full', skip_fhe: bool = False) -> dict[str, Any]:
    results_dir = ensure_dir(f"{cfg['project']['results_dir']}/{cfg['paths']['results_subdir']}")
    copy_config_used(results_dir, cfg)
    outputs: dict[str, Any] = {}
    if mode in {'prepare', 'full'}: outputs['prepare'] = run_prepare(cfg)
    if mode in {'plaintext', 'full'}: outputs['plaintext'] = run_plaintext(cfg)
    if mode in {'fhe', 'infer', 'full'}: outputs['fhe'] = run_fhe(cfg, skip_fhe=skip_fhe)
    if mode in {'evaluate', 'full'}: outputs['evaluate'] = run_evaluate(cfg)
    return outputs
