from __future__ import annotations
from typing import Any
from securebf.core.io import copy_config_used, ensure_dir
from securebf.experiments.deepmimo_tree.evaluate import run_evaluate
from securebf.experiments.deepmimo_tree.infer import run_infer
from securebf.experiments.deepmimo_tree.prepare import run_prepare
from securebf.experiments.deepmimo_tree.train import run_train


def run_deepmimo_tree(cfg: dict[str, Any], mode: str = 'full', skip_fhe: bool = False) -> dict[str, Any]:
    results_dir = ensure_dir(f"{cfg['project']['results_dir']}/{cfg['paths']['results_subdir']}")
    copy_config_used(results_dir, cfg)
    outputs: dict[str, Any] = {}
    if mode in {'prepare', 'full'}: outputs['prepare'] = run_prepare(cfg)
    if mode in {'train', 'full'}: outputs['train'] = run_train(cfg)
    if mode in {'infer', 'fhe', 'compile', 'full'}: outputs['infer'] = run_infer(cfg, skip_fhe=skip_fhe)
    if mode in {'evaluate', 'full'}: outputs['evaluate'] = run_evaluate(cfg)
    return outputs
