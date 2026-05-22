from __future__ import annotations
import argparse
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent; SRC = ROOT / 'src'
if str(SRC) not in sys.path: sys.path.insert(0, str(SRC))
from securebf.core.config import config_summary, load_config
from securebf.core.logging import get_logger
from securebf.core.reproducibility import set_seed
from securebf.experiments.deepmimo_tree.runner import run_deepmimo_tree
from securebf.experiments.synthetic_mrt.runner import run_synthetic_mrt
from securebf.reporting.aggregate import aggregate_results
from securebf.reporting.plots import generate_basic_summary_plots


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Run secure beamforming TFHE experiments.')
    parser.add_argument('--experiment', choices=['synthetic_mrt', 'deepmimo_tree', 'all'], required=True)
    parser.add_argument('--mode', default='full', choices=['prepare', 'plaintext', 'train', 'compile', 'infer', 'fhe', 'evaluate', 'full'])
    parser.add_argument('--config-dir', default='configs')
    parser.add_argument('--skip-fhe', action='store_true')
    parser.add_argument('--show-config', action='store_true')
    parser.add_argument('--plots', action='store_true')
    return parser.parse_args()


def run_one(experiment: str, mode: str, config_dir: str, skip_fhe: bool):
    cfg = load_config(experiment, config_dir=config_dir); set_seed(int(cfg['project']['seed']))
    get_logger().info(f'Running experiment={experiment}, mode={mode}, skip_fhe={skip_fhe}')
    if experiment == 'synthetic_mrt': return run_synthetic_mrt(cfg, mode=mode, skip_fhe=skip_fhe)
    if experiment == 'deepmimo_tree': return run_deepmimo_tree(cfg, mode=mode, skip_fhe=skip_fhe)
    raise ValueError(f'Unknown experiment: {experiment}')


def main() -> int:
    args = parse_args(); logger = get_logger()
    if args.show_config:
        targets = ['synthetic_mrt', 'deepmimo_tree'] if args.experiment == 'all' else [args.experiment]
        for exp in targets:
            print(f'\n===== {exp} ====='); print(config_summary(load_config(exp, args.config_dir)))
        return 0
    if args.experiment == 'all':
        run_one('synthetic_mrt', 'full' if args.mode == 'full' else args.mode, args.config_dir, args.skip_fhe)
        run_one('deepmimo_tree', 'full' if args.mode == 'full' else args.mode, args.config_dir, args.skip_fhe)
    else:
        run_one(args.experiment, args.mode, args.config_dir, args.skip_fhe)
    df = aggregate_results('results'); logger.info(f'Aggregated {len(df)} row(s) into results/summary/global_metrics.csv')
    if args.plots:
        paths = generate_basic_summary_plots('results'); logger.info(f'Generated {len(paths)} plot(s).')
    logger.info('Done.'); return 0


if __name__ == '__main__':
    raise SystemExit(main())
