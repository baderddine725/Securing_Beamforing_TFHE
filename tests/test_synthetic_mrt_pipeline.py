from securebf.core.config import load_config
from securebf.experiments.synthetic_mrt.runner import run_synthetic_mrt

def test_synthetic_mrt_pipeline_smoke(tmp_path):
    cfg = load_config('synthetic_mrt')
    cfg['project']['data_dir'] = str(tmp_path / 'data'); cfg['project']['results_dir'] = str(tmp_path / 'results')
    cfg['system']['dataset_size'] = 5; cfg['system']['n_antennas'] = 4; cfg['fhe']['run_samples'] = 2
    out = run_synthetic_mrt(cfg, mode='full', skip_fhe=True)
    assert 'evaluate' in out
    assert out['evaluate']['integer_real_exact'] == 1
    assert out['evaluate']['integer_imag_exact'] == 1
