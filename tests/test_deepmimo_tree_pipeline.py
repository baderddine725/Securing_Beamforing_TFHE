from securebf.core.config import load_config
from securebf.experiments.deepmimo_tree.runner import run_deepmimo_tree

def test_deepmimo_tree_pipeline_smoke(tmp_path):
    cfg = load_config('deepmimo_tree')
    cfg['project']['data_dir'] = str(tmp_path / 'data'); cfg['project']['results_dir'] = str(tmp_path / 'results')
    cfg['deepmimo']['max_users'] = 80; cfg['deepmimo']['n_antennas'] = 4; cfg['codebook']['n_beams'] = 8
    cfg['model']['n_estimators'] = 5; cfg['model']['max_depth'] = 3; cfg['fhe']['run_samples'] = 2
    out = run_deepmimo_tree(cfg, mode='full', skip_fhe=True)
    assert 'evaluate' in out
    assert 0.0 <= out['evaluate']['plain_accuracy'] <= 1.0
