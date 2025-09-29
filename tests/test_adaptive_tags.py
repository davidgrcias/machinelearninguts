import json, joblib, numpy as np
from pathlib import Path
from src.animal_nlp.config import load_config
from src.animal_nlp.predict import main as predict_main
import subprocess, sys

def test_adaptive_strategy_runs(tmp_path, monkeypatch):
    # Ensure models trained
    assert Path('models/category_model.joblib').exists(), 'Run training first.'
    cfg_path = 'configs/default.yaml'
    # Temporarily switch strategy to min_score_then_top_k with high threshold
    text = 'Anak kucing lucu untuk diadopsi'
    # Run predict twice: once default, once patched strategy
    # Default run via subprocess for isolation
    cmd = [sys.executable, '-m', 'src.animal_nlp.predict', '--text', text]
    out1 = subprocess.check_output(cmd, text=True)
    # Modify config on the fly (copy to temp)
    import yaml, shutil
    tmp_cfg = tmp_path / 'cfg.yaml'
    orig = yaml.safe_load(open(cfg_path, 'r', encoding='utf-8'))
    orig['prediction']['strategy'] = 'min_score_then_top_k'
    orig['prediction']['min_score'] = 10.0  # unrealistically high to force fallback 1 tag
    with open(tmp_cfg, 'w', encoding='utf-8') as f:
        yaml.safe_dump(orig, f)
    cmd2 = [sys.executable, '-m', 'src.animal_nlp.predict', '--config', str(tmp_cfg), '--text', text]
    out2 = subprocess.check_output(cmd2, text=True)
    # Parse JSON outputs
    import json as _json
    j1 = _json.loads(out1)
    j2 = _json.loads(out2)
    assert len(j1['tags']) >= 1
    assert len(j2['tags']) == 1  # high threshold fallback
    assert j1['tags'][0] == j2['tags'][0]  # fallback should pick highest-scoring tag
