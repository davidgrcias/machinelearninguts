import os, joblib
from pathlib import Path
from src.animal_nlp.config import load_config
from src.animal_nlp.train import main as train_main

def test_repo_layout_exists():
    assert os.path.exists('configs/default.yaml')
    assert os.path.exists('data/sample_dataset.csv')
    assert os.path.exists('src/animal_nlp/train.py')

def test_training_smoke(tmp_path, monkeypatch):
    cfg_path = 'configs/default.yaml'
    out_dir = tmp_path / 'models'
    # Patch argv for train
    import sys
    sys.argv = ['train', '--config', cfg_path, '--out', str(out_dir)]
    train_main()
    cfg = load_config(cfg_path)
    cat_path = out_dir / Path(cfg.paths.get('category_model')).name
    tag_path = out_dir / Path(cfg.paths.get('tag_model')).name
    mlb_path = out_dir / Path(cfg.paths.get('tag_binarizer')).name
    assert cat_path.exists() and tag_path.exists() and mlb_path.exists()
    cat_model = joblib.load(cat_path)
    pred = cat_model.predict(['Kucing lucu untuk diadopsi'])[0]
    assert pred in {'Adopsi','Rescue','Hilang/Found','Edukasi','Hiburan'}
