from pathlib import Path
import subprocess, sys

def test_report_generation(tmp_path):
    # Copy existing models dir into temp if exists, else skip
    models_dir = Path('models')
    assert (models_dir / 'training_meta.json').exists(), 'Train the model first.'
    # Run report
    cmd = [sys.executable, '-m', 'src.animal_nlp.report', '--models_dir', str(models_dir)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert 'Model Report' in res.stdout
    out_file = models_dir / 'metrics' / 'report.md'
    assert out_file.exists()
