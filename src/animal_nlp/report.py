from __future__ import annotations
import json, argparse
from pathlib import Path
from datetime import datetime

TEMPLATE = """# Model Report\n\nGenerated: {generated}\n\n## Dataset / Split\n- Train samples: {n_train}\n- Test samples: {n_test}\n- Category Classes: {n_cat}\n- Tags After Filter: {n_tags} (min freq = {tag_min_freq})\n\n## Category Metrics\n- Accuracy: {cat_acc:.3f}\n- Macro Precision: {cat_macro_precision:.3f}\n- Macro Recall: {cat_macro_recall:.3f}\n- Macro F1: {cat_macro_f1:.3f}\n\n## Tag Metrics\n- Macro F1: {tag_f1_macro:.3f}\n- Micro Support: {tag_micro_support}\n\n## Notes\n- Tag macro-F1 rendah jika dataset kecil / banyak tag jarang.\n- Tambah data & konsolidasi tag untuk perbaikan.\n\n"""


def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open('r', encoding='utf-8') as f:
        return json.load(f)


def generate_report(models_dir: Path) -> str:
    meta = load_json(models_dir / 'training_meta.json')
    metrics = load_json(models_dir / 'metrics' / 'metrics.json')

    cat_report = metrics['category']['report']
    tag_report = metrics['tags']['report']

    out = TEMPLATE.format(
        generated=datetime.utcnow().isoformat(timespec='seconds') + 'Z',
        n_train=meta.get('n_train'),
        n_test=meta.get('n_test'),
        n_cat=len(meta.get('classes_category', [])),
        n_tags=meta.get('n_tags'),
        tag_min_freq=meta.get('tag_min_freq', 1),
        cat_acc=cat_report.get('accuracy', 0.0),
        cat_macro_precision=cat_report.get('macro avg', {}).get('precision', 0.0),
        cat_macro_recall=cat_report.get('macro avg', {}).get('recall', 0.0),
        cat_macro_f1=cat_report.get('macro avg', {}).get('f1-score', 0.0),
        tag_f1_macro=metrics['tags'].get('f1_macro', 0.0),
        tag_micro_support=int(sum(v.get('support',0) for k,v in tag_report.items() if k not in ('micro avg','macro avg','weighted avg','samples avg'))),
    )
    return out


def main():
    ap = argparse.ArgumentParser(description='Generate consolidated model report')
    ap.add_argument('--models_dir', default='models', help='Directory with training_meta.json & metrics/')
    ap.add_argument('--out', default=None, help='Output Markdown file (default: models/metrics/report.md)')
    args = ap.parse_args()

    models_dir = Path(args.models_dir)
    report_md = generate_report(models_dir)
    out_path = Path(args.out) if args.out else (models_dir / 'metrics' / 'report.md')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report_md, encoding='utf-8')
    print(report_md)
    print(f'Report saved to {out_path}')

if __name__ == '__main__':
    main()
