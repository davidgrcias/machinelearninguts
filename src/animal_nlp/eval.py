from __future__ import annotations
import argparse, joblib, numpy as np, random, json
from pathlib import Path
from sklearn.metrics import classification_report, f1_score, accuracy_score
from sklearn.model_selection import train_test_split
from .config import load_config
from .data import load_dataset, split_xy, make_text_normalizer, apply_tag_processing


def main():
    ap = argparse.ArgumentParser(description="Evaluate models")
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    random.seed(cfg.random_seed); np.random.seed(cfg.random_seed)

    paths = cfg.paths
    df = load_dataset(paths.get("data_csv"))
    norm_cfg = cfg.text.get("normalize", {})
    normalizer = make_text_normalizer(lower=norm_cfg.get("lower", True), strip=norm_cfg.get("strip", True))
    df["caption"] = df["caption"].map(normalizer)

    tag_proc_cfg = cfg.tag_processing
    df["tags"] = apply_tag_processing(
        df["tags"],
        normalize_case=tag_proc_cfg.get("normalize_case", True),
        mapping=tag_proc_cfg.get("mapping", {})
    )

    X, y_cat, y_tags = split_xy(df)
    stratify = y_cat if cfg.training.get("stratify", True) else None
    X_tr, X_te, y_cat_tr, y_cat_te, y_tags_tr, y_tags_te = train_test_split(
        X, y_cat, y_tags, test_size=cfg.training.get("test_size", 0.2), random_state=cfg.random_seed, stratify=stratify
    )

    cat = joblib.load(paths.get("category_model"))
    tags = joblib.load(paths.get("tag_model"))
    mlb = joblib.load(paths.get("tag_binarizer"))

    y_cat_pred = cat.predict(X_te)
    acc = accuracy_score(y_cat_te, y_cat_pred)
    cat_report = classification_report(y_cat_te, y_cat_pred, zero_division=0, output_dict=True)

    Y_te = mlb.transform(y_tags_te)
    Y_pred = tags.predict(X_te)
    f1_macro = f1_score(Y_te, Y_pred, average="macro", zero_division=0)
    tag_report = classification_report(Y_te, Y_pred, target_names=mlb.classes_, zero_division=0, output_dict=True)

    print("=== Category ===")
    print(f"Accuracy: {acc:.3f}")
    print(classification_report(y_cat_te, y_cat_pred, zero_division=0))
    print("\n=== Tags ===")
    print(f"Macro-F1: {f1_macro:.3f}")
    print(classification_report(Y_te, Y_pred, target_names=mlb.classes_, zero_division=0))

    metrics_dir = Path(paths.get("metrics_dir", "models/metrics"))
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        "category": {"accuracy": acc, "report": cat_report},
        "tags": {"f1_macro": f1_macro, "report": tag_report},
    }
    with open(metrics_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"Metrics saved to {metrics_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
