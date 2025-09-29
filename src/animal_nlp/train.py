from __future__ import annotations
import argparse, random, numpy as np, joblib, json, pandas as pd
from collections import Counter
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from .config import load_config
from .data import load_dataset, split_xy, make_text_normalizer, apply_tag_processing
from .model import build_category_pipeline, build_tags_pipeline


def filter_tags_for_training(tag_lists: list[list[str]], min_freq: int) -> tuple[list[list[str]], set[str], set[str]]:
    tag_lists = [list(tags) for tags in tag_lists]
    dropped: set[str] = set()
    if min_freq <= 1:
        return tag_lists, dropped, set()

    counter = Counter()
    for tags in tag_lists:
        counter.update(tags)

    keep: set[str] = {tag for tag, count in counter.items() if count >= min_freq}
    filtered: list[list[str]] = []

    for tags in tag_lists:
        new_tags = [t for t in tags if t in keep]
        if not new_tags and tags:
            chosen = max(tags, key=lambda x: counter.get(x, 0))
            new_tags = [chosen]
            keep.add(chosen)
        dropped.update(t for t in tags if t not in new_tags and t not in keep)
        filtered.append(new_tags)

    return filtered, dropped, keep


def run_cross_validation(
    X: np.ndarray,
    y_cat: np.ndarray,
    y_tags: np.ndarray,
    cfg,
    vec_params: dict,
    cat_params: dict,
    tag_params: dict,
    min_freq: int,
    models_dir: Path,
):
    val_cfg = getattr(cfg, "validation", {})
    if not val_cfg or not val_cfg.get("enabled", False):
        return None

    n_splits = max(2, int(val_cfg.get("n_splits", 5)))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=cfg.random_seed)

    y_tags_array = np.array([list(tags) for tags in y_tags], dtype=object)

    category_scores: list[float] = []
    tag_scores: list[float] = []
    fold_details: list[dict] = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y_cat), start=1):
        X_train_fold = X[train_idx]
        y_cat_train_fold = y_cat[train_idx]
        y_tags_train_fold = [list(y_tags_array[i]) for i in train_idx]

        X_val_fold = X[val_idx]
        y_cat_val_fold = y_cat[val_idx]
        y_tags_val_fold = [list(y_tags_array[i]) for i in val_idx]

        y_tags_train_filtered, _, _ = filter_tags_for_training(y_tags_train_fold, min_freq)

        cat_pipe_cv = build_category_pipeline(vec_params, cat_params)
        cat_pipe_cv.fit(X_train_fold, y_cat_train_fold)
        y_cat_val_pred = cat_pipe_cv.predict(X_val_fold)
        acc = accuracy_score(y_cat_val_fold, y_cat_val_pred)
        category_scores.append(float(acc))

        mlb_cv = MultiLabelBinarizer()
        Y_train_fold = mlb_cv.fit_transform(y_tags_train_filtered)
        tags_pipe_cv = build_tags_pipeline(vec_params, tag_params)
        tags_pipe_cv.fit(X_train_fold, Y_train_fold)

        Y_val_fold = mlb_cv.transform(y_tags_val_fold)
        Y_val_pred = tags_pipe_cv.predict(X_val_fold)
        tag_f1 = f1_score(Y_val_fold, Y_val_pred, average="macro", zero_division=0)
        tag_scores.append(float(tag_f1))

        fold_details.append({
            "fold": fold_idx,
            "train_size": int(len(train_idx)),
            "val_size": int(len(val_idx)),
            "category_accuracy": float(acc),
            "tag_macro_f1": float(tag_f1),
            "tag_classes": len(mlb_cv.classes_),
        })

    validation_summary = {
        "enabled": True,
        "n_splits": n_splits,
        "category": {
            "per_fold": category_scores,
            "mean": float(np.mean(category_scores)),
            "std": float(np.std(category_scores)),
        },
        "tags": {
            "per_fold": tag_scores,
            "mean": float(np.mean(tag_scores)),
            "std": float(np.std(tag_scores)),
        },
        "folds": fold_details,
    }

    metrics_dir = models_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with open(metrics_dir / "validation.json", "w", encoding="utf-8") as f:
        json.dump(validation_summary, f, ensure_ascii=False, indent=2)

    print("Validation (StratifiedKFold) summary:")
    print(f"  Category accuracy mean={validation_summary['category']['mean']:.3f} std={validation_summary['category']['std']:.3f}")
    print(f"  Tag macro-F1 mean={validation_summary['tags']['mean']:.3f} std={validation_summary['tags']['std']:.3f}")

    return validation_summary


def main():
    ap = argparse.ArgumentParser(description="Train category and tag models")
    ap.add_argument("--config", default="configs/default.yaml", help="Path to YAML config")
    ap.add_argument("--out", default=None, help="Optional override output models dir")
    args = ap.parse_args()

    cfg = load_config(args.config)
    random.seed(cfg.random_seed); np.random.seed(cfg.random_seed)

    paths = cfg.paths
    models_dir = Path(args.out or paths.get("models_dir", "models"))
    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / "metrics").mkdir(exist_ok=True)

    df = load_dataset(paths.get("data_csv"))
    norm_cfg = cfg.text.get("normalize", {})
    normalizer = make_text_normalizer(lower=norm_cfg.get("lower", True), strip=norm_cfg.get("strip", True))
    df["caption"] = df["caption"].map(normalizer)

    df["tags_original"] = df["tags"].apply(lambda tags: list(tags))
    tag_proc_cfg = cfg.tag_processing
    processed_tags = apply_tag_processing(
        df["tags_original"],
        normalize_case=tag_proc_cfg.get("normalize_case", True),
        mapping=tag_proc_cfg.get("mapping", {})
    )
    df["tags_processed"] = [list(tags) for tags in processed_tags]
    df["tags"] = df["tags_processed"]

    X, y_cat, y_tags = split_xy(df)
    y_tags_raw = df["tags_original"].values

    vec_params = cfg.text.get("vectorizer", {}).get("params", {})
    cat_params = cfg.training.get("category_model", {}).get("params", {})
    tag_params = cfg.training.get("tag_model", {}).get("params", {})
    min_freq = int(cfg.training.get("tag_min_freq", 1))

    validation_summary = run_cross_validation(
        X,
        y_cat,
        y_tags,
        cfg,
        vec_params,
        cat_params,
        tag_params,
        min_freq,
        models_dir,
    )

    # Tag processing mapping / normalization
    stratify = y_cat if cfg.training.get("stratify", True) else None
    X_tr, X_te, y_cat_tr, y_cat_te, y_tags_tr, y_tags_te, y_tags_raw_tr, y_tags_raw_te = train_test_split(
        X, y_cat, y_tags, y_tags_raw,
        test_size=cfg.training.get("test_size", 0.2),
        random_state=cfg.random_seed,
        stratify=stratify
    )

    y_tags_tr = [list(tags) for tags in y_tags_tr]
    y_tags_te = [list(tags) for tags in y_tags_te]
    y_tags_raw_tr = [list(tags) for tags in y_tags_raw_tr]
    y_tags_raw_te = [list(tags) for tags in y_tags_raw_te]
    y_tags_tr_before_filter = [list(tags) for tags in y_tags_tr]

    # Rare tag filtering
    y_tags_tr_filtered, dropped, _ = filter_tags_for_training(y_tags_tr, min_freq)
    y_tags_tr = y_tags_tr_filtered

    cat_pipe = build_category_pipeline(vec_params, cat_params)
    cat_pipe.fit(X_tr, y_cat_tr)

    mlb = MultiLabelBinarizer()
    Y_tr = mlb.fit_transform(y_tags_tr)

    tags_pipe = build_tags_pipeline(vec_params, tag_params)
    tags_pipe.fit(X_tr, Y_tr)

    splits_dir = models_dir / "splits"
    splits_dir.mkdir(exist_ok=True)

    def _serialize_tags(tags):
        return ";".join(str(t) for t in tags) if tags else ""

    train_records = []
    for cap, cat, raw_tags, before, final in zip(X_tr, y_cat_tr, y_tags_raw_tr, y_tags_tr_before_filter, y_tags_tr):
        train_records.append({
            "caption": cap,
            "category": cat,
            "tags_raw": _serialize_tags(raw_tags),
            "tags_before_filter": _serialize_tags(before),
            "tags_final": _serialize_tags(final),
            "tag_count_final": len(final),
        })
    pd.DataFrame(train_records).to_csv(splits_dir / "train.csv", index=False)

    test_records = []
    for cap, cat, raw_tags, processed in zip(X_te, y_cat_te, y_tags_raw_te, y_tags_te):
        test_records.append({
            "caption": cap,
            "category": cat,
            "tags_raw": _serialize_tags(raw_tags),
            "tags_processed": _serialize_tags(processed),
            "tag_count_processed": len(processed),
        })
    pd.DataFrame(test_records).to_csv(splits_dir / "test.csv", index=False)

    tag_positive_train = int(sum(len(tags) for tags in y_tags_tr))
    tag_positive_test = int(sum(len(tags) for tags in y_tags_te))
    print(f"Tag positives -> train: {tag_positive_train}, test: {tag_positive_test}")
    if tag_positive_test == 0:
        print("WARNING: No tag positives remained in test split after preprocessing. Consider adjusting split or data.")

    # Save artifacts
    joblib.dump(cat_pipe, models_dir / Path(paths.get("category_model")).name)
    joblib.dump(tags_pipe, models_dir / Path(paths.get("tag_model")).name)
    joblib.dump(mlb, models_dir / Path(paths.get("tag_binarizer")).name)

    meta = {
        "n_train": len(X_tr),
        "n_test": len(X_te),
        "classes_category": sorted(set(y_cat_tr)),
        "n_tags": len(mlb.classes_),
        "tag_min_freq": cfg.training.get("tag_min_freq", 1),
        "tags_after_filter": list(mlb.classes_),
        "tag_positive_train": tag_positive_train,
        "tag_positive_test": tag_positive_test,
        "tags_dropped_min_freq": sorted(dropped),
        "tag_mapping_applied": bool(tag_proc_cfg.get("mapping")),
    }
    if validation_summary:
        meta["validation"] = {
            "enabled": True,
            "n_splits": validation_summary.get("n_splits"),
            "category": {
                "mean": validation_summary["category"].get("mean"),
                "std": validation_summary["category"].get("std"),
            },
            "tags": {
                "mean": validation_summary["tags"].get("mean"),
                "std": validation_summary["tags"].get("std"),
            },
        }
    else:
        meta["validation"] = {"enabled": False}
    with open(models_dir / "training_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"Training complete. Artifacts in {models_dir}")


if __name__ == "__main__":
    main()
