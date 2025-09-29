from __future__ import annotations
import argparse, joblib, numpy as np, json
from .config import load_config

def main():
    ap = argparse.ArgumentParser(description="Predict category + suggest tags for a caption")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--text", required=True, help="Caption text")
    ap.add_argument("--top_k", type=int, default=None, help="Top-K tags (override config)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    paths = cfg.paths
    top_k = args.top_k or cfg.prediction.get("top_k_tags", 5)

    cat = joblib.load(paths.get("category_model"))
    tags = joblib.load(paths.get("tag_model"))
    mlb = joblib.load(paths.get("tag_binarizer"))

    category = cat.predict([args.text])[0]

    # Get raw scores
    if hasattr(tags, "decision_function"):
        scores = tags.decision_function([args.text])[0]
    else:
        scores = tags.predict_proba([args.text])[0]

    # Adaptive strategy
    pred_cfg = cfg.prediction
    strategy = pred_cfg.get("strategy", "top_k")
    min_score = float(pred_cfg.get("min_score", 0.0))
    order = np.argsort(scores)[::-1]
    if strategy == "min_score_then_top_k":
        kept = [i for i in order if scores[i] >= min_score]
        if not kept:  # fallback to at least one
            kept = order[:1].tolist()
        idx = kept[:top_k]
    else:  # plain top_k
        idx = order[:top_k]
    suggested = [mlb.classes_[i] for i in idx]

    result = {"category": category, "tags": suggested}
    print(json.dumps(result, ensure_ascii=False))

if __name__ == "__main__":
    main()
