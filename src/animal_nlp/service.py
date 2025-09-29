from __future__ import annotations
from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib, numpy as np
from .config import load_config

app = FastAPI(title="Animal NLP Service", version="0.2.0")

class PredictRequest(BaseModel):
    caption: str = Field(..., description="Posting caption")
    top_k: int | None = Field(None, ge=1, le=20)
    return_scores: bool = Field(False, description="Return per-tag scores")

class PredictResponse(BaseModel):
    category: str
    tags: list[str]
    scores: dict[str, float] | None = None
    applied_strategy: str | None = None

_ARTIFACTS = {}

def get_models():
    if _ARTIFACTS:
        return _ARTIFACTS
    cfg = load_config("configs/default.yaml")
    paths = cfg.paths
    cat = joblib.load(paths.get("category_model"))
    tag = joblib.load(paths.get("tag_model"))
    mlb = joblib.load(paths.get("tag_binarizer"))
    _ARTIFACTS.update({"cfg": cfg, "cat": cat, "tags": tag, "mlb": mlb})
    return _ARTIFACTS

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    m = get_models()
    cfg = m["cfg"]
    pred_cfg = cfg.prediction
    top_k = req.top_k or pred_cfg.get("top_k_tags", 5)
    category = m["cat"].predict([req.caption])[0]

    tag_model = m["tags"]
    if hasattr(tag_model, "decision_function"):
        scores = tag_model.decision_function([req.caption])[0]
    else:
        scores = tag_model.predict_proba([req.caption])[0]
    order = np.argsort(scores)[::-1]
    strategy = pred_cfg.get("strategy", "top_k")
    min_score = float(pred_cfg.get("min_score", 0.0))
    if strategy == "min_score_then_top_k":
        kept = [i for i in order if scores[i] >= min_score]
        if not kept:
            kept = order[:1].tolist()
        idx = kept[:top_k]
    else:
        idx = order[:top_k]
    tags = [m["mlb"].classes_[i] for i in idx]
    resp = PredictResponse(category=category, tags=tags, applied_strategy=strategy)
    if req.return_scores:
        resp.scores = {m["mlb"].classes_[i]: float(scores[i]) for i in idx}
    return resp
