from __future__ import annotations
from typing import Dict, Tuple
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

VectorizerParams = Dict[str, object]
ModelParams = Dict[str, object]

def build_vectorizer(params: VectorizerParams):
    p = params.copy()
    ngram_range = tuple(p.pop("ngram_range", (1,1)))  # type: ignore
    return TfidfVectorizer(ngram_range=ngram_range, **p)

def build_category_pipeline(vec_params: VectorizerParams, model_params: ModelParams) -> Pipeline:
    vec = build_vectorizer(vec_params)
    clf = LogisticRegression(**model_params)
    return Pipeline([
        ("tfidf", vec),
        ("clf", clf)
    ])

def build_tags_pipeline(vec_params: VectorizerParams, model_params: ModelParams) -> Pipeline:
    vec = build_vectorizer(vec_params)
    base = LogisticRegression(**model_params)
    return Pipeline([
        ("tfidf", vec),
        ("ovr", OneVsRestClassifier(base))
    ])
