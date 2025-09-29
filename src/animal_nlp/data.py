from __future__ import annotations
import pandas as pd
from typing import Iterable, Callable, List

def load_dataset(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # normalize tags to list (semicolon separated, may have different cases)
    df["tags"] = df["tags"].fillna("").apply(
        lambda s: [t.strip() for t in str(s).replace(",",";").split(";") if t.strip()]
    )
    return df

def make_text_normalizer(lower: bool = True, strip: bool = True) -> Callable[[str], str]:
    def _norm(s: str) -> str:
        if not isinstance(s, str):
            s = str(s)
        if strip:
            s = s.strip()
        if lower:
            s = s.lower()
        return s
    return _norm

def split_xy(df: pd.DataFrame):
    X = df["caption"].astype(str).values
    y_cat = df["category"].astype(str).values
    y_tags = df["tags"].values
    return X, y_cat, y_tags


def apply_tag_processing(tag_rows: Iterable[Iterable[str]], *, normalize_case: bool = True, mapping: dict | None = None) -> List[List[str]]:
    mapping = mapping or {}
    processed: List[List[str]] = []
    for tags in tag_rows:
        row: List[str] = []
        for tag in tags or []:
            t = tag.lower() if normalize_case else tag
            t = mapping.get(t, t)
            if t:
                row.append(t)
        processed.append(row)
    return processed
