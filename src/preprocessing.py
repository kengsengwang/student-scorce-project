from __future__ import annotations
import pandas as pd
import numpy as np
from typing import List, Tuple
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def intersect(existing: List[str], df_cols) -> List[str]:
    return [c for c in existing if c in df_cols]

def build_preprocessor(
    df: pd.DataFrame, target: str, categoricals: List[str], numerics: List[str]
) -> Tuple[ColumnTransformer, list, list]:
    X_cols = [c for c in df.columns if c != target]
    cats = intersect(categoricals, X_cols)
    nums = intersect(numerics, X_cols)

    # Anything not declared falls back by dtype
    auto_nums = df[X_cols].select_dtypes(include=[np.number]).columns.difference(nums).tolist()
    auto_cats = df[X_cols].select_dtypes(exclude=[np.number]).columns.difference(cats).tolist()
    nums = nums + auto_nums
    cats = cats + auto_cats

    num_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler())
    ])

    cat_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore"))
    ])

    pre = ColumnTransformer(
        transformers=[("num", num_pipe, nums), ("cat", cat_pipe, cats)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return pre, nums, cats
