# src/trainers.py
from __future__ import annotations
from typing import Dict, Any, Tuple
import os, json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

try:
    from xgboost import XGBRegressor
except Exception:
    XGBRegressor = None

from .preprocessing import build_preprocessor
from .feature_engineering import engineer


def _maybe_mkdirs(paths_cfg: dict):
    for k in ("artifacts_dir", "model_dir", "report_dir"):
        os.makedirs(paths_cfg[k], exist_ok=True)


def _make_model(name: str):
    if name == "linear":
        return LinearRegression()
    if name == "rf":
        return RandomForestRegressor(n_estimators=400, n_jobs=-1, random_state=42)
    if name == "xgb":
        if XGBRegressor is None:
            # fallback to GBDT if xgboost unavailable
            return GradientBoostingRegressor(random_state=42)
        return XGBRegressor(
            n_estimators=600,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            random_state=42,
        )
    raise ValueError(f"Unknown model key: {name}")


def _normalize_names_to_str(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure all column names are plain strings and unique."""
    df = df.copy()
    df.columns = df.columns.map(str)
    # if the SQLite table had duplicate column names, drop later duplicates
    df = df.loc[:, ~df.columns.duplicated()]
    return df


def train_pipeline(df: pd.DataFrame, cfg: Dict[str, Any]) -> Tuple[pd.DataFrame, dict]:
    paths = cfg["paths"]
    _maybe_mkdirs(paths)

    # --- normalize config keys that represent column names ---
    target = str(cfg["data"]["target"])
    cats = [str(c) for c in cfg.get("features", {}).get("categoricals", [])]
    nums = [str(c) for c in cfg.get("features", {}).get("numerics", [])]
    test_size = float(cfg["data"]["test_size"])
    random_state = int(cfg["data"]["random_state"])

    # --- feature engineering + normalize names ---
    df = engineer(df, cfg.get("engineering", {}))
    df = _normalize_names_to_str(df)

    # --- ensure target exists and is numeric ---
    if target not in df.columns:
        raise KeyError(f"Target column '{target}' not found in dataframe columns: {list(df.columns)}")
    # coerce y to numeric (strings -> numbers if possible)
    df[target] = pd.to_numeric(df[target], errors="coerce")

    # drop rows with missing target
    df = df.dropna(subset=[target]).reset_index(drop=True)

    # --- split X/y (also normalize X names just in case) ---
    X = df.drop(columns=[target])
    y = df[target]
    X.columns = X.columns.map(str)

    # --- build preprocessor (build_preprocessor also normalizes internally) ---
    pre, num_cols, cat_cols = build_preprocessor(df, target, cats, nums)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # --- choose models to train based on flags ---
    to_train = []
    if cfg["models"].get("train_linear", True):
        to_train.append(("linear", "linear_regression"))
    if cfg["models"].get("train_random_forest", True):
        to_train.append(("rf", "random_forest"))
    if cfg["models"].get("train_xgboost", True):
        to_train.append(("xgb", "xgboost"))

    rows = []
    for key, save_name in to_train:
        model = _make_model(key)
        pipe = Pipeline([("prep", pre), ("model", model)])

        # Use CV on the training split
        cv_scores = cross_val_score(
            pipe, X_train, y_train, cv=5, scoring="r2"
        )

        # Fit & evaluate
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        r2 = r2_score(y_test, preds)
        rmse = mean_squared_error(y_test, preds, squared=False)
        mae = mean_absolute_error(y_test, preds)

        rows.append(
            {
                "model": save_name,
                "cv_r2_mean": float(np.mean(cv_scores)),
                "cv_r2_std": float(np.std(cv_scores)),
                "test_r2": float(r2),
                "test_rmse": float(rmse),
                "test_mae": float(mae),
            }
        )

        # persist pipeline (preprocessor + model)
        import joblib
        joblib.dump(pipe, os.path.join(paths["model_dir"], f"{save_name}.joblib"))

    metrics = pd.DataFrame(rows).sort_values("test_r2", ascending=False)
    metrics_path = os.path.join(paths["report_dir"], "metrics.csv")
    meta_path = os.path.join(paths["report_dir"], "meta.json")

    metrics.to_csv(metrics_path, index=False)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "numeric_cols": num_cols,
                "categorical_cols": cat_cols,
                "n_samples": int(len(df)),
                "target": target,
            },
            f,
            indent=2,
        )

    # (optional) save processed training set snapshot
    if "processed_csv" in paths and paths["processed_csv"]:
        df.to_csv(paths["processed_csv"], index=False)

    return metrics, {"num_cols": num_cols, "cat_cols": cat_cols}
