# src/model_training.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import yaml


# ---------------- Dataclasses ----------------
@dataclass
class Paths:
    processed_csv: Path
    model_dir: Path
    report_dir: Path


@dataclass
class DataCfg:
    target: str
    test_size: float
    random_state: int


# ---------------- Config Loaders ----------------
def _load_cfg(config_path: str | Path) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f)
    return cfg


def _paths_from_cfg(cfg: Dict[str, Any]) -> Paths:
    p = cfg["paths"]
    return Paths(
        processed_csv=Path(p["processed_csv"]),
        model_dir=Path(p["model_dir"]),
        report_dir=Path(p["report_dir"]),
    )


def _data_from_cfg(cfg: Dict[str, Any]) -> DataCfg:
    d = cfg["data"]
    return DataCfg(
        target=str(d["target"]),
        test_size=float(d["test_size"]),
        random_state=int(d["random_state"]),
    )


# ---------------- Helpers ----------------
def _read_processed(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    drop_cols: List[str] = [c for c in df.columns if c.lower().startswith("unnamed")]
    if drop_cols:
        df = df.drop(columns=drop_cols)
    return df


def _split_Xy(df: pd.DataFrame, target: str) -> Tuple[pd.DataFrame, pd.Series]:
    y: pd.Series = df[target]
    X: pd.DataFrame = df.drop(columns=[target], errors="ignore")
    return X, y


def _make_preprocessor() -> ColumnTransformer:
    """Create preprocessing pipeline with imputers and one-hot encoder."""
    oh_kwargs: Dict[str, Any] = {"handle_unknown": "ignore"}
    try:
        OneHotEncoder(sparse_output=False, **oh_kwargs)
        sparse_args: Dict[str, Any] = {"sparse_output": False}
    except TypeError:
        sparse_args = {"sparse": False}

    num_sel = make_column_selector(dtype_include=np.number)
    cat_sel = make_column_selector(dtype_exclude=np.number)

    pre = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_sel),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("oh", OneHotEncoder(**oh_kwargs, **sparse_args)),
                    ]
                ),
                cat_sel,
            ),
        ],
        remainder="drop",
        n_jobs=None,
        verbose_feature_names_out=False,
    )
    return pre


# ---------------- Model Zoo (Regression) ----------------
def _model_zoo(random_state: int) -> Dict[str, Pipeline]:
    pre = _make_preprocessor()
    models: Dict[str, Pipeline] = {
        "lr": Pipeline(
            steps=[
                ("pre", pre),
                ("reg", LinearRegression()),
            ]
        ),
        "rf": Pipeline(
            steps=[
                ("pre", pre),
                (
                    "reg",
                    RandomForestRegressor(
                        n_estimators=400, random_state=random_state, n_jobs=-1
                    ),
                ),
            ]
        ),
    }
    return models


# ---------------- Core Training ----------------
def _ensure_dirs(paths: Paths) -> None:
    paths.model_dir.mkdir(parents=True, exist_ok=True)
    paths.report_dir.mkdir(parents=True, exist_ok=True)


def _train_and_report(
    name: str,
    pipe: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    data_cfg: DataCfg,
    paths: Paths,
) -> None:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=data_cfg.test_size, random_state=data_cfg.random_state
    )

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    # Older sklearn may not support squared=False; compute RMSE manually
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    model_path = paths.model_dir / f"{name}.joblib"
    joblib.dump(pipe, model_path)

    report = f"Model: {name}\nMAE={mae:.3f}\nRMSE={rmse:.3f}\nR2={r2:.4f}\n"
    (paths.report_dir / f"{name}_report.txt").write_text(report, encoding="utf-8")

    print(f"[INFO] Saved model -> {model_path}")
    print(f"[INFO] {report}")


# ---------------- Public API for main.py ----------------
def train_all(config_path: str) -> None:
    """Train all regression models and save artifacts."""
    cfg = _load_cfg(config_path)
    paths = _paths_from_cfg(cfg)
    data_cfg = _data_from_cfg(cfg)
    _ensure_dirs(paths)

    df = _read_processed(paths.processed_csv)
    X, y = _split_Xy(df, data_cfg.target)

    for name, pipe in _model_zoo(data_cfg.random_state).items():
        _train_and_report(name, pipe, X, y, data_cfg, paths)


def train_single(model_key: str, config_path: str) -> None:
    """Train one model: 'lr' or 'rf'."""
    cfg = _load_cfg(config_path)
    paths = _paths_from_cfg(cfg)
    data_cfg = _data_from_cfg(cfg)
    _ensure_dirs(paths)

    df = _read_processed(paths.processed_csv)
    X, y = _split_Xy(df, data_cfg.target)

    zoo = _model_zoo(data_cfg.random_state)
    if model_key not in zoo:
        raise ValueError(f"Unknown model key '{model_key}'. Use one of: {list(zoo)}")

    _train_and_report(model_key, zoo[model_key], X, y, data_cfg, paths)


def predict_with_saved(
    model_stem: str, config_path: str, out_csv: str | None = None
) -> Path:
    """Load a saved regression model and predict on the processed dataset."""
    cfg = _load_cfg(config_path)
    paths = _paths_from_cfg(cfg)
    data_cfg = _data_from_cfg(cfg)

    model_path = paths.model_dir / f"{model_stem}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    df = _read_processed(paths.processed_csv)
    X, y = _split_Xy(df, data_cfg.target)

    pipe: Pipeline = joblib.load(model_path)
    preds = pipe.predict(X)

    out = Path(out_csv) if out_csv else paths.report_dir / f"{model_stem}_predictions.csv"
    pd.DataFrame({"prediction": preds}).to_csv(out, index=False)
    print(f"[INFO] Wrote predictions -> {out}")
    return out
