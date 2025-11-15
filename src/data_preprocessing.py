from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Tuple, Dict, Any

import numpy as np
import pandas as pd
import yaml

from src.utils import ensure_dir, get_logger

logger = get_logger()


# ---------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------
def _hhmm_to_minutes(s: str | float | int) -> float:
    """
    Convert a HH:MM string (or similar) into minutes after midnight.

    Returns NaN if the value cannot be parsed.
    """
    if pd.isna(s):
        return np.nan

    # Convert to string and try strict %H:%M parse
    t = pd.to_datetime(str(s), format="%H:%M", errors="coerce")
    if pd.isna(t):
        return np.nan

    return t.hour * 60 + t.minute


def _sleep_duration_minutes(row: pd.Series) -> float:
    """
    Compute sleep duration (in minutes) across midnight if needed.

    Expects the row to contain:
        - 'sleep_time_minutes'
        - 'wake_time_minutes'
    """
    st = row.get("sleep_time_minutes")
    wt = row.get("wake_time_minutes")

    if pd.isna(st) or pd.isna(wt):
        return np.nan

    # Use modulo to handle crossing midnight
    return (wt - st) % (24 * 60)


# ---------------------------------------------------------------------
# Config and loading
# ---------------------------------------------------------------------
def load_config(cfg_path: str | Path = "config.yaml") -> Dict[str, Any]:
    """
    Load YAML configuration file.

    Parameters
    ----------
    cfg_path : str or Path
        Path to the YAML config file.

    Returns
    -------
    dict
        Parsed configuration dictionary.
    """
    cfg_path = Path(cfg_path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    logger.info(f"Loading config from {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f)

    return cfg


def load_from_sqlite(cfg: Dict[str, Any]) -> pd.DataFrame:
    """
    Load a table from a SQLite database as defined in the config.

    Expects config keys:
        cfg["data"]["sqlite_db_path"]
        cfg["data"]["table_name"]
    """
    data_cfg = cfg.get("data", {})
    db = data_cfg.get("sqlite_db_path")
    table = data_cfg.get("table_name")

    if not db or not table:
        raise KeyError(
            "Config must contain data.sqlite_db_path and data.table_name"
        )

    db_path = Path(db)
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite DB not found: {db_path}")

    logger.info(f"Loading from SQLite: {db_path} table={table}")

    # Context manager ensures connection is closed
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query(f'SELECT * FROM "{table}";', conn)

    logger.info(f"Loaded dataframe from SQLite with shape {df.shape}")
    return df


# ---------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------
def engineer_features(df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    """
    Apply domain-specific feature engineering steps.

    - Coerce numeric columns and target to numeric
    - Create sleep_time_minutes, wake_time_minutes, sleep_duration_minutes
    - Create class_size and male_ratio
    """
    X = df.copy()

    features_cfg = cfg.get("features", {})
    data_cfg = cfg.get("data", {})
    num_cols = features_cfg.get("numerics", [])

    target_col = data_cfg.get("target", "final_test")

    # Coerce numeric columns and target (if present)
    for col in list(num_cols) + [target_col]:
        if col in X.columns:
            X[col] = pd.to_numeric(X[col], errors="coerce")

    eng_cfg = cfg.get("engineering", {})

    # ----- Time-based features -----
    if eng_cfg.get("make_sleep_minutes", True):
        if "sleep_time" in X.columns:
            X["sleep_time_minutes"] = X["sleep_time"].map(_hhmm_to_minutes)
        if "wake_time" in X.columns:
            X["wake_time_minutes"] = X["wake_time"].map(_hhmm_to_minutes)

        if {"sleep_time_minutes", "wake_time_minutes"}.issubset(X.columns):
            X["sleep_duration_minutes"] = X.apply(
                _sleep_duration_minutes, axis=1
            )

    # ----- Class composition features -----
    if eng_cfg.get("make_class_features", True) and {
        "n_male",
        "n_female",
    }.issubset(X.columns):
        X["class_size"] = X["n_male"].fillna(0) + X["n_female"].fillna(0)
        X["male_ratio"] = np.where(
            X["class_size"] > 0,
            X["n_male"] / X["class_size"],
            np.nan,
        )

    logger.info(f"After engineering, shape={X.shape}")
    return X


# ---------------------------------------------------------------------
# Cleaning and encoding
# ---------------------------------------------------------------------
def clean_and_encode(df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    """
    Handle missing values and one-hot encode categorical variables.

    - Numeric columns: fill NaNs with median
    - Categorical columns: fill NaNs with mode
    - One-hot encode selected categoricals (from config) that are present
    """
    X = df.copy()

    # Determine numeric and categorical columns from the data itself
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()

    # Fill numeric missing values with median
    for c in num_cols:
        if X[c].isna().any():
            median_val = X[c].median()
            X[c] = X[c].fillna(median_val)

    # Fill categorical missing values with mode
    for c in cat_cols:
        if X[c].isna().any():
            mode_series = X[c].mode()
            if not mode_series.empty:
                X[c] = X[c].fillna(mode_series.iloc[0])

    # One-hot encode selected categoricals (only those present)
    wanted_cats = cfg.get("features", {}).get("categoricals", [])
    present_cats = [c for c in wanted_cats if c in X.columns]

    if present_cats:
        X = pd.get_dummies(X, columns=present_cats, drop_first=True)

    logger.info(f"After cleaning & encoding, shape={X.shape}")
    return X


# ---------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------
def build_processed_dataset(cfg_path: str | Path = "config.yaml") -> pd.DataFrame:
    """
    High-level helper: load config, load raw data, engineer features,
    clean & encode, then save a processed CSV.

    Returns the processed DataFrame.
    """
    cfg = load_config(cfg_path)

    raw = load_from_sqlite(cfg)
    engineered = engineer_features(raw, cfg)
    processed = clean_and_encode(engineered, cfg)

    out_csv = cfg.get("paths", {}).get("processed_csv", "artifacts/processed.csv")
    out_path = Path(out_csv)

    ensure_dir(out_path.parent)
    processed.to_csv(out_path, index=False)

    logger.info(
        f"Saved processed CSV to {out_path} with shape {processed.shape}"
    )
    return processed
