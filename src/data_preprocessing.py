import pandas as pd
import numpy as np
import sqlite3
from pathlib import Path
from typing import Tuple, Dict, Any
import yaml

from src.utils import ensure_dir, get_logger

logger = get_logger()

def _hhmm_to_minutes(s: str | float | int) -> float:
    if pd.isna(s):
        return np.nan
    try:
        t = pd.to_datetime(str(s), format="%H:%M", errors="coerce")
        if pd.isna(t):
            return np.nan
        return t.hour*60 + t.minute
    except Exception:
        return np.nan

def _sleep_duration_minutes(row: pd.Series) -> float:
    st, wt = row.get("sleep_time_minutes"), row.get("wake_time_minutes")
    if pd.isna(st) or pd.isna(wt):
        return np.nan
    return (wt - st) % (24*60)

def load_config(cfg_path: str = "config.yaml") -> Dict[str, Any]:
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def load_from_sqlite(cfg: Dict[str, Any]) -> pd.DataFrame:
    db = cfg["data"]["sqlite_db_path"]
    table = cfg["data"]["table_name"]
    logger.info(f"Loading from SQLite: {db} table={table}")
    conn = sqlite3.connect(db)
    try:
        df = pd.read_sql_query(f"SELECT * FROM [{table}];", conn)
    finally:
        conn.close()
    logger.info(f"Loaded shape: {df.shape}")
    return df

def engineer_features(df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    X = df.copy()
    eng = cfg.get("engineering", {})
    num_cols = cfg["features"]["numerics"]
    # Make numeric coercions
    for c in num_cols + ["final_test"]:
        if c in X.columns:
            X[c] = pd.to_numeric(X[c], errors="coerce")

    # time-based features
    if eng.get("make_sleep_minutes", True):
        if "sleep_time" in X.columns:
            X["sleep_time_minutes"] = X["sleep_time"].map(_hhmm_to_minutes)
        if "wake_time" in X.columns:
            X["wake_time_minutes"] = X["wake_time"].map(_hhmm_to_minutes)
        if {"sleep_time_minutes","wake_time_minutes"}.issubset(X.columns):
            X["sleep_duration_minutes"] = X.apply(_sleep_duration_minutes, axis=1)

    # class composition
    if eng.get("make_class_features", True) and {"n_male","n_female"}.issubset(X.columns):
        X["class_size"] = X["n_male"].fillna(0) + X["n_female"].fillna(0)
        X["male_ratio"] = np.where(X["class_size"]>0, X["n_male"]/X["class_size"], np.nan)

    return X

def clean_and_encode(df: pd.DataFrame, cfg: Dict[str, Any]) -> pd.DataFrame:
    X = df.copy()
    # Missing values
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()

    for c in num_cols:
        X[c] = X[c].fillna(X[c].median())
    for c in cat_cols:
        if X[c].isna().any():
            X[c] = X[c].fillna(X[c].mode().iloc[0])

    # One-hot encode selected categoricals (only those present)
    wanted = cfg["features"]["categoricals"]
    present = [c for c in wanted if c in X.columns]
    X = pd.get_dummies(X, columns=present, drop_first=True)

    return X

def build_processed_dataset(cfg_path: str = "config.yaml") -> pd.DataFrame:
    cfg = load_config(cfg_path)
    raw = load_from_sqlite(cfg)
    eng = engineer_features(raw, cfg)
    processed = clean_and_encode(eng, cfg)

    # Save processed csv for quick access
    out_csv = cfg["paths"]["processed_csv"]
    ensure_dir(Path(out_csv).parent)
    processed.to_csv(out_csv, index=False)
    logger.info(f"Saved processed CSV to {out_csv}, shape={processed.shape}")
    return processed