from __future__ import annotations
import pandas as pd
import numpy as np

def _time_to_minutes(series: pd.Series) -> pd.Series:
    # expects HH:MM; returns NaN if parse fails
    parts = series.astype(str).str.extract(r'(?P<h>\d{1,2}):(?P<m>\d{2})')
    mins = parts.astype(float).assign(w=lambda d: d["h"]*60 + d["m"])["w"]
    return mins

def make_sleep_minutes(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    cols = {"sleep_time", "wake_time"}
    if cols.issubset(df.columns):
        st = _time_to_minutes(df["sleep_time"])
        wt = _time_to_minutes(df["wake_time"])
        df["sleep_minutes"] = st
        df["wake_minutes"] = wt
        df["time_in_bed_h"] = ((wt - st) % (24*60)) / 60.0
    return df

def make_class_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # examples; only created if source columns exist
    if {"hours_per_week", "attendance_rate"}.issubset(df.columns):
        df["hrs_x_attend"] = df["hours_per_week"] * df["attendance_rate"]
    if {"n_male","n_female","number_of_siblings"}.issubset(df.columns):
        df["class_size"] = df["n_male"] + df["n_female"]
        df["siblings_ratio"] = df["number_of_siblings"] / (df["class_size"].replace(0, np.nan))
    return df

def engineer(df: pd.DataFrame, engineering_cfg: dict) -> pd.DataFrame:
    if engineering_cfg.get("make_sleep_minutes", True):
        df = make_sleep_minutes(df)
    if engineering_cfg.get("make_class_features", True):
        df = make_class_features(df)
    return df
