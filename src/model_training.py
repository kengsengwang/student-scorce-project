import argparse
from pathlib import Path
import yaml
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from src.utils import ensure_dir, get_logger, save_joblib, save_json
from src.evaluate_model import regression_metrics
from src.data_preprocessing import build_processed_dataset, load_config

logger = get_logger()

def maybe_import_xgb():
    try:
        from xgboost import XGBRegressor  # type: ignore
        return XGBRegressor
    except Exception:
        return None

def train_all(cfg_path: str = "config.yaml"):
    cfg = load_config(cfg_path)

    # Build / load processed dataset
    df = build_processed_dataset(cfg_path)
    target_name = cfg["data"]["target"]
    if target_name not in df.columns:
        raise ValueError(f"Target '{target_name}' not in processed dataset columns.")

    X = df.drop(columns=[target_name])
    y = df[target_name].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg["data"]["test_size"], random_state=cfg["data"]["random_state"]
    )

    model_dir = ensure_dir(cfg["paths"]["model_dir"])
    report_dir = ensure_dir(cfg["paths"]["report_dir"])

    reports = {}

    # 1) Linear Regression
    if cfg["models"].get("train_linear", True):
        lr = LinearRegression()
        lr.fit(X_train, y_train)
        preds = lr.predict(X_test)
        metrics = regression_metrics(y_test, preds)
        save_joblib(lr, Path(model_dir)/"linear_regression.joblib")
        reports["linear_regression"] = metrics
        logger.info(f"Linear Regression: {metrics}")

    # 2) Random Forest
    if cfg["models"].get("train_random_forest", True):
        rf = RandomForestRegressor(
            n_estimators=400, random_state=cfg["data"]["random_state"], n_jobs=-1
        )
        rf.fit(X_train, y_train)
        preds = rf.predict(X_test)
        metrics = regression_metrics(y_test, preds)
        save_joblib(rf, Path(model_dir)/"random_forest.joblib")
        reports["random_forest"] = metrics
        logger.info(f"Random Forest: {metrics}")

    # 3) XGBoost (optional)
    if cfg["models"].get("train_xgboost", True):
        XGBRegressor = maybe_import_xgb()
        if XGBRegressor is not None:
            xgb = XGBRegressor(
                n_estimators=600,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=cfg["data"]["random_state"],
                n_jobs=-1,
                tree_method="hist",
            )
            xgb.fit(X_train, y_train)
            preds = xgb.predict(X_test)
            metrics = regression_metrics(y_test, preds)
            save_joblib(xgb, Path(model_dir)/"xgboost.joblib")
            reports["xgboost"] = metrics
            logger.info(f"XGBoost: {metrics}")
        else:
            logger.warning("xgboost not installed; skipping XGBoost model.")

    # Save report
    save_json(reports, Path(report_dir)/"metrics.json")
    logger.info(f"Saved metrics report to {Path(report_dir)/'metrics.json'}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()
    train_all(args.config)