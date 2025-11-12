import argparse
from pathlib import Path
import yaml
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from src.data_preprocessing import build_processed_dataset, load_config
from src.evaluate_model import regression_metrics
from src.utils import ensure_dir, save_joblib, save_json, get_logger

logger = get_logger()

def main(cfg_path: str = "config.yaml", model: str = "rf"):
    cfg = load_config(cfg_path)
    df = build_processed_dataset(cfg_path)
    target = cfg["data"]["target"]
    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg["data"]["test_size"], random_state=cfg["data"]["random_state"]
    )

    if model.lower() in ["lr","linear"]:
        clf = LinearRegression()
        model_name = "linear_regression"
    elif model.lower() in ["rf","random_forest","random-forest"]:
        clf = RandomForestRegressor(n_estimators=400, random_state=cfg["data"]["random_state"], n_jobs=-1)
        model_name = "random_forest"
    else:
        raise ValueError("Unsupported model. Use one of: lr, rf. (Use model_training.py to train all incl XGB).")

    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    metrics = regression_metrics(y_test, preds)

    model_dir = ensure_dir(cfg["paths"]["model_dir"])
    save_joblib(clf, Path(model_dir)/f"{model_name}.joblib")

    report_dir = ensure_dir(cfg["paths"]["report_dir"])
    save_json({model_name: metrics}, Path(report_dir)/f"{model_name}_metrics.json")

    logger.info(f"Trained {model_name}: {metrics}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--model", default="rf")
    args = parser.parse_args()
    main(args.config, args.model)