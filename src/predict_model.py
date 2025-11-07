import argparse
import pandas as pd
from pathlib import Path
from src.utils import load_joblib
from src.data_preprocessing import build_processed_dataset, load_config

def main(cfg_path: str, model_name: str, out_csv: str | None):
    cfg = load_config(cfg_path)
    processed = build_processed_dataset(cfg_path)

    # Drop target for prediction use-case
    target = cfg["data"]["target"]
    X = processed.drop(columns=[target], errors="ignore")

    model_path = Path(cfg["paths"]["model_dir"]) / f"{model_name}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = load_joblib(model_path)
    preds = model.predict(X)

    out = processed.copy()
    out[f"pred_{target}"] = preds

    if out_csv:
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(out_csv, index=False)
        print(f"Saved predictions -> {out_csv}")
    else:
        print(out.head())

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--model", default="random_forest", help="Model file stem in artifacts/models/*.joblib")
    p.add_argument("--out_csv", default="artifacts/predictions.csv")
    args = p.parse_args()
    main(args.config, args.model, args.out_csv)