from __future__ import annotations
import argparse, yaml
from .data_loader import load_from_sqlite
from .trainers import train_pipeline

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    return ap.parse_args()

def main():
    args = parse_args()
    cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))
    df = load_from_sqlite(cfg["data"]["sqlite_db_path"], cfg["data"]["table_name"])
    metrics_df, meta = train_pipeline(df, cfg)
    print("\n=== RESULTS ===")
    print(metrics_df.to_string(index=False))

if __name__ == "__main__":
    main()
