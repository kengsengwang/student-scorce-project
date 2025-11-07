import argparse
from pathlib import Path

from src.data_preprocessing import build_processed_dataset, load_config
from src.model_training import train_all
from src.train_model import main as train_single
from src.predict_model import main as predict_main

def cmd_preprocess(args):
    build_processed_dataset(args.config)

def cmd_train_all(args):
    train_all(args.config)

def cmd_train(args):
    train_single(args.config, args.model)

def cmd_predict(args):
    predict_main(args.config, args.model, args.out_csv)

def build_parser():
    p = argparse.ArgumentParser(description="Student Score Prediction Orchestrator")
    p.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("preprocess", help="Build processed dataset and save CSV")
    sp.set_defaults(func=cmd_preprocess)

    sp = sub.add_parser("train-all", help="Train all configured models")
    sp.set_defaults(func=cmd_train_all)

    sp = sub.add_parser("train", help="Train a single model (lr or rf)")
    sp.add_argument("--model", default="rf", help="Model key: lr or rf")
    sp.set_defaults(func=cmd_train)

    sp = sub.add_parser("predict", help="Predict with a saved model")
    sp.add_argument("--model", default="random_forest", help="Saved model stem (e.g., random_forest)")
    sp.add_argument("--out_csv", default="artifacts/predictions.csv")
    sp.set_defaults(func=cmd_predict)

    return p

def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()