from __future__ import annotations
import argparse, joblib, pandas as pd, json

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default="predictions.csv")
    ap.add_argument("--target", default=None)   # optional: if CSV contains target, it will be ignored
    args = ap.parse_args()

    pipe = joblib.load(args.model)
    df = pd.read_csv(args.csv)
    if args.target and args.target in df.columns:
        df = df.drop(columns=[args.target])

    preds = pipe.predict(df)
    pd.DataFrame({"prediction": preds}).to_csv(args.out, index=False)
    print(f"Predictions written to {args.out}")

if __name__ == "__main__":
    main()
