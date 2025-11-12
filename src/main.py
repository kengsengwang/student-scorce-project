# main.py
from __future__ import annotations

import argparse
import importlib
from pathlib import Path
from typing import Any, Callable, Protocol, Optional

from src.model_training import train_all, train_single, predict_with_saved
from src.model_evaluation import evaluate_all


# ---- A callable that accepts either (config_path) or (config_path=...) ----
class _PreprocFn(Protocol):
    def __call__(self, *args: Any, **kwargs: Any) -> Any: ...


def _resolve_preprocess() -> Callable[[str], None]:
    """
    Import src.data_preprocessing and return a callable (config_path:str)->None.
    We try several common function names and wrap the found function with
    a typed adapter so Pylance is happy.
    """
    mod = importlib.import_module("src.data_preprocessing")

    candidates: tuple[str, ...] = (
        "preprocess",
        "run",
        "main",
        "preprocess_data",
        "run_preprocess",
        "build_processed_dataset",
        "build",
    )

    fn: Optional[_PreprocFn] = None
    for name in candidates:
        cand = getattr(mod, name, None)
        if callable(cand):
            fn = cand  # type: ignore[assignment]
            break

    if fn is None:
        raise ImportError(
            "No preprocess entrypoint found in src/data_preprocessing.py. "
            "Define one of: preprocess, run, main, preprocess_data, "
            "run_preprocess, build_processed_dataset, build."
        )

    def _adapter(config_path: str) -> None:
        # try positional first, then keyword
        try:
            fn(config_path)  # type: ignore[misc]
        except TypeError:
            fn(config_path=config_path)  # type: ignore[misc]

    return _adapter


# ---- Subcommand handlers (typed; no lambdas) ----
def cmd_preprocess(args: argparse.Namespace) -> None:
    _resolve_preprocess()(args.config)

def cmd_train_all(args: argparse.Namespace) -> None:
    train_all(args.config)

def cmd_train(args: argparse.Namespace) -> None:
    # NOTE: order is (model_key, config_path)
    train_single(args.model, args.config)

def cmd_predict(args: argparse.Namespace) -> None:
    predict_with_saved(args.model, args.config, args.out_csv)

def cmd_evaluate(args: argparse.Namespace) -> None:
    evaluate_all(args.config)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Student Score Prediction Orchestrator")
    p.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("preprocess", help="Build processed dataset and save CSV")
    sp.set_defaults(func=cmd_preprocess)

    sp = sub.add_parser("train-all", help="Train all configured models (lr, rf)")
    sp.set_defaults(func=cmd_train_all)

    sp = sub.add_parser("train", help="Train a single model (lr or rf)")
    sp.add_argument("--model", required=True, help="Model key: lr or rf")
    sp.set_defaults(func=cmd_train)

    sp = sub.add_parser("predict", help="Predict with a saved model on processed CSV")
    sp.add_argument("--model", required=True, help="Saved model stem (e.g., rf)")
    sp.add_argument("--out_csv", default=None, help="Optional output CSV path")
    sp.set_defaults(func=cmd_predict)

    sp = sub.add_parser("evaluate", help="Summarize model reports into a table")
    sp.set_defaults(func=cmd_evaluate)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.config = str(Path(args.config).resolve())
    args.func(args)


if __name__ == "__main__":
    main()
