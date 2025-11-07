import os
import json
import joblib
import logging
from pathlib import Path

def ensure_dir(path: str | os.PathLike) -> str:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return str(p)

def get_logger(name: str = "student_score") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        ch = logging.StreamHandler()
        ch.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s"))
        logger.addHandler(ch)
    return logger

def save_json(obj, path: str):
    ensure_dir(Path(path).parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)

def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_joblib(obj, path: str):
    ensure_dir(Path(path).parent)
    joblib.dump(obj, path)

def load_joblib(path: str):
    return joblib.load(path)