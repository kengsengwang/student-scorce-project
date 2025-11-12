# src/model_evaluation.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List
import re
import yaml
import pandas as pd
from datetime import datetime


@dataclass
class Paths:
    model_dir: Path
    report_dir: Path
    processed_csv: Path  # kept for future extensions


def _load_cfg(config_path: str | Path) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _paths_from_cfg(cfg: Dict[str, Any]) -> Paths:
    p = cfg["paths"]
    return Paths(
        model_dir=Path(p["model_dir"]),
        report_dir=Path(p["report_dir"]),
        processed_csv=Path(p["processed_csv"]),
    )


_METRIC_RE = {
    "mae": re.compile(r"MAE\s*=\s*([0-9]*\.?[0-9]+)"),
    "rmse": re.compile(r"RMSE\s*=\s*([0-9]*\.?[0-9]+)"),
    "r2": re.compile(r"R2\s*=\s*([0-9]*\.?[0-9]+)"),
    "model": re.compile(r"Model:\s*([^\n\r]+)"),
}


def _parse_report(text: str) -> Dict[str, float | str]:
    out: Dict[str, float | str] = {}
    for key, pat in _METRIC_RE.items():
        m = pat.search(text)
        if not m:
            continue
        val = m.group(1)
        out[key] = float(val) if key in {"mae", "rmse", "r2"} else val
    return out


def evaluate_all(config_path: str) -> Path:
    """Parse all *_report.txt in the reports folder and build a summary CSV."""
    cfg = _load_cfg(config_path)
    paths = _paths_from_cfg(cfg)
    paths.report_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    for p in sorted(paths.report_dir.glob("*_report.txt")):
        content = p.read_text(encoding="utf-8")
        parsed = _parse_report(content)
        if not parsed:
            continue
        rows.append(
            {
                "model": parsed.get("model", p.stem.replace("_report", "")),
                "MAE": parsed.get("mae", float("nan")),
                "RMSE": parsed.get("rmse", float("nan")),
                "R2": parsed.get("r2", float("nan")),
                "report_file": p.name,
            }
        )

    if not rows:
        raise FileNotFoundError(
            f"No reports found in {paths.report_dir}. "
            "Run training first to generate *_report.txt files."
        )

    df = pd.DataFrame(rows).sort_values(["R2"], ascending=False, ignore_index=True)

    # choose winners
    best_by_r2 = df.loc[df["R2"].idxmax(), "model"]
    best_by_rmse = df.loc[df["RMSE"].idxmin(), "model"]

    now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_csv = paths.report_dir / f"model_summary_{now}.csv"
    df.to_csv(out_csv, index=False)

    # also write a quick human-readable summary
    summary_txt = (
        "Model Evaluation Summary\n"
        f"Created: {now}\n"
        f"Reports scanned: {len(rows)}\n"
        f"Best by R2: {best_by_r2}\n"
        f"Best by RMSE: {best_by_rmse}\n"
        f"CSV: {out_csv.name}\n"
    )
    (paths.report_dir / "model_summary_latest.txt").write_text(summary_txt, encoding="utf-8")

    print(summary_txt)
    print(df.to_string(index=False))
    return out_csv
