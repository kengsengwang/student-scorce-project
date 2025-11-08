# src/data_loader.py  (sqlite3-only, no SQLAlchemy)
from __future__ import annotations
from typing import Optional, List
import os, sqlite3
import pandas as pd

def _validate_path(sqlite_db_path: str) -> str:
    p = os.path.normpath(sqlite_db_path)
    if not os.path.isfile(p):
        raise FileNotFoundError(f"SQLite DB not found: {p}")
    return p

def list_tables(sqlite_db_path: str) -> List[str]:
    path = _validate_path(sqlite_db_path)
    with sqlite3.connect(path) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name;"
        ).fetchall()
    return [r[0] for r in rows]

def load_from_sqlite(
    sqlite_db_path: str,
    table_name: Optional[str] = None,
    where: Optional[str] = None,
    limit: Optional[int] = None,
) -> pd.DataFrame:
    path = _validate_path(sqlite_db_path)
    with sqlite3.connect(path) as conn:
        if table_name is None:
            tables = list_tables(sqlite_db_path)
            if not tables:
                raise RuntimeError("No tables in the database.")
            table_name = tables[0]

        sql = f'SELECT * FROM "{table_name}"'
        if where:
            sql += f" WHERE {where}"
        if limit is not None:
            sql += f" LIMIT {int(limit)}"

        df = pd.read_sql_query(sql, conn)

    # normalize column names to plain strings and ensure uniqueness
    df.columns = df.columns.map(str)
    df = df.loc[:, ~df.columns.duplicated()]
    return df
