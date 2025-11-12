# scripts/create_db.py
import os
import sqlite3
import pandas as pd

# Update this to your CSV filename
CSV_PATH = "data/student_scores.csv"
DB_PATH = "data/score.db"
TABLE_NAME = "scores"

# Ensure 'data' folder exists
os.makedirs("data", exist_ok=True)

# Read CSV and save into SQLite
df = pd.read_csv(CSV_PATH)
conn = sqlite3.connect(DB_PATH)
df.to_sql(TABLE_NAME, conn, if_exists="replace", index=False)
conn.close()

print(f"✅ Database created at {DB_PATH} with table '{TABLE_NAME}' and {len(df)} rows.")
