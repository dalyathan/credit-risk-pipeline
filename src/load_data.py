"""Load the Home Credit CSVs into PostgreSQL (schema `raw`) with COPY."""
import sys, time
from pathlib import Path
import pandas as pd
import psycopg2

DSN = dict(host="localhost", port=5544, user="postgres", dbname="homecredit")
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
TABLES = ["application_train", "bureau", "bureau_balance", "previous_application",
          "installments_payments", "credit_card_balance", "POS_CASH_balance"]
INDEXES = {
    "application_train": ["sk_id_curr"],
    "bureau": ["sk_id_curr", "sk_id_bureau"],
    "bureau_balance": ["sk_id_bureau"],
    "previous_application": ["sk_id_curr", "sk_id_prev"],
    "installments_payments": ["sk_id_curr", "sk_id_prev"],
    "credit_card_balance": ["sk_id_curr", "sk_id_prev"],
    "pos_cash_balance": ["sk_id_curr", "sk_id_prev"],
}

def pg_type(col, dtype):
    if col.startswith("SK_ID"):
        return "bigint"
    if col == "TARGET":
        return "smallint"
    return "double precision" if pd.api.types.is_numeric_dtype(dtype) else "text"

def main():
    con = psycopg2.connect(**DSN); con.autocommit = True
    cur = con.cursor()
    cur.execute("CREATE SCHEMA IF NOT EXISTS raw")
    for t in TABLES:
        path = RAW / f"{t}.csv"
        sample = pd.read_csv(path, nrows=200_000)
        name = t.lower()
        cols = ", ".join(f'"{c.lower()}" {pg_type(c, sample[c].dtype)}' for c in sample.columns)
        cur.execute(f"DROP TABLE IF EXISTS raw.{name}")
        cur.execute(f"CREATE TABLE raw.{name} ({cols})")
        t0 = time.time()
        with open(path) as f:
            cur.copy_expert(f"COPY raw.{name} FROM STDIN WITH (FORMAT csv, HEADER true)", f)
        for c in INDEXES[name]:
            cur.execute(f"CREATE INDEX ON raw.{name} ({c})")
        cur.execute(f"ANALYZE raw.{name}")
        cur.execute(f"SELECT count(*) FROM raw.{name}")
        print(f"{name:24s} {cur.fetchone()[0]:>11,d} rows  {time.time()-t0:5.0f}s", flush=True)

if __name__ == "__main__":
    main()
