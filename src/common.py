"""Shared data access and split logic."""
from pathlib import Path
import numpy as np, pandas as pd, psycopg2

ROOT = Path(__file__).resolve().parents[1]
DSN = dict(host="localhost", port=5544, user="postgres", dbname="homecredit")
ID, TARGET, PROTECTED = "sk_id_curr", "target", "code_gender"
SEED = 42

def load_model_table() -> pd.DataFrame:
    with psycopg2.connect(**DSN) as con:
        df = pd.read_sql("SELECT * FROM feat.model_table", con)
    df = df.replace([np.inf, -np.inf], np.nan)
    return df

def feature_columns(df):
    """Model features: everything except id, label and the protected attribute."""
    cols = [c for c in df.columns if c not in (ID, TARGET, PROTECTED)]
    cat = [c for c in cols if not pd.api.types.is_numeric_dtype(df[c])]
    num = [c for c in cols if c not in cat]
    return num, cat

def split(df):
    """Stratified random split. Home Credit has no application date, so a
    time-based split is not possible on this dataset (see README)."""
    from sklearn.model_selection import train_test_split
    dev, test = train_test_split(df, test_size=0.30, stratify=df[TARGET], random_state=SEED)
    train, val = train_test_split(dev, test_size=0.15, stratify=dev[TARGET], random_state=SEED)
    return train, val, test
