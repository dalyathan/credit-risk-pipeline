#!/bin/sh
# Reproduce everything (Postgres must be running on :5544, raw CSVs in data/raw/)
set -e
python src/load_data.py                 # CSV -> raw.* tables (58M rows)
./psql.sh -q -f sql/features.sql        # SQL feature pipeline -> feat.model_table
python src/train.py                     # logistic baseline + LightGBM
python src/evaluate.py                  # metrics, bootstrap, DeLong, business, fairness
python src/explain.py                   # SHAP + reason codes
# serve:  uvicorn api:app --app-dir src --port 8000
