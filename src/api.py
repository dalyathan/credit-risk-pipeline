"""FastAPI scoring service.  Run:  uvicorn api:app --app-dir src --port 8000"""
from typing import Any, Dict
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import psycopg2, psycopg2.extras
from common import DSN
from scoring import Scorer

app = FastAPI(title="Credit risk scoring API", version="1.0")
scorer = Scorer()

class Applicant(BaseModel):
    features: Dict[str, Any]          # any subset of the model features; missing values are handled natively

@app.get("/health")
def health(): return {"status": "ok", "approve_if_pd_below": round(scorer.cutoff_70, 4), "policy": "approve safest 70%"}

@app.post("/score")
def score(a: Applicant): return scorer.score([a.features])[0]

@app.get("/applicant/{sk_id_curr}")
def applicant(sk_id_curr: int):
    """Score an existing applicant straight from the SQL feature table."""
    with psycopg2.connect(**DSN) as con, con.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute("SELECT * FROM feat.model_table WHERE sk_id_curr = %s", (sk_id_curr,)); row = cur.fetchone()
    if not row: raise HTTPException(404, "unknown applicant")
    return {"sk_id_curr": sk_id_curr, **scorer.score([dict(row)])[0]}
