"""Web version of the detector, deployed on Vercel (Root Directory: web).

    GET  /             the page
    POST /api/predict  {"headlines": ["..."]} -> P(real) and a verdict for each
    GET  /api/health   model status

Run locally:  cd web && pip install -r requirements.txt && uvicorn app:app --reload
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from detector import load_model, score, verdict

MAX_HEADLINES = 20
MAX_CHARS = 500
PAGE = (Path(__file__).resolve().parent / "static" / "index.html").read_text(encoding="utf-8")

app = FastAPI(title="India Fake News Detector", docs_url="/api/docs", openapi_url="/api/openapi.json")


class PredictRequest(BaseModel):
    headlines: list[str] = Field(min_length=1, max_length=MAX_HEADLINES)


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    return PAGE


@app.get("/api/health")
def health() -> dict:
    load_model()  # raises (500) if the model can't be loaded
    return {"ok": True}


@app.post("/api/predict")
def predict(req: PredictRequest) -> dict:
    heads = [h.strip()[:MAX_CHARS] for h in req.headlines if h.strip()]
    if not heads:
        raise HTTPException(status_code=422, detail="Send at least one non-empty headline.")
    return {
        "results": [
            {"headline": h, "p_real": round(p, 4), "verdict": verdict(p)}
            for h, p in zip(heads, score(heads))
        ]
    }
