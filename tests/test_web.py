"""Checks for the web app in web/.  Run from the repo root:  python -m pytest tests

Needs the trained model (python train.py writes web/model/).
"""

import sys
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "web"), str(ROOT)]  # web/ first, so "app" is web/app.py, not the Streamlit app

import data  # noqa: E402
import detector  # noqa: E402
import predict  # noqa: E402
from app import app as web_app  # noqa: E402

client = TestClient(web_app)

SAMPLES = [
    "Fact Check: Viral video of ‘flood’ is FAKE and morphed",
    "No, WHO did not say lemon water kills coronavirus",
    "RBI keeps repo rate unchanged at 6.5 per cent",
    "Government giving free laptops — forward this to 10 groups",
]


def test_web_preprocessing_matches_training():
    assert detector.VERDICT_WORDS.pattern == data.VERDICT_WORDS.pattern
    assert detector.VERDICT_WORDS.flags == data.VERDICT_WORDS.flags
    assert [detector.prepare(s) for s in SAMPLES] == data.prepare(pd.Series(SAMPLES)).tolist()


def test_verdict_thresholds_match_cli():
    for p in (0.0, 0.3, 0.31, 0.5, 0.69, 0.7, 1.0):
        assert detector.verdict(p) == predict.verdict(p)


def test_page_and_health():
    assert "India Fake News Detector" in client.get("/").text
    assert client.get("/api/health").json() == {"ok": True}


def test_predict():
    r = client.post("/api/predict", json={"headlines": ["ISRO launches communication satellite from Sriharikota", "  "]})
    assert r.status_code == 200
    results = r.json()["results"]
    assert len(results) == 1
    assert 0 <= results[0]["p_real"] <= 1
    assert results[0]["verdict"] == "likely REAL"


def test_predict_rejects_bad_input():
    assert client.post("/api/predict", json={"headlines": []}).status_code == 422
    assert client.post("/api/predict", json={"headlines": ["   "]}).status_code == 422
    assert client.post("/api/predict", json={"headlines": ["x"] * 21}).status_code == 422
