"""Inference-only copy of the text preparation in ../data.py and ../predict.py.

The Vercel function deploys only this folder, so it cannot import the training
code. tests/test_web.py checks that these stay identical to the originals.
"""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
import urllib.request
from functools import lru_cache
from pathlib import Path

import joblib

MODEL_PATH = Path(__file__).resolve().parent / "model" / "ifnd_tfidf_logreg.joblib"
# Used only when the deployment doesn't include the model file: it is downloaded
# once per instance from this repo, pinned to a commit and checked by SHA-256.
# After retraining, update both values (or set MODEL_URL / MODEL_SHA256 on Vercel).
MODEL_URL = os.environ.get(
    "MODEL_URL",
    "https://raw.githubusercontent.com/Rugved3012/india-fake-news-detector/"
    "e463e65215fa54c6f1d84a0da82a88855f66f441/web/model/ifnd_tfidf_logreg.joblib",
)
MODEL_SHA256 = os.environ.get("MODEL_SHA256", "0a4f3947666a944f6cce0cfd7075b3bf70709d7aaeeaeae40e98f25fd60dcfd2")

VERDICT_WORDS = re.compile(
    r"^[^:]{0,25}:\s*"
    r"|^\s*no,\s*"
    r"|\b(?:fact[\s-]?check(?:ed|ing|s)?|fake|false(?:ly)?|hoax(?:es)?|misleading|mislead(?:s)?|"
    r"debunk(?:ed|s)?|myth|morphed|doctored|photoshopped|rumou?rs?|not true)\b",
    flags=re.IGNORECASE,
)


def clean_text(s: str) -> str:
    s = re.sub(r"[‘’´`]", "'", str(s))
    s = re.sub(r"[“”]", '"', s)
    s = s.encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", s).strip()


def prepare(text: str) -> str:
    """Same steps the model saw in training: clean, then hide verdict words."""
    return re.sub(r"\s+", " ", VERDICT_WORDS.sub(" ", clean_text(text))).strip()


def verdict(p_real: float) -> str:
    if p_real >= 0.7:
        return "likely REAL"
    if p_real <= 0.3:
        return "likely FAKE"
    return "UNSURE, check a fact-checker"


def model_file() -> Path:
    if MODEL_PATH.exists():
        return MODEL_PATH
    cached = Path(tempfile.gettempdir()) / f"ifnd-{MODEL_SHA256[:12]}.joblib"
    if not cached.exists():
        with urllib.request.urlopen(MODEL_URL, timeout=30) as r:
            blob = r.read()
        if hashlib.sha256(blob).hexdigest() != MODEL_SHA256:
            raise RuntimeError("Downloaded model failed its SHA-256 check")
        tmp = cached.with_suffix(".part")
        tmp.write_bytes(blob)
        tmp.replace(cached)
    return cached


@lru_cache(maxsize=1)
def load_model():
    return joblib.load(model_file())


def score(headlines: list[str]) -> list[float]:
    return load_model().predict_proba([prepare(h) for h in headlines])[:, 1].tolist()
