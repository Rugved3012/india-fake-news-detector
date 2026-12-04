"""Inference-only copy of the text preparation in ../data.py and ../predict.py.

The Vercel function deploys only this folder, so it cannot import the training
code. tests/test_web.py checks that these stay identical to the originals.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import joblib

MODEL_PATH = Path(__file__).resolve().parent / "model" / "ifnd_tfidf_logreg.joblib"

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


@lru_cache(maxsize=1)
def load_model():
    return joblib.load(MODEL_PATH)


def score(headlines: list[str]) -> list[float]:
    return load_model().predict_proba([prepare(h) for h in headlines])[:, 1].tolist()
