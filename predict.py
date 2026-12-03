"""Score headlines with the trained model.

    python predict.py "RBI keeps repo rate unchanged at 6.5 per cent"
    python predict.py            # interactive: type a headline, Enter to score, blank line to quit

Train first with: python train.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd

from data import mask_verdict_words

MODEL = Path(__file__).resolve().parent / "models" / "ifnd_tfidf_logreg.joblib"


def verdict(p_real: float) -> str:
    if p_real >= 0.7:
        return "likely REAL"
    if p_real <= 0.3:
        return "likely FAKE"
    return "UNSURE, check a fact-checker"


def main() -> None:
    if not MODEL.exists():
        sys.exit("No trained model found. Run: python train.py")
    model = joblib.load(MODEL)
    headlines = sys.argv[1:]
    interactive = not headlines
    while True:
        if interactive:
            line = input("Headline> ").strip()
            if not line:
                break
            headlines = [line]
        probs = model.predict_proba(mask_verdict_words(pd.Series(headlines)))[:, 1]
        for text, p in zip(headlines, probs):
            print(f"{p:5.0%} real · {verdict(p):<30} · {text}")
        if not interactive:
            break


if __name__ == "__main__":
    main()
