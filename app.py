"""Browser demo for the India fake-news detector.

    pip install -r requirements.txt
    python train.py          # once, creates models/ifnd_tfidf_logreg.joblib
    streamlit run app.py     # opens http://localhost:8501
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from data import mask_verdict_words
from predict import MODEL, verdict

METRICS = Path(__file__).resolve().parent / "results" / "metrics.json"
EXAMPLES = [
    "RBI keeps repo rate unchanged at 6.5 per cent, says inflation is easing",
    "Free 5G recharge for all Indians, click link to claim",
    "Old photo of flood in Assam shared as recent Mumbai rains",
    "Drinking hot water with lemon kills coronavirus, says WHO",
    "Chandrayaan-3 lands near Moon's south pole, India makes history",
]

st.set_page_config(page_title="India Fake News Detector", page_icon="📰")


@st.cache_resource
def load_model():
    return joblib.load(MODEL)


def score(headlines: list[str]) -> list[float]:
    return load_model().predict_proba(mask_verdict_words(pd.Series(headlines)))[:, 1].tolist()


st.title("📰 India Fake News Detector")
st.caption("TF-IDF + logistic regression trained on ~50,000 Indian headlines (IFND).")

if not MODEL.exists():
    st.error("No trained model found. Run `python train.py` first, then reload this page.")
    st.stop()

tab_one, tab_many, tab_about = st.tabs(["Check a headline", "Check many", "How good is it?"])

with tab_one:
    example = st.selectbox("Try an example, or write your own below", ["(type your own)"] + EXAMPLES)
    text = st.text_area("Headline", value="" if example == "(type your own)" else example, height=90)
    if st.button("Check", type="primary") and text.strip():
        p = score([text.strip()])[0]
        label = verdict(p)
        if label == "likely REAL":
            st.success(f"✅ {label}")
        elif label == "likely FAKE":
            st.error(f"❌ {label}")
        else:
            st.warning(f"⚠️ {label}")
        st.progress(p, text=f"P(real) = {p:.0%}")
        st.caption("≥ 70% → likely real · ≤ 30% → likely fake · in between → unsure. "
                   "Verify with PIB Fact Check, BOOM, Alt News or Factly.")

with tab_many:
    lines = st.text_area("One headline per line", height=180)
    if st.button("Check all") and lines.strip():
        heads = [h.strip() for h in lines.splitlines() if h.strip()]
        probs = score(heads)
        st.dataframe(
            pd.DataFrame({"headline": heads, "P(real)": [round(p, 3) for p in probs],
                          "verdict": [verdict(p) for p in probs]}),
            use_container_width=True, hide_index=True,
        )

with tab_about:
    if METRICS.exists():
        m = json.loads(METRICS.read_text(encoding="utf-8"))
        c1, c2, c3 = st.columns(3)
        c1.metric("Random split accuracy", f"{m['random_split']['accuracy']:.1%}")
        c2.metric("Unseen websites macro-F1", f"{m['unseen_sources']['macro_f1']:.2f}")
        c3.metric("US model on Indian news", f"{m['cross_country']['us_to_india']['accuracy']:.1%}")
    st.markdown(
        "- The **96%** comes from a random split. On news websites the model never saw, it is much weaker "
        "at catching fakes.\n"
        "- Most 'fake' training headlines are fact-checkers' write-ups (*\"Old photo passed off as…\"*), so "
        "the model recognises fact-check phrasing better than real WhatsApp forwards.\n"
        "- English headlines only. Treat every answer as a hint, not a verdict."
    )
