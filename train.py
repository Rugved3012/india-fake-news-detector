"""Train and stress-test a fake-news detector on Indian news headlines (IFND).

Run:  python train.py
Writes the model to models/ and the metrics to results/.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import StandardScaler

from data import load_ifnd, load_isot_titles, mask_verdict_words

ROOT = Path(__file__).resolve().parent
SEED = 42
DEMO_HEADLINES = [
    "RBI keeps repo rate unchanged at 6.5 per cent, says inflation is easing",
    "ISRO successfully launches communication satellite from Sriharikota",
    "Government giving free laptops to every student, forward this to 10 groups to register",
    "Drinking hot water with lemon kills coronavirus, says WHO",
    "Viral video shows Pakistani flag hoisted at Indian rally",
]


def build_model(c: float = 4.0):
    """Word 1-2 grams + character 2-5 grams (robust to Hinglish spellings and typos)."""
    features = make_union(
        TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=150_000),
        TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=150_000),
    )
    return make_pipeline(features, LogisticRegression(C=c, max_iter=3000, class_weight="balanced", random_state=SEED))


def style_features(s: pd.Series) -> np.ndarray:
    def caps(t: str) -> float:
        letters = [ch for ch in t if ch.isalpha()]
        return sum(ch.isupper() for ch in letters) / len(letters) if letters else 0.0

    return np.column_stack([
        s.map(caps),
        s.str.len(),
        s.str.split().str.len(),
        s.str.count(r"[!?]"),
        s.str.count(r"[\"'‘’“”:]"),
        s.str.contains(r"\d").astype(int),
    ])


def scores(y, pred) -> dict:
    return {"accuracy": round(accuracy_score(y, pred), 4), "macro_f1": round(f1_score(y, pred, average="macro"), 4)}


def main() -> None:
    out: dict = {}
    df = load_ifnd()
    # Hide fact-checker verdict words ("fact check", "fake", "false"...): they reveal the label.
    df["raw"] = df["statement"]
    df["statement"] = mask_verdict_words(df["statement"])
    df = df[df["statement"].str.len() > 10].reset_index(drop=True)
    n_fake, n_real = int((df.label == 0).sum()), int((df.label == 1).sum())
    print(f"IFND after cleaning: {len(df):,} unique headlines · real {n_real:,} · fake {n_fake:,}\n")
    out["dataset"] = {"headlines": len(df), "real": n_real, "fake": n_fake, "sources": int(df.web.nunique())}

    # ---------------------------------------------------------------- 1. shortcut audit
    purity = df.groupby("web")["label"].agg(["mean", "size"]).sort_values("size", ascending=False)
    pure_share = purity.loc[(purity["mean"] == 0) | (purity["mean"] == 1), "size"].sum() / len(df)
    print("1) Source website vs label (top 12 sources by size):")
    print(pd.crosstab(df.web, df.label.map({0: "fake", 1: "real"})).loc[purity.index[:12]].to_string())
    print(f"   {pure_share:.1%} of headlines come from a source that publishes only one label.\n")
    out["source_purity_share"] = round(float(pure_share), 4)

    # ------------------------------------------------------- 2. standard random split
    tr, te = train_test_split(df, test_size=0.2, stratify=df.label, random_state=SEED)
    tr_fit, val = train_test_split(tr, test_size=0.15, stratify=tr.label, random_state=SEED)
    best_c, best = 1.0, -1.0
    for c in (0.5, 1, 2, 4, 8):
        f1 = f1_score(val.label, build_model(c).fit(tr_fit.statement, tr_fit.label).predict(val.statement), average="macro")
        print(f"   C={c:<4} validation macro-F1 {f1:.4f}")
        if f1 > best:
            best_c, best = c, f1
    model = build_model(best_c).fit(tr.statement, tr.label)
    pred = model.predict(te.statement)
    print(f"\n2) Random 80/20 split, verdict words masked (C={best_c}):")
    print(classification_report(te.label, pred, target_names=["fake", "real"], digits=4))
    print("   Confusion matrix [rows true fake/real, cols predicted fake/real]:")
    print(confusion_matrix(te.label, pred), "\n")
    out["random_split"] = {**scores(te.label, pred), "C": best_c, "test_size": len(te),
                           "confusion_matrix": confusion_matrix(te.label, pred).tolist()}

    raw_s = scores(te.label, build_model(best_c).fit(tr.raw, tr.label).predict(te.raw))
    print(f"   Same split WITHOUT masking verdict words (the shortcut version): {raw_s}\n")
    out["random_split_unmasked"] = raw_s

    style = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
    style.fit(style_features(tr.statement), tr.label)
    style_s = scores(te.label, style.predict(style_features(te.statement)))
    print(f"   Style-only baseline (caps, length, punctuation, digits): {style_s}\n")
    out["style_only"] = style_s

    by_cat = (te.assign(ok=(pred == te.label)).groupby("category")["ok"].agg(["mean", "size"])
              .query("size >= 50").sort_values("mean"))
    print("   Accuracy by category (test, >= 50 headlines):")
    print(by_cat.rename(columns={"mean": "accuracy", "size": "n"}).round(3).to_string(), "\n")
    out["accuracy_by_category"] = {k: round(float(v), 4) for k, v in by_cat["mean"].items()}

    # --------------------------------------------- 3. unseen sources (harder, honest)
    gkf = GroupKFold(n_splits=5)
    fold_scores = []
    for f, (a, b) in enumerate(gkf.split(df.statement, df.label, groups=df.web)):
        p = build_model(best_c).fit(df.statement.iloc[a], df.label.iloc[a]).predict(df.statement.iloc[b])
        fold_scores.append(scores(df.label.iloc[b], p))
    held = {k: round(float(np.mean([s[k] for s in fold_scores])), 4) for k in ("accuracy", "macro_f1")}
    print(f"3) Test on news websites the model never saw (5-fold, grouped by source): {held}\n")
    out["unseen_sources"] = held

    # ------------------------------------------------- 4. does US-trained AI work in India?
    isot = load_isot_titles()
    isot["statement"] = mask_verdict_words(isot["statement"])
    us_model = build_model(best_c).fit(isot.statement, isot.label)
    us_on_india = scores(df.label, us_model.predict(df.statement))
    india_on_us = scores(isot.label, model.predict(isot.statement))
    print(f"4) Trained on US news ({len(isot):,} headlines) -> tested on Indian news: {us_on_india}")
    print(f"   Trained on Indian news -> tested on US news: {india_on_us}\n")
    out["cross_country"] = {"us_to_india": us_on_india, "india_to_us": india_on_us}

    # -------------------------------------------------------- 5. explain + demo
    final = build_model(best_c).fit(df.statement, df.label)
    word_vec = final.named_steps["featureunion"].transformer_list[0][1]
    coefs = final.named_steps["logisticregression"].coef_[0][: len(word_vec.get_feature_names_out())]
    words = np.array(word_vec.get_feature_names_out())
    fake_w, real_w = list(words[np.argsort(coefs)[:15]]), list(words[np.argsort(coefs)[-15:][::-1]])
    print("5) Words that push towards FAKE:", ", ".join(fake_w))
    print("   Words that push towards REAL:", ", ".join(real_w), "\n")
    out["top_words"] = {"fake": fake_w, "real": real_w}

    demo = []
    for text, p in zip(DEMO_HEADLINES, final.predict_proba(DEMO_HEADLINES)[:, 1]):
        print(f"   P(real) = {p:.2f}  ·  {text}")
        demo.append({"headline": text, "p_real": round(float(p), 3)})
    out["demo"] = demo

    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "web" / "model").mkdir(parents=True, exist_ok=True)
    for target in (ROOT / "models", ROOT / "web" / "model"):  # web/ is the Vercel deployment
        joblib.dump(final, target / "ifnd_tfidf_logreg.joblib", compress=3)
    (ROOT / "results" / "metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSaved models/ and web/model/ifnd_tfidf_logreg.joblib and results/metrics.json")


if __name__ == "__main__":
    main()
