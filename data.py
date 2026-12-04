"""Download and load the datasets used by this project.

IFND  - Indian Fake News Dataset (Sharma & Garg, 2021), ~56k Indian news headlines
        labelled TRUE / Fake, with source website, category and month.
        Paper: https://doi.org/10.1007/s40747-021-00552-1
        Fetched from a public GitHub copy because the original Kaggle upload
        needs a login.
ISOT  - US fake-news corpus (Reuters vs. partisan sites), used only to test
        whether a model trained on US news transfers to Indian news.
        https://huggingface.co/datasets/ErfanMoosaviMonazzah/fake-news-detection-dataset-English
"""

from __future__ import annotations

import re
import urllib.request
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"

IFND_URL = "https://media.githubusercontent.com/media/toshan07/Guardians-of-Truth/main/Data/IFND.csv"
ISOT_URL = "https://huggingface.co/datasets/ErfanMoosaviMonazzah/fake-news-detection-dataset-English/resolve/main/{split}.tsv"


def _fetch(url: str, target: Path) -> Path:
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {target.name} ...")
        urllib.request.urlretrieve(url, target)
    return target


def _clean_text(s: str) -> str:
    """Normalise quotes and drop broken-encoding debris (e.g. 'ûª'), which in IFND
    appears only in some 'real' sources and would otherwise act as a label shortcut."""
    s = str(s)
    s = re.sub(r"[‘’´`]", "'", s)
    s = re.sub(r"[“”]", '"', s)
    s = s.encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", s).strip()


# Words fact-checkers put in their own headlines ("Fact Check: viral video is fake").
# They describe the verdict, not the claim, so a fair model must not see them.
VERDICT_WORDS = re.compile(
    r"^[^:]{0,25}:\s*"                       # short "Fact Check:" / "LAC tensions:" style prefixes
    r"|^\s*no,\s*"                           # "No, WHO did not say ..."
    r"|\b(?:fact[\s-]?check(?:ed|ing|s)?|fake|false(?:ly)?|hoax(?:es)?|misleading|mislead(?:s)?|"
    r"debunk(?:ed|s)?|myth|morphed|doctored|photoshopped|rumou?rs?|not true)\b",
    flags=re.IGNORECASE,
)


def mask_verdict_words(s: pd.Series) -> pd.Series:
    return s.str.replace(VERDICT_WORDS, " ", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()


def prepare(s: pd.Series) -> pd.Series:
    """Inference-time preprocessing, identical to what training applies: clean, then mask."""
    return mask_verdict_words(s.map(_clean_text))


def load_ifnd() -> pd.DataFrame:
    """IFND with a binary label (1 = real, 0 = fake), de-duplicated headlines."""
    path = _fetch(IFND_URL, DATA_DIR / "IFND.csv")
    df = pd.read_csv(path, encoding="utf-8", encoding_errors="replace")
    df = df.rename(columns=str.lower)
    df["statement"] = df["statement"].map(_clean_text)
    label = df["label"].astype(str).str.strip().str.lower()
    df = df[label.isin({"true", "fake", "false"})].copy()
    df["label"] = (label[df.index] == "true").astype(int)
    df["web"] = df["web"].astype(str).str.strip().str.upper()
    df["category"] = (
        df["category"].astype(str).str.strip().str.upper()
        .replace({"MISLEADIND": "MISLEADING"})
    )
    df = df[df["statement"].str.len() > 10]
    df = df.drop_duplicates(subset="statement", keep="first").reset_index(drop=True)
    return df[["statement", "web", "category", "date", "label"]]


def load_isot_titles() -> pd.DataFrame:
    """ISOT headlines only (IFND is headlines, so compare like with like). 1 = real."""
    frames = []
    for split in ("train", "validation", "test"):
        path = _fetch(ISOT_URL.format(split=split), DATA_DIR / "isot" / f"{split}.tsv")
        frames.append(pd.read_csv(path, sep="\t", index_col=0))
    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["title"])
    df["statement"] = df["title"].map(_clean_text)
    df["label"] = df["label"].astype(int)
    return df.drop_duplicates(subset="statement")[["statement", "label"]].reset_index(drop=True)
