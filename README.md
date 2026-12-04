# India Fake News Detector

> **© 2026 Rugved Korhale & Nikita Kaner. All rights reserved.** Source is shared for viewing only; please don't copy or reuse it without permission. Use the live demo freely. See [LICENSE](LICENSE).


**Repo 1/60 · Applied ML / NLP · Python, scikit-learn**

### 🚀 [Try it live: india-fake-news-detector.vercel.app](https://india-fake-news-detector.vercel.app)
### 🔗 [Write-up: rugved3012.github.io/india-fake-news-detector](https://rugved3012.github.io/india-fake-news-detector/)

[![Live demo](https://img.shields.io/badge/Live_demo-Vercel-000000?style=for-the-badge&logo=vercel&logoColor=white)](https://india-fake-news-detector.vercel.app)
[![Project page](https://img.shields.io/badge/Project_page-live-3fb950?style=for-the-badge)](https://rugved3012.github.io/india-fake-news-detector/)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Made for India](https://img.shields.io/badge/Made_for-India-FF9933?style=for-the-badge)

A fake-news classifier trained on **~50,000 Indian news headlines**, plus a set of stress tests that check whether the model actually learned something.

| Test | Accuracy | Macro-F1 |
|---|---|---|
| Random 80/20 split (verdict words hidden) | **95.9%** | 0.954 |
| News websites the model never saw | 93.1% | **0.737** |
| Model trained on **US** news, tested on Indian news | 74.3% | 0.719 |
| Style only (caps, length, punctuation; no words) | 73.4% | 0.707 |

The 96% looks great. The rest of this page explains why it isn't the whole story.

## Why India-specific?

Most fake-news tutorials use US datasets (ISOT, LIAR, FakeNewsNet). Misinformation in India is different. It spreads on WhatsApp forwards, it's often about government schemes, health cures, communal tension or elections, and the "fake" side is usually a viral photo or video with a false caption.

So I asked one question first: **does a model trained on American news work on Indian news?** It doesn't. A US-trained model drops to 74% accuracy on Indian headlines, and an India-trained model reaches only 64% on US headlines. Each country needs its own data.

## Data

- **IFND, the Indian Fake News Dataset** (Sharma & Garg, 2021, [paper](https://doi.org/10.1007/s40747-021-00552-1)): Indian headlines labelled real or fake, with source website, category and date. After cleaning and removing duplicates there are **49,922 headlines** (32,780 real, 17,142 fake) from 29 sources.
- **ISOT** (US, [Hugging Face](https://huggingface.co/datasets/ErfanMoosaviMonazzah/fake-news-detection-dataset-English)): used only for the cross-country test (38,279 headlines).

`train.py` downloads both into `data/`, which is git-ignored.

## Approach

1. **Clean:** normalise quotes, strip broken-encoding debris, and drop duplicate and very short headlines. The encoding debris appeared only in some real sources, so the model could have learned it as a shortcut.
2. **Hide the verdict words.** Many fake headlines in IFND are fact-checkers' own headlines, such as *"Fact Check: viral video is fake"*. Words like *fact check, fake, false, hoax, misleading, morphed, debunked* describe the verdict, not the claim, so they are masked before training and before prediction.
3. **Features:** TF-IDF on words (1–2 grams) plus character n-grams (2–5). The character n-grams help with Hinglish spellings, typos and transliterated names.
4. **Model:** logistic regression with balanced class weights. The regularization strength C is tuned on a validation split (best C = 8).
5. **Stress tests:**
   - Do source websites give the label away?
   - Test on websites never seen in training (GroupKFold by source).
   - Swap countries: US → India and India → US.
   - A style-only baseline with no words.
   - Accuracy broken down by topic.

## Results

**Random split, verdict words hidden** (9,985 test headlines)

| | Precision | Recall | F1 |
|---|---|---|---|
| Fake | 0.944 | 0.935 | 0.940 |
| Real | 0.966 | 0.971 | 0.969 |

Without hiding the verdict words the same model scores 97.1%. That 1.2-point gap came from a shortcut, not from understanding.

**By topic:**

| Topic | Accuracy |
|---|---|
| Politics | 92.8% (hardest) |
| Misleading | 94.8% |
| COVID-19 | 95.8% |
| Election | 95.9% |
| Government | 96.1% |
| Terror | 97.0% |
| Violence | 97.8% |

## What the model really learned

- **79% of headlines come from a website that publishes only one label.** TribuneIndia, The Statesman and Indian Express are 100% "real". Augment is 100% "fake". The model can partly learn *who wrote it* instead of *what it claims*.
- **On unseen websites, macro-F1 falls to 0.74.** Accuracy stays at 93% only because most headlines are real. On a new site, the model is much weaker at catching fakes.
- **The top "fake" words are still fact-checker phrasing:** *viral, shared as, passed off, photo, video, has not, did*. These come from headlines like "Old photo passed off as…".
- **WhatsApp-style hoaxes still get through:**

| Headline | P(real) |
|---|---|
| RBI keeps repo rate unchanged at 6.5 per cent… | 0.99 ✅ |
| ISRO successfully launches communication satellite from Sriharikota | 0.99 ✅ |
| Viral video shows Pakistani flag hoisted at Indian rally | 0.00 ✅ (but triggered by "viral video") |
| Government giving free laptops to every student, forward this to 10 groups | **0.62** ⚠️ |
| Drinking hot water with lemon kills coronavirus, says WHO | **0.74** ❌ |

The dataset's fake side is mostly fact-checker write-ups, not the original forwards people actually receive. So a model trained on it learns to recognise a fact-check, not a lie. `predict.py` therefore answers **UNSURE, check a fact-checker** for anything between 0.3 and 0.7 instead of pretending to be certain.

## Takeaways

1. **High accuracy is a question, not an answer.** Every stress test told me more than the headline number.
2. **Don't import a US model for Indian misinformation.** It loses 20+ accuracy points.
3. **India needs a dataset of real WhatsApp forwards**, labelled against PIB Fact Check, BOOM, Alt News and Factly, rather than fact-checker headlines.
4. **Next steps:** add Hindi and regional-language headlines, try IndicBERT or MuRIL, and test on forwards collected after the training period.

## Run it

```bash
pip install -r requirements.txt
python train.py                      # downloads data, trains, prints every test (~3 min)
python predict.py "Free 5G recharge for all Indians, click link to claim"
python predict.py                    # interactive mode
streamlit run app.py                 # web page at http://localhost:8501
```

### Web app (the live demo)

`web/` is a small FastAPI app: the page plus `POST /api/predict` (`{"headlines": ["..."]}` → P(real) and a verdict for each). It is deployed on Vercel with **Root Directory** set to `web`. `train.py` refreshes `web/model/`.

```bash
cd web && pip install -r requirements.txt && uvicorn app:app --reload   # http://localhost:8000
python -m pytest tests                                                     # from the repo root
```

## Project layout

| Path | What it is |
|---|---|
| `data.py` | Downloads and cleans IFND and ISOT, hides verdict words |
| `train.py` | Trains the model, runs every stress test, saves the model and `results/` |
| `predict.py` | Command-line scoring |
| `app.py` | Streamlit page for local use |
| `web/` | FastAPI app deployed on Vercel |
| `tests/` | Checks that the web app matches the training preprocessing |
| `docs/` | GitHub Pages write-up |

Full output: [results/results.txt](results/results.txt) · Metrics: [results/metrics.json](results/metrics.json)

---

Part of a 60-repo series: one complete ML/AI project per repo. Built by [Rugved Korhale](https://github.com/Rugved3012).
