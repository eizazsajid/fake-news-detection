# Fake News Detection

**Final Year Project — BSc Artificial Intelligence, Islamia University of Bahawalpur (rebuilt 2026)**
**Author:** Eizaz Sajid
**Supervisor:** Asif Saleem, Assistant Professor, Department of Artificial Intelligence, IUB

> This is a rebuild of my own final year project. The original code stayed with
> my teammate, so I rebuilt the project from scratch in December 2026 with the
> same dataset the original FYP used, a measured test accuracy, and a working demo.

A text classifier that reads a news headline or article and predicts
**REAL** or **FAKE**, with a confidence score.

## Dataset (real, public)

**Kaggle "Fake and real news" — the ISOT Fake News Dataset** (Ahmed, Traore
& Saad, *"Detecting opinion spams and fake news using text classification"*,
Journal of Security and Privacy, Wiley, 2018).
Kaggle page: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset

- Two files: `Fake.csv` (fake news articles, label 0) and `True.csv`
  (real news articles, mostly Reuters, label 1).
- Columns: `title`, `text`, `subject`, `date`. (In `True.csv` the first
  column is spelled `ttitle` — only title + text are used.)
- Kaggle's page lists 23,502 fake articles; the file itself contains
  **23,481** fake rows (the same file on every public mirror — verified
  byte-identical on two Hugging Face mirrors, and matching the official
  ISOT readme's subject breakdown). True.csv contains exactly **21,417**.
- After dropping rows with no usable text: **44,897 articles used**
  (23,481 Fake / 21,416 Real).
- Split: stratified 80% train / 20% test (random_state=42) →
  **35,917 train / 8,980 test**.
- Input text used: article title + article text.
- The raw files are saved in `data/` (`Fake.csv`, `True.csv`); the cleaned
  split is saved as `data/kaggle_train.csv` / `data/kaggle_test.csv`.
- Mirror used for this rebuild (Kaggle needs a login to download):
  Hugging Face `Akai1014/fake-news-data` — files verified identical to the
  Kaggle release by file size (Fake 62.79 MB, True 53.58 MB), row counts
  and subject breakdown.

## Model

- **TF-IDF** (word 1–2 grams, 15,000 features, English stop words removed,
  sublinear TF) + **Logistic Regression** (`max_iter=1000`, `C=1.0`).
- Also tried: TF-IDF + PassiveAggressiveClassifier (99.74% test accuracy).
- The deployed model is Logistic Regression (99.29%) because the demo needs
  a confidence score (`predict_proba`), which PassiveAggressive does not
  provide.

## Measured results (stratified test split, 8,980 articles)

| Model | Test accuracy |
|---|---|
| TF-IDF + Logistic Regression ✅ (deployed) | **99.29%** |
| TF-IDF + PassiveAggressive | 99.74% |

Classification report (Logistic Regression, deployed model):

| Class | Precision | Recall | F1 |
|---|---|---|---|
| FAKE | 1.00 | 0.99 | 0.99 |
| REAL | 0.99 | 0.99 | 0.99 |

## How to run

```bash
pip install -r requirements.txt
python train.py          # retrains the model, saves it to model/
streamlit run app.py     # opens the demo in your browser
```

Paste any news headline or article into the demo. Two built-in examples
(from the test set, both classified correctly by the model):

- **REAL** (77% confidence): Reuters article about a street of bars and
  art galleries in Minsk, Belarus.
- **FAKE** (96% confidence): *"CHER AND ROSIE In Desperation Mode Over
  Tax Cuts…"* — a celebrity Twitter rant article.

## Files

| File | What it is |
|---|---|
| `train.py` | Loads Kaggle ISOT data, cleans it, trains both models, picks the deployable one, saves it |
| `app.py` | Streamlit demo — paste text, get REAL/FAKE + confidence |
| `model/fake_news_model.joblib` | Trained TF-IDF + Logistic Regression pipeline |
| `data/Fake.csv` | Raw fake news articles (23,481 rows) |
| `data/True.csv` | Raw real news articles (21,417 rows) |
| `data/kaggle_train.csv` | Cleaned training set (35,917 rows) |
| `data/kaggle_test.csv` | Cleaned test set (8,980 rows) |
| `requirements.txt` | Pinned dependencies |

## Honest limits

- **99% is real on this test set — but it is not a truth machine.** The
  real articles are almost all Reuters, and Reuters articles carry a
  recognisable style (datelines like "WASHINGTON (Reuters) -"). The model
  partly learns *source style*, not truth. On news from other sources, or
  on new topics, accuracy will be lower.
- The articles are from **2016–2017, mostly US politics and world news**.
  Newer events, other countries, and Urdu text will perform worse.
- It learns word patterns, not facts. A well-written lie with familiar
  words can fool it, and a true statement with unusual words can be
  flagged wrong.
- Always check the source before sharing — this tool supports judgement,
  it does not replace it.
