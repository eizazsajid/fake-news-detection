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
  column is spelled `ttitle` — a typo in the released file. `train.py`
  renames it to `title` on load, so real articles use title + text
  exactly like fake ones do.)
- Kaggle's page lists 23,502 fake articles; the file itself contains
  **23,481** fake rows (the same file on every public mirror — verified
  byte-identical on two Hugging Face mirrors, and matching the official
  ISOT readme's subject breakdown). True.csv contains exactly **21,417**.
- After dropping rows with no usable text: **44,898 articles used**
  (23,481 Fake / 21,417 Real).
- Split: stratified 80% train / 20% test (random_state=42) →
  **35,918 train / 8,980 test**.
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
- Also tried: TF-IDF + PassiveAggressiveClassifier (99.73% test accuracy).
- The deployed model is Logistic Regression (99.23%) because the demo needs
  a confidence score (`predict_proba`), which PassiveAggressive does not
  provide.

## Measured results (stratified test split, 8,980 articles)

| Model | Test accuracy |
|---|---|
| TF-IDF + Logistic Regression ✅ (deployed) | **99.23%** |
| TF-IDF + PassiveAggressive | 99.73% |

Classification report (Logistic Regression, deployed model):

| Class | Precision | Recall | F1 |
|---|---|---|---|
| FAKE | 0.995 | 0.990 | 0.993 |
| REAL | 0.990 | 0.994 | 0.992 |

## How to run

### 1. Download the data (first time only)

A fresh clone has **no** data files — they are not stored on GitHub
(they are 116 MB). Download them and place both files in the `data/`
folder:

- **Kaggle** (free account needed): https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset
  — open the page, click **Download**, unzip, and copy `Fake.csv` and
  `True.csv` into `data/`.
- **Or the Hugging Face mirror** (no account needed): https://huggingface.co/datasets/Akai1014/fake-news-data
  — open the **Files** tab and download `Fake.csv` and `True.csv` into
  `data/`.

If the files are missing, `train.py` will stop and tell you exactly
where to get them — it will not crash with a bare traceback.

### 2. Train and run the demo

```bash
pip install -r requirements.txt
python train.py          # retrains the model, saves it to model/
streamlit run app.py     # opens the demo in your browser
```

Paste any news headline or article into the demo. Two built-in examples
(from the test set, both classified correctly by the model):

- **REAL** (80% confidence): Reuters article about a street of bars and
  art galleries in Minsk, Belarus.
- **FAKE** (97% confidence): *"CHER AND ROSIE In Desperation Mode Over
  Tax Cuts…"* — a celebrity Twitter rant article.

## Files

| File | What it is |
|---|---|
| `train.py` | Loads Kaggle ISOT data, cleans it, trains both models, picks the deployable one, saves it |
| `app.py` | Streamlit demo — paste text, get REAL/FAKE + confidence |
| `model/fake_news_model.joblib` | Trained TF-IDF + Logistic Regression pipeline |
| `data/Fake.csv` | Raw fake news articles (23,481 rows) |
| `data/True.csv` | Raw real news articles (21,417 rows) |
| `data/kaggle_train.csv` | Cleaned training set (35,918 rows) |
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


## Research methodology

1. **Dataset:** The Kaggle ISOT Fake and Real News dataset was used, combining fake and real news articles into a labelled binary-classification dataset (FAKE / REAL).
2. **Pre-processing:** Article title and body text were combined as the input text; rows with no usable text were dropped, leaving 44,898 articles (23,481 fake / 21,417 real).
3. **Train/test split:** The cleaned data was divided with a stratified 80/20 split (`random_state=42`) into a training set of 35,918 articles and a held-out test set of 8,980 articles, so reported performance is measured on articles not used for training.
4. **Features and model:** Text was converted to TF-IDF features (word 1–2 grams, 15,000 features, English stop words removed, sublinear TF) and classified with Logistic Regression (`max_iter=1000`, `C=1.0`). A TF-IDF + PassiveAggressiveClassifier was also trained as a comparison model (99.73% test accuracy), but Logistic Regression was deployed because it provides the confidence scores (`predict_proba`) the demo needs.
5. **Evaluation:** Models were compared on the held-out test set using accuracy, precision, recall and F1-score. The selected TF-IDF + Logistic Regression model achieved **99.23% test accuracy**.
6. **Deployment:** The trained pipeline was saved and served through a Streamlit demo that returns a REAL/FAKE prediction with a confidence score for pasted headlines or articles.

## Limitations

- **Source-style bias:** The real articles are almost all from Reuters, whose recognisable style (for example, datelines) the model may partly learn instead of learning to judge truthfulness. Performance on other outlets is therefore likely to be lower.
- **Limited time period and coverage:** The articles are mainly from 2016–2017 and focus largely on US politics and world news. Newer events, other countries and non-English (for example, Urdu) text may perform worse.
- **Word patterns, not fact-checking:** The model learns statistical word patterns rather than verifying facts. A well-written false article using familiar wording can fool it, and a true article with unusual wording can be flagged incorrectly.
- **Single-dataset evaluation:** Results are reported on one held-out split of one dataset, with no external or cross-source validation reported, so generalisation to unseen sources and topics remains untested.
- **Short or context-poor inputs:** Very short headlines provide far less textual evidence than full articles, so predictions on them should be treated with extra caution.

This tool is intended to support judgement, not replace it: always check the original source before sharing a story.
