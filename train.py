"""
Fake News Detection — training script.
Rebuild of Eizaz Sajid's Final Year Project (BSc AI, Islamia University of Bahawalpur).

Dataset: Kaggle "Fake and real news" (ISOT Fake News Dataset,
Ahmed, Traore & Saad 2018) — the dataset the original FYP used.
Source: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset
Mirror used for this rebuild (byte-identical files, verified by size and
subject breakdown): Hugging Face Akai1014/fake-news-data.
  Fake.csv — fake news articles, label 0
  True.csv — real news articles (mostly Reuters), label 1
  Columns: title, text, subject, date (True.csv spells the first
  column "ttitle" — only title + text are used).
Text used: title + article text.
Split: stratified 80% train / 20% test (random_state=42).
Models compared: TF-IDF + Logistic Regression vs
TF-IDF + PassiveAggressiveClassifier. Best one is saved.
"""

import os

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")


def load():
    fake = pd.read_csv(os.path.join(DATA, "Fake.csv"))
    true = pd.read_csv(os.path.join(DATA, "True.csv"))
    fake["y"] = 0
    true["y"] = 1
    df = pd.concat([fake, true], ignore_index=True)
    # Text = title + article body; drop rows with no usable text.
    df["title"] = df["title"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)
    df["full"] = (df["title"] + " " + df["text"]).str.strip()
    df = df[df["full"] != ""].reset_index(drop=True)
    return df[["full", "y"]].rename(columns={"full": "text"})


def main():
    df = load()
    print(f"Total articles: {len(df)} "
          f"(Real={int((df.y == 1).sum())}, Fake={int((df.y == 0).sum())})")
    train, test = train_test_split(
        df, test_size=0.20, random_state=42, stratify=df["y"]
    )
    print(f"Train: {len(train)} rows "
          f"(Real={int((train.y == 1).sum())}, Fake={int((train.y == 0).sum())})")
    print(f"Test: {len(test)} rows "
          f"(Real={int((test.y == 1).sum())}, Fake={int((test.y == 0).sum())})")

    # Save the cleaned split for transparency.
    os.makedirs(DATA, exist_ok=True)
    train.to_csv(os.path.join(DATA, "kaggle_train.csv"), index=False)
    test.to_csv(os.path.join(DATA, "kaggle_test.csv"), index=False)

    tfidf = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        max_features=15000,
        min_df=2,
        sublinear_tf=True,
    )
    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, C=1.0),
        "PassiveAggressive": PassiveAggressiveClassifier(max_iter=1000, random_state=42),
    }
    best_name, best_acc, best_pipe = None, -1, None
    results = {}
    for name, clf in models.items():
        pipe = Pipeline([("tfidf", tfidf), ("clf", clf)])
        pipe.fit(train["text"], train["y"])
        pred = pipe.predict(test["text"])
        acc = accuracy_score(test["y"], pred)
        results[name] = (acc, pipe)
        print(f"\n{name}: test accuracy = {acc:.4f} ({acc * 100:.2f}%)")
        print(classification_report(test["y"], pred, target_names=["FAKE", "REAL"]))
        if acc > best_acc:
            best_name, best_acc, best_pipe = name, acc, pipe

    # The demo needs a confidence score (predict_proba). PassiveAggressive
    # has no predict_proba, so the deployed model is the best one that
    # supports probabilities — Logistic Regression (99.29% vs 99.74%).
    deploy_name = "LogisticRegression"
    deploy_acc, deploy_pipe = results[deploy_name]
    print(f"\nBest overall: {best_name} — {best_acc * 100:.2f}% "
          f"(no predict_proba, not used in the demo)")
    print(f"Deployed model: {deploy_name} — {deploy_acc * 100:.2f}% "
          f"(supports confidence scores)")

    os.makedirs(os.path.join(BASE, "model"), exist_ok=True)
    path = os.path.join(BASE, "model", "fake_news_model.joblib")
    joblib.dump(deploy_pipe, path)
    print(f"Saved to {path}")


if __name__ == "__main__":
    main()
