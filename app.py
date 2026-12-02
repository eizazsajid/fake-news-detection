"""Fake News Detection — Streamlit demo.

Rebuild of Eizaz Sajid's Final Year Project (BSc AI, Islamia University
of Bahawalpur). Paste a news headline or article and the trained
TF-IDF + Logistic Regression model predicts REAL or FAKE with confidence.

Run:  streamlit run app.py
"""

import os

import joblib
import streamlit as st

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "model", "fake_news_model.joblib")

EXAMPLE_REAL = (
    "MINSK (Reuters) - In the shadow of disused Soviet-era factories in "
    "Minsk, a street lined with eclectic bars, art galleries and yoga "
    "studios has become a haven from the vigilant eyes of the Belarussian "
    "authorities.  This place is like an island,  said Yegor, 21, who "
    "works at  popular bar Hooligan.  It s the street of freedom.  The "
    "government of President Alexander Lukashenko, who has ruled Belarus "
    "for the past 23 years and has boasted that he is  the last and only "
    "dictator in Europe  ,has little tolerance for any opposition. A "
    "powerful police force and feared state security  keep citizens in ch"
)
EXAMPLE_FAKE = (
    "CHER AND ROSIE In Desperation Mode Over Tax Cuts…Illegal Bribes and "
    "“Hate You” Tweets Offered to GOP Has-been liberal celebrities took to "
    "twitter to voice their displeasure and to offer bribes to change "
    "votes. Rosie, Rosie, Rosie she knows better than to throw millions "
    "at politicians. she just made herself look like a fool with the tweet "
    "below:so how about this i promise to give 2 million dollars to "
    "senator susan collins and 2 million to senator jeff flakeif they "
    "vote NO NO I WILL NOT KILL AMERICANS FOR THE SUOER RICH DM me susan "
    "DM me jeff no shit 2 million casheach  ROSIE (@Rosie) December 2"
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def main():
    st.set_page_config(page_title="Fake News Detection", page_icon="📰")
    st.title("📰 Fake News Detection")
    st.write(
        "Final Year Project — BSc Artificial Intelligence, "
        "Islamia University of Bahawalpur (rebuilt 2026). "
        "Paste a news headline or article below and the model predicts "
        "**REAL** or **FAKE**."
    )
    st.caption(
        "Model: TF-IDF + Logistic Regression, trained on the Kaggle "
        "\"Fake and real news\" dataset (ISOT, 44,897 articles). "
        "Test accuracy: 99.29% — see README.md for the honest limits "
        "of this model."
    )

    model = load_model()

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Try a REAL example"):
            st.session_state["text"] = EXAMPLE_REAL
    with col2:
        if st.button("Try a FAKE example"):
            st.session_state["text"] = EXAMPLE_FAKE

    text = st.text_area(
        "News text",
        value=st.session_state.get("text", ""),
        height=120,
        placeholder="Paste a news headline or article here...",
    )

    if st.button("Check", type="primary"):
        if not text.strip():
            st.warning("Please paste some news text first.")
        else:
            pred = model.predict([text])[0]
            proba = model.predict_proba([text])[0]
            confidence = float(proba[pred])
            if pred == 1:
                st.success(f"✅ REAL — confidence {confidence:.0%}")
            else:
                st.error(f"🚨 FAKE — confidence {confidence:.0%}")
            st.progress(confidence)
            st.write(
                f"Real: {proba[1]:.0%} &nbsp;|&nbsp; Fake: {proba[0]:.0%}"
            )
            st.info(
                "This is a prediction, not proof. The model learned word "
                "patterns from 2016–2017 US news — always check the source "
                "before sharing."
            )


if __name__ == "__main__":
    main()
