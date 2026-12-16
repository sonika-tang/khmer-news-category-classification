"""Demo: paste a Khmer news article, get the predicted category.

    streamlit run demo/app.py
"""

import sys
from pathlib import Path

import joblib
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "notebooks"))
from utils import clean_text, path, segment  # noqa: E402

MODEL_FILE = path("models_dir") / "tfidf_svm_clean.joblib"  # TODO: final choice after week 4


@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)


st.title("Khmer News Category Classifier")
text = st.text_area("Paste a Khmer news headline and article", height=250)

if st.button("Predict") and text.strip():
    if not MODEL_FILE.exists():
        st.error(f"Model not found: {MODEL_FILE}. Train it in the notebooks first.")
    else:
        prediction = load_model().predict([segment(clean_text(text))])[0]
        st.subheader(f"Predicted category: {prediction}")
