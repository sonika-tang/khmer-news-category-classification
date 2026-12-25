
"""Demo: paste a Khmer news article and predict its category.

Run:
    streamlit run demo/app.py
"""

import sys
from pathlib import Path

import joblib
import streamlit as st


# Import project preprocessing utilities
sys.path.insert(
    0,
    str(Path(__file__).resolve().parent.parent / "notebooks")
)

from utils import clean_text, path, segment
# ============================================================
# Streamlit Configuration
# ============================================================

st.set_page_config(
    page_title="Khmer News Classifier",
    page_icon="📰",
    layout="centered",
)


# ============================================================
# Model Configuration
# ============================================================

MODELS_DIR = path("models_dir")
MAX_LEN = 512

MODEL_FILES = {
    "TF-IDF + SVM Raw": {
        "type": "svm",
        "file": MODELS_DIR / "tfidf_svm_raw.joblib",
    },
    "TF-IDF + SVM Clean": {
        "type": "svm",
        "file": MODELS_DIR / "tfidf_svm_clean.joblib",
    },
    "TF-IDF + Logistic Regression": {
        "type": "logreg",
        "file": MODELS_DIR / "tfidf_logreg_clean.joblib",
    },
    "XLM-RoBERTa": {
        "type": "xlmr",
        "file": MODELS_DIR / "xlmr",
    },
}


# ============================================================
# Model Loading
# ============================================================

@st.cache_resource
def load_model(model_type, model_file):
    """Load the selected model once and cache it."""

    if model_type == "xlmr":
        from transformers import pipeline

        return pipeline(
            "text-classification",
            model=str(model_file),
            truncation=True,
            max_length=MAX_LEN,
        )

    return joblib.load(model_file)


# ============================================================
# Prediction
# ============================================================

def predict_category(model, text, model_type):
    """Preprocess text and predict its category."""

    cleaned = clean_text(text)

    if model_type == "xlmr":
        # XLM-R uses cleaned text without Khmer segmentation.
        result = model(cleaned)[0]
        return result["label"]

    # Classical ML models use Khmer segmentation.
    processed = segment(cleaned)
    prediction = model.predict([processed])[0]

    return prediction


# ============================================================
# Streamlit Interface
# ============================================================

st.title("Khmer News Category Classifier")
st.markdown(
    """
    Enter a Khmer news headline or article and select a machine
    learning model to predict its news category.
    """
)
# Model selection
selected_model = st.selectbox(
    "Select Classification Model",
    options=list(MODEL_FILES.keys()),
    index=0,
)

model_config = MODEL_FILES[selected_model]
model_type = model_config["type"]
model_file = model_config["file"]

st.caption(f"Selected model: {selected_model}")

# Article input
article = st.text_area(
    "Khmer News Article",
    placeholder="Paste your Khmer news headline and article here...",
    height=200,
)

st.caption("Your submitted article is processed for prediction and is not saved by this application.")

# Prediction
if st.button("Predict Category", type="primary", use_container_width=True):

    if not article.strip():
        st.warning("Please enter a Khmer news article first.")

    elif not model_file.exists():
        st.error(
            f"Model not found: {model_file}\n\n"
            "Please download the trained model before running the demo."
        )

    else:
        try:
            with st.spinner(f"Loading {selected_model} and analyzing article..."):

                model = load_model(
                    model_type,
                    str(model_file),
                )

                prediction = predict_category(
                    model,
                    article,
                    model_type,
                )

            st.success("Prediction completed!")
            st.markdown(f"### Predicted Category: {prediction}")

        except Exception as error:
            st.error(f"Prediction failed: {error}")

st.divider()

st.caption(
    "Khmer News Classification Project | Fundamental of Machine Learning"
)
