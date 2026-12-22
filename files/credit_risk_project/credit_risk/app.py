from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Credit Risk Predictor", layout="centered")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"

@st.cache_resource
def load_bundle():
    if not MODEL_PATH.exists():
        st.error(f"Model file not found at: {MODEL_PATH}")
        st.stop()
    return joblib.load(MODEL_PATH)

bundle = load_bundle()
model = bundle["model"]
X = bundle["sample"]

st.title("Credit Risk Predictor")
st.caption("Educational demo. Not for real lending decisions.")

row = {}
for col in X.columns:
    label = col.replace("_", " ").title()
    s = X[col].dropna()
    if pd.api.types.is_numeric_dtype(s):
        if pd.api.types.is_integer_dtype(s):
            row[col] = st.number_input(
                label,
                min_value=int(s.min()),
                max_value=int(s.max()),
                value=int(s.median()),
                step=1,
            )
        else:
            row[col] = st.number_input(
                label,
                min_value=float(s.min()),
                max_value=float(s.max()),
                value=float(s.median()),
            )
    else:
        options = sorted(s.astype(str).unique())
        row[col] = st.selectbox(label, options)

if st.button("Assess risk"):
    input_df = pd.DataFrame([row])
    p = float(model.predict_proba(input_df)[0, 1])
    st.metric("Model risk score (bad credit)", f"{p:.0%}")
    if p >= 0.5:
        st.warning("Flag for closer human review.")
    else:
        st.success("Lower risk. Human review still applies.")
