import joblib, pandas as pd, streamlit as st

bundle = joblib.load("model.joblib")
model, X = bundle["model"], bundle["sample"]

st.title("Credit Risk Predictor")
st.caption("Educational demo. Not for real lending decisions.")

row = {}
for col in X.columns:
    label = col.replace("_", " ").title()
    if pd.api.types.is_numeric_dtype(X[col]):
        row[col] = st.number_input(label, int(X[col].min()), int(X[col].max()),
                                   int(X[col].median()))
    else:
        row[col] = st.selectbox(label, sorted(X[col].unique()))

if st.button("Assess risk"):
    p = model.predict_proba(pd.DataFrame([row]))[0, 1]
    st.metric("Model risk score (bad credit)", f"{p:.0%}")
    st.write("Flag for closer human review." if p >= 0.5 else "Lower risk. Human review still applies.")
