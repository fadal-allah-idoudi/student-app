import joblib
import pandas as pd
import streamlit as st

saved = joblib.load("grid_best_model.joblib")

st.title("Student Pass Prediction")

values = {}
for name, spec in saved["inputs"].items():
    if isinstance(spec, tuple):
        values[name] = st.number_input(name, spec[0], spec[1], spec[2])
    else:
        values[name] = st.selectbox(name, spec)

if st.button("Predict"):
    prob = saved["model"].predict_proba(pd.DataFrame([values]))[0, 1]
    st.subheader("Pass (G3 > 10)" if prob >= 0.5 else "Not pass (G3 <= 10)")
    st.write(f"Estimated chance of passing: {prob:.0%}")
    st.caption("Learning demo only. Do not use it to judge real students.")