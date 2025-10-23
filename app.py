# app.py
import streamlit as st
from transformers import pipeline

@st.cache_resource
def load_model():
    return pipeline("sentiment-analysis")

model = load_model()

st.title("AI Sentiment Analyzer")
st.write("Type something and I'll tell you if it's Positive or Negative.")

text = st.text_area("Enter text here:", height=150)

if st.button("Analyze"):
    if not text.strip():
        st.warning("Please type something.")
    else:
        with st.spinner("Analyzing..."):
            res = model(text)[0]
            label = res["label"]
            score = res["score"]
        if score < 0.60:
            st.info(f"Maybe Neutral — confidence {score:.2f}")
        else:
            if label == "POSITIVE":
                st.success(f"Positive ✅  (confidence: {score:.2f})")
            else:
                st.error(f"Negative ❌  (confidence: {score:.2f})")
