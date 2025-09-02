import streamlit as st
import joblib

# Load model and vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

st.title("🌍 Language Detection App")
st.write("Enter a sentence, and the model will predict its language.")

# Input text
sentence = st.text_area("Enter your text here:")

# Prediction
if st.button("Detect Language"):
    if sentence.strip() == "":
        st.warning("Please enter a sentence.")
    else:
        X = vectorizer.transform([sentence])   # convert to features
        prediction = model.predict(X)[0]
        st.success(f"🔎 Detected Language: **{prediction}**")
