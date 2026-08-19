import streamlit as st
import joblib
import re

# -----------------------------
# Load model and vectorizer
# -----------------------------

model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")


# -----------------------------
# Text cleaning
# Same cleaning used during training
# -----------------------------

def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# -----------------------------
# Prediction
# -----------------------------

def predict_sentiment(text):

    cleaned = clean_text(text)

    vectorized_text = vectorizer.transform([cleaned])

    prediction = model.predict(vectorized_text)[0]

    probability = model.predict_proba(vectorized_text)[0]

    if prediction == 1:
        sentiment = "Positive 😊"
        confidence = probability[1]
    else:
        sentiment = "Negative 😠"
        confidence = probability[0]

    return sentiment, confidence


# -----------------------------
# Streamlit UI
# -----------------------------

st.set_page_config(
    page_title="Review Sentiment Analyzer",
    page_icon="😊",
    layout="centered"
)

st.title("🛍️ Review Sentiment Analyzer")

st.write(
    "Enter a product review and the AI model will predict "
    "whether the sentiment is positive or negative."
)

review = st.text_area(
    "Enter your review:",
    placeholder="Example: This product is amazing. I absolutely loved it!",
    height=150
)


if st.button("Analyze Sentiment"):

    if review.strip() == "":
        st.warning("Please enter a review.")

    else:

        sentiment, confidence = predict_sentiment(review)

        st.subheader("Prediction")

        if sentiment.startswith("Positive"):
            st.success(sentiment)
        else:
            st.error(sentiment)

        st.write(
            f"Confidence: **{confidence * 100:.2f}%**"
        )

        st.progress(float(confidence))


# -----------------------------
# Example reviews
# -----------------------------

st.divider()

st.subheader("Try an example")

col1, col2 = st.columns(2)

with col1:

    if st.button("Positive Example"):
        example = "Absolutely loved this product. It tastes amazing!"
        sentiment, confidence = predict_sentiment(example)

        st.write(example)
        st.success(sentiment)
        st.write(f"Confidence: {confidence * 100:.2f}%")


with col2:

    if st.button("Negative Example"):
        example = "This product broke after one use. Total waste of money."
        sentiment, confidence = predict_sentiment(example)

        st.write(example)
        st.error(sentiment)
        st.write(f"Confidence: {confidence * 100:.2f}%")