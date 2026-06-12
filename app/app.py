import streamlit as st
import joblib
import re
import string
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download stopwords once
nltk.download('stopwords')

# Load model and vectorizer
model = joblib.load("../model/fake_news_model.pkl")
vectorizer = joblib.load("../model/tfidf_vectorizer.pkl")

# NLP setup
ps = PorterStemmer()
stop_words = set(stopwords.words("english"))

# Cleaning function
def clean_text(text):

    text = str(text)

    text = text.lower()

    text = re.sub(r'http\S+', '', text)

    text = re.sub(r'\d+', '', text)

    text = text.translate(
        str.maketrans('', '', string.punctuation)
    )

    words = text.split()

    words = [
        ps.stem(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)

# Streamlit UI
st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰"
)

st.title("📰 Fake News Detection Using ML & NLP")

st.write(
    "Enter a news article below and check whether it is Fake or Real."
)

news_text = st.text_area(
    "Paste News Article Here",
    height=250
)

if st.button("Predict"):

    if news_text.strip() == "":
        st.warning("Please enter some news text.")

    else:

        cleaned_text = clean_text(news_text)

        vector = vectorizer.transform([cleaned_text])

        prediction = model.predict(vector)

        if prediction[0] == 0:
            st.error("🚨 Fake News")
        else:
            st.success("✅ Real News")