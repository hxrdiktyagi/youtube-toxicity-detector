import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('stopwords')
nltk.download('wordnet')

# Load model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    words = [lemmatizer.lemmatize(w) for w in words]
    return " ".join(words)

st.title("YouTube Comment Toxicity Detector")

comment = st.text_area("Enter YouTube Comment:")

if st.button("Predict"):
    cleaned = preprocess(comment)
    vect = vectorizer.transform([cleaned])
    prediction = model.predict(vect)

    if prediction[0] == 1:
        st.error("Toxic Comment ⚠️")
    else:
        st.success("Non-Toxic Comment ✅")
