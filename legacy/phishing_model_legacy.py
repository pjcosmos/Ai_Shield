import re
import pickle
import numpy as np
import nltk
nltk.download('stopwords')
nltk.download('wordnet')
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# 모델 및 토크나이저 로딩
model = load_model("phishing_model.h5")
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()
max_len = 100

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words]
    seq = tokenizer.texts_to_sequences([' '.join(tokens)])
    padded = pad_sequences(seq, maxlen=max_len)
    return padded

def predict(text):
    x = preprocess(text)
    pred = model.predict(x)[0][0]
    confidence = round(pred * 100, 1)

    if pred > 0.5:
        return f"🚨 피싱 이메일 ({confidence}%)"
    else:
        return f"✅ 정상 이메일 ({100 - confidence}%)"