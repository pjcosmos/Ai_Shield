import re
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# 모델 및 토크나이저 로딩
model = load_model("phishing_model_kr.h5")
with open("tokenizer_kr.pkl", "rb") as f:
    tokenizer = pickle.load(f)

max_len = 100

def preprocess(text):
    text = re.sub(r'[^ㄱ-ㅎ가-힣\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def predict(text):
    text = preprocess(text)
    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=max_len)
    pred = model.predict(padded)[0][0]
    return "🚨 피싱 이메일" if pred > 0.5 else "✅ 정상 이메일"