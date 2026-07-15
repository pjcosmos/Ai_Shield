import pandas as pd
import numpy as np
import re
import pickle
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# 데이터 로딩
df = pd.read_csv('cleaned_phishing_data6.csv')  # 한글 전처리된 파일 사용
texts = df['text'].astype(str)
labels = df['label'].values

# 간단한 한글 전처리 함수
def preprocess(text):
    text = re.sub(r'[^ㄱ-ㅎ가-힣\s]', '', text)  # 한글, 공백만 남김
    text = re.sub(r'\s+', ' ', text).strip()
    return text

texts = texts.apply(preprocess)

# 토크나이저
tokenizer = Tokenizer(num_words=10000, oov_token="<OOV>")
tokenizer.fit_on_texts(texts)
sequences = tokenizer.texts_to_sequences(texts)
max_len = 100
X = pad_sequences(sequences, maxlen=max_len)
y = labels

# 훈련/테스트 분할
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# 모델 구성
model = Sequential([
    Embedding(input_dim=10000, output_dim=128, input_length=max_len),
    LSTM(64),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

# 모델 학습
model.fit(X_train, y_train, epochs=5, batch_size=64, validation_split=0.1, verbose=1)

# 평가
y_pred = (model.predict(X_test) > 0.5).astype(int)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

# 모델 저장
model.save("phishing_model_kr.h5")

# 토크나이저 저장
with open("tokenizer_kr.pkl", "wb") as f:
    pickle.dump(tokenizer, f)