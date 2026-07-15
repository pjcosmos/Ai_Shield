"""
train_kr.py
-----------
한국어 피싱 메시지 LSTM 학습 스크립트.
입력 : data/processed/cleaned_messages_kr.csv
출력 : models/phishing_model_kr.h5, models/tokenizer_kr.pkl
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

# 경로 설정
BASE_DIR  = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROC_DIR  = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# 학습 전처리 (추론과 공유되는 동일 함수)
sys.path.insert(0, os.path.join(BASE_DIR, "src", "preprocess"))
from preprocess_kr import clean_text_kr

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding, Bidirectional, LSTM, Dropout, Dense, GlobalMaxPooling1D
)
from tensorflow.keras.callbacks import EarlyStopping

# ── 하이퍼파라미터 ─────────────────────────────────────────
VOCAB_SIZE  = 10000
MAX_LEN     = 100
EMBED_DIM   = 128
LSTM_UNITS  = 64
EPOCHS      = 10
BATCH_SIZE  = 32
TEST_RATIO  = 0.2
RANDOM_SEED = 42


def train():
    # 1) 데이터 로드
    data_path = os.path.join(PROC_DIR, "cleaned_messages_kr.csv")
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"전처리 데이터 없음: {data_path}\n"
            "먼저 python src/preprocess/preprocess_kr.py 를 실행하세요."
        )

    df = pd.read_csv(data_path, encoding="utf-8-sig")
    # 추론과 동일한 전처리 함수 적용 (Train/Serve Skew 방지)
    df["text"] = df["text"].astype(str).apply(clean_text_kr)
    df = df[df["text"].str.len() > 0].dropna(subset=["label"]).reset_index(drop=True)
    df["label"] = df["label"].astype(int)

    print(f"[한국어 학습] 총 샘플: {len(df)}")
    print(df["label"].value_counts().to_string())

    # 2) 토크나이저 & 패딩
    tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
    tokenizer.fit_on_texts(df["text"])
    X = pad_sequences(tokenizer.texts_to_sequences(df["text"]), maxlen=MAX_LEN)
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_RATIO, random_state=RANDOM_SEED, stratify=y
    )

    # 3) 모델 구성 (Bidirectional LSTM)
    model = Sequential([
        Embedding(input_dim=VOCAB_SIZE, output_dim=EMBED_DIM, input_length=MAX_LEN),
        Bidirectional(LSTM(LSTM_UNITS, return_sequences=True)),
        Dropout(0.4),
        GlobalMaxPooling1D(),
        Dense(32, activation="relu"),
        Dropout(0.3),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    model.summary()

    # 4) 학습
    early_stop = EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)
    model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.1,
        callbacks=[early_stop],
        verbose=1,
    )

    # 5) 평가
    y_pred = (model.predict(X_test) > 0.5).astype(int)
    print("\n[평가 결과]")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    
    unique_labels = sorted(list(set(y_test) | set(y_pred.flatten())))
    target_names = ["정상" if l == 0 else "피싱" for l in unique_labels]
    print(classification_report(y_test, y_pred, labels=unique_labels, target_names=target_names))

    # 6) 저장
    model_path = os.path.join(MODEL_DIR, "phishing_model_kr.h5")
    tok_path   = os.path.join(MODEL_DIR, "tokenizer_kr.pkl")
    model.save(model_path)
    with open(tok_path, "wb") as f:
        pickle.dump(tokenizer, f)
    print(f"\n✅ 모델 저장: {model_path}")
    print(f"✅ 토크나이저 저장: {tok_path}")


if __name__ == "__main__":
    train()
