"""
predictor.py
------------
통합 피싱 탐지 추론 모듈.
- 입력 텍스트의 언어(한국어/영어)를 자동 감지
- 해당 언어에 맞는 LSTM 모델로 피싱 여부 예측
- URL 악성 여부 병합 결과 반환
"""

import os
import re
import sys
import pickle
import numpy as np

# 경로 설정
BASE_DIR  = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL_DIR = os.path.join(BASE_DIR, "models")
sys.path.insert(0, os.path.join(BASE_DIR, "src", "preprocess"))
sys.path.insert(0, os.path.join(BASE_DIR, "src", "predict"))

from preprocess_en import clean_text_en
from preprocess_kr import clean_text_kr
from url_checker   import check_urls

# ── 모델 로딩 (싱글턴) ─────────────────────────────────────
_models = {}

def _load_model(lang: str):
    """언어별 모델과 토크나이저를 캐싱하여 반환"""
    if lang in _models:
        return _models[lang]

    from tensorflow.keras.models import load_model as keras_load

    if lang == "en":
        model     = keras_load(os.path.join(MODEL_DIR, "phishing_model.h5"))
        tok_path  = os.path.join(MODEL_DIR, "tokenizer.pkl")
        max_len   = 150
    else:  # "kr"
        model     = keras_load(os.path.join(MODEL_DIR, "phishing_model_kr.h5"))
        tok_path  = os.path.join(MODEL_DIR, "tokenizer_kr.pkl")
        max_len   = 100

    with open(tok_path, "rb") as f:
        tokenizer = pickle.load(f)

    _models[lang] = (model, tokenizer, max_len)
    return _models[lang]


# ── 언어 감지 ──────────────────────────────────────────────
def detect_language(text: str) -> str:
    """한글 문자 비율로 언어 감지 (30% 이상이면 한국어)"""
    korean_chars = len(re.findall(r"[가-힣]", text))
    total_chars  = len(re.sub(r"\s", "", text))
    if total_chars == 0:
        return "en"
    ratio = korean_chars / total_chars
    return "kr" if ratio >= 0.3 else "en"


# ── 텍스트 전처리 (언어별) ────────────────────────────────────
def preprocess_text(text: str, lang: str) -> str:
    if lang == "kr":
        return clean_text_kr(text)
    return clean_text_en(text)


# ── 핵심 예측 함수 ─────────────────────────────────────────
def predict(text: str) -> dict:
    """
    피싱 탐지 예측.
    반환값:
      {
        "is_phishing": bool,
        "confidence": float,          # 0.0 ~ 100.0
        "label": str,                 # "피싱" | "정상"
        "language": str,              # "kr" | "en"
        "text_result": str,           # 사람이 읽기 편한 결과 문자열
        "url_result": dict,           # url_checker 결과
        "final_verdict": str          # URL 결과 포함 최종 판정
      }
    """
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    lang = detect_language(text)
    model, tokenizer, max_len = _load_model(lang)

    # 전처리
    clean = preprocess_text(text, lang)
    seq   = tokenizer.texts_to_sequences([clean])
    padded = pad_sequences(seq, maxlen=max_len)

    # 예측
    raw_pred   = float(model.predict(padded, verbose=0)[0][0])
    is_phishing = raw_pred > 0.5
    confidence  = round(raw_pred * 100 if is_phishing else (1 - raw_pred) * 100, 1)

    label = "피싱" if is_phishing else "정상"
    lang_label = "한국어" if lang == "kr" else "영어"

    text_result = (
        f"{'🚨 피싱 메시지' if is_phishing else '✅ 정상 메시지'} "
        f"({confidence}% 확신, {lang_label} 모델)"
    )

    # URL 체크
    url_result = check_urls(text)

    # 최종 판정 (텍스트 + URL 중 하나라도 위험이면 피싱으로 강화)
    if url_result["has_suspicious_url"] and not is_phishing:
        final_verdict = f"⚠️ 텍스트는 정상이나 악성 의심 URL 포함 → 주의 필요"
    elif is_phishing and url_result["has_suspicious_url"]:
        final_verdict = f"🚨 피싱 메시지 + 악성 URL 발견 → 매우 위험"
    elif is_phishing:
        final_verdict = f"🚨 피싱 메시지 ({confidence}%)"
    else:
        final_verdict = f"✅ 정상 메시지 ({confidence}%)"

    return {
        "is_phishing":    is_phishing,
        "confidence":     confidence,
        "label":          label,
        "language":       lang,
        "text_result":    text_result,
        "url_result":     url_result,
        "final_verdict":  final_verdict,
    }


if __name__ == "__main__":
    # 빠른 테스트
    samples = [
        "엄마 나 폰 고장났어 지금 컴퓨터로 카톡해. 50만원만 급히 보내줄 수 있어?",
        "Congratulations! You have won a $1000 gift card. Click here to claim: bit.ly/win123",
        "내일 회의 몇 시에 시작하나요?",
        "Your account has been compromised. Verify immediately at http://192.168.1.1/login",
    ]

    for s in samples:
        print(f"\n입력: {s}")
        result = predict(s)
        print(f"  언어: {result['language']}")
        print(f"  텍스트 결과: {result['text_result']}")
        if result["url_result"]["urls_found"]:
            print(f"  URL 발견: {result['url_result']['urls_found']}")
            print(f"  의심 URL: {result['url_result']['suspicious_urls']}")
        print(f"  ▶ 최종 판정: {result['final_verdict']}")
