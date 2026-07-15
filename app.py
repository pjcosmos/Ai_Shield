"""
app.py
------
AI Shield — 피싱 탐지 웹 서버 (단일 진입점)
영어/한국어 입력을 자동 감지하여 적절한 LSTM 모델로 탐지하고
악성 URL 분석 결과도 함께 반환합니다.
"""

import os
import sys

# src 경로 등록
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, "src", "predict"))
sys.path.insert(0, os.path.join(BASE_DIR, "src", "preprocess"))

from flask import Flask, render_template, request, jsonify
from predictor import predict

app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        user_input = request.form.get("message_text", "").strip()
        if user_input:
            result = predict(user_input)
    return render_template("index.html", result=result)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON API 엔드포인트"""
    data = request.get_json(silent=True) or {}
    text = data.get("text", "").strip()
    if not text:
        return jsonify({"error": "텍스트를 입력해주세요."}), 400
    result = predict(text)
    return jsonify(result)


if __name__ == "__main__":
    print("🔥 AI Shield Flask 서버 시작")
    app.run(debug=True, host="0.0.0.0", port=5000)
