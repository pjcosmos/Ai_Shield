# 🛡️ AI Shield — AI 기반 피싱 메시지 탐지

## ⚠️ 실행 환경 주의사항

이 프로젝트는 파이썬 종속성 충돌을 막기 위해 **가상 환경(venv)**에서 실행해야 합니다.

```bash
# 터미널을 새로 열 때마다 반드시 가상 환경 활성화 먼저 실행
source venv/bin/activate

# 실행은 활성화된 가상 환경 안에서 python 명령어로 진행
python src/preprocess/preprocess_en.py
python src/preprocess/preprocess_kr.py
python src/train/train_en.py
python src/train/train_kr.py
python app.py
```

## 프로젝트 구조

```
AI_Shield/
├── data/
│   ├── raw/            # 원본 데이터 (data4~6.csv, merged_emails.csv)
│   └── processed/      # 전처리 완료 데이터
│
├── src/
│   ├── preprocess/
│   │   ├── preprocess_en.py   # 영어 이메일 전처리
│   │   └── preprocess_kr.py   # 한국어 메시지 전처리
│   │
│   ├── train/
│   │   ├── train_en.py        # 영어 모델 학습
│   │   └── train_kr.py        # 한국어 모델 학습
│   │
│   └── predict/
│       ├── predictor.py       # 통합 추론 (언어 자동 감지)
│       └── url_checker.py     # 악성 URL 탐지
│
├── models/             # 저장된 모델 (.h5) 및 토크나이저 (.pkl)
├── templates/          # Flask HTML 템플릿
├── static/             # CSS, JS
└── app.py              # Flask 웹 서버 진입점
```

## 실행 순서

### 1단계: 전처리
```bash
python src/preprocess/preprocess_en.py   # 영어 데이터
python src/preprocess/preprocess_kr.py   # 한국어 데이터
```

### 2단계: 모델 학습 (기존 모델이 있다면 생략 가능)
```bash
python src/train/train_en.py   # 영어 모델
python src/train/train_kr.py   # 한국어 모델
```

### 3단계: 웹 서버 실행
```bash
python app.py
# → http://localhost:5000 접속
```

### API 사용
```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "엄마 나 폰 고장났어 50만원 보내줄 수 있어?"}'
```

## 탐지 기능
- ✅ 영어/한국어 **자동 감지** 후 해당 모델 적용
- ✅ LSTM 기반 텍스트 피싱 분류 (신뢰도 % 출력)
- ✅ **악성 URL 패턴 탐지** (단축 URL, IP 직접 접속, 의심 키워드 등)
- ✅ 텍스트 + URL 통합 최종 판정
