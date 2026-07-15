import pandas as pd
import re
from sklearn.model_selection import train_test_split

# 1. CSV 파일 불러오기 - 인코딩 설정 + 컬럼명 없음 처리
df = pd.read_csv("data4.csv", encoding="cp949", header=None)

# 2. 첫 번째 열: 메시지(text), 두 번째 열: 라벨(label)이라고 가정
df = df[[0, 1]]
df.columns = ['text', 'label']

# 3. 결측치 및 중복 제거
df = df.dropna()
df = df.drop_duplicates()

# 4. 텍스트 정제 함수 정의
def clean_text(text):
    text = str(text).lower()  # 소문자 변환
    text = re.sub(r"http\S+", "", text)  # URL 제거
    text = re.sub(r"\S+@\S+", "", text)  # 이메일 제거
    text = re.sub(r"[^a-zA-Z0-9가-힣\s]", "", text)  # 특수문자 제거
    text = re.sub(r"\s+", " ", text).strip()  # 공백 정리
    return text

# 5. 정제 함수 적용
df['text'] = df['text'].apply(clean_text)

# 6. 라벨 변환: 예를 들어 'phishing'은 1, 'safe'는 0 (이미 숫자면 생략 가능)
if df['label'].dtype == object:
    df['label'] = df['label'].map({'safe': 0, 'phishing': 1})

# 7. 학습/검증 데이터 분할 (80:20)
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label'], test_size=0.2, random_state=42
)

# 8. 전처리된 전체 데이터 저장 (선택)
df.to_csv("cleaned_phishing_data.csv", index=False, encoding="utf-8-sig")

print("✅ 전처리 완료! 🎉")
print(f"총 샘플 수: {len(df)}, 학습용: {len(X_train)}, 테스트용: {len(X_test)}")
print("원래 데이터 개수:", len(pd.read_csv("data4.csv", encoding="cp949", header=None)))
print("전처리 후 데이터 개수:", len(df))
print("라벨 고유값:", df['label'].unique())
