import pandas as pd
import re
from sklearn.model_selection import train_test_split

# CSV 불러오기 (첫 번째 컬럼: 라벨(0/1), 나머지 컬럼: 대화 셀)
df_raw = pd.read_csv("data6.csv", encoding="utf-8-sig", header=None)

texts = []
labels = []

for _, row in df_raw.iterrows():
    # 첫 번째 컬럼에서 실제 라벨(0 또는 1)을 가져옴
    try:
        label = int(row[0])
    except (ValueError, TypeError):
        continue  # 라벨이 숫자가 아니면 건너뜀

    if label not in (0, 1):
        continue

    # 나머지 컬럼에서 [상대] 발화만 추출 (피싱 메시지 텍스트)
    for cell in row[1:]:
        if pd.isna(cell):
            continue
        cell_str = str(cell)

        # [상대] 발화 추출: 피싱 의심 메시지
        parts = re.findall(r'\[상대\]\s*(.*?)(?=\[상대\]|\[나\]|$)', cell_str)
        for part in parts:
            part = part.strip()
            if part:
                texts.append(part)
                labels.append(label)

# DataFrame 생성
df = pd.DataFrame({'text': texts, 'label': labels})

# 중복 및 결측치 제거
df = df.dropna().drop_duplicates()

# 텍스트 정제 함수
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)          # URL 제거
    text = re.sub(r"\S+@\S+", "", text)          # 이메일 제거
    text = re.sub(r"[^a-zA-Z0-9가-힣\s]", "", text)  # 특수문자 제거
    text = re.sub(r"\s+", " ", text).strip()     # 공백 정리
    return text

df['text'] = df['text'].apply(clean_text)

# 빈 텍스트 제거
df = df[df['text'].str.len() > 0].reset_index(drop=True)

# 학습/검증용 데이터 분할
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
)

# 전처리 완료된 데이터 저장
df.to_csv("cleaned_phishing_data6.csv", index=False, encoding="utf-8-sig")

# 확인용 출력
print("총 데이터 수:", len(df))
print("라벨 분포:\n", df['label'].value_counts())
print("✅ 전처리 완료 및 저장 완료!")