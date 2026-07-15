"""
preprocess_en.py
----------------
영어 이메일 피싱 데이터 전처리 스크립트.
입력 : data/raw/merged_emails.csv  (columns: text, label)
출력 : data/processed/cleaned_emails_en.csv
"""

import os
import re
import pandas as pd
from sklearn.model_selection import train_test_split

# ── 경로 설정 ───────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW_DIR    = os.path.join(BASE_DIR, "data", "raw")
PROC_DIR   = os.path.join(BASE_DIR, "data", "processed")
os.makedirs(PROC_DIR, exist_ok=True)


# ── 텍스트 정제 ─────────────────────────────────────────────
def clean_text_en(text: str) -> str:
    """영어 이메일 텍스트 정제"""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", "", text)   # URL 제거
    text = re.sub(r"\S+@\S+", "", text)            # 이메일 주소 제거
    text = re.sub(r"[^a-z0-9\s]", "", text)        # 영숫자·공백만 유지
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ── 데이터 로딩 ─────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    for enc in ["utf-8", "utf-8-sig", "latin-1"]:
        try:
            df = pd.read_csv(path, encoding=enc)
            print(f"  로드 성공 ({enc}): {path}  shape={df.shape}")
            return df
        except UnicodeDecodeError:
            continue
    raise ValueError(f"인코딩 감지 실패: {path}")


# ── 메인 전처리 파이프라인 ────────────────────────────────────
def preprocess_en(input_file: str = "merged_emails.csv",
                  output_file: str = "cleaned_emails_en.csv") -> pd.DataFrame:

    raw_path = os.path.join(RAW_DIR, input_file)
    out_path = os.path.join(PROC_DIR, output_file)

    print(f"[영어 전처리] 로드: {raw_path}")
    df = load_data(raw_path)

    # 컬럼 정규화
    if "text" not in df.columns or "label" not in df.columns:
        df = df.iloc[:, :2]
        df.columns = ["text", "label"]

    # 결측·중복 제거
    before = len(df)
    df = df.dropna(subset=["text", "label"]).drop_duplicates(subset=["text"])
    print(f"  결측·중복 제거: {before} → {len(df)}")

    # 라벨 숫자 변환
    if df["label"].dtype == object:
        label_map = {"safe": 0, "ham": 0, "phishing": 1, "spam": 1}
        df["label"] = df["label"].str.lower().map(label_map)
        df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)

    # 텍스트 정제
    df["text"] = df["text"].apply(clean_text_en)
    df = df[df["text"].str.len() > 0].reset_index(drop=True)

    # 라벨 분포 출력
    print("  라벨 분포:")
    print(df["label"].value_counts().to_string())

    # 저장
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"  저장 완료: {out_path}  ({len(df)} rows)")

    X_train, X_test, _, _ = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )
    print(f"  학습용: {len(X_train)}, 테스트용: {len(X_test)}")
    return df


if __name__ == "__main__":
    preprocess_en()
