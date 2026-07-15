"""
preprocess_kr.py
----------------
한국어 피싱 대화 데이터 전처리 스크립트.
두 가지 CSV 구조를 자동 감지하여 처리합니다.

[구조 A] data4.csv, data5.csv
  - 헤더 없음, 라벨 컬럼 없음
  - 모든 셀이 [피싱범]/[피해자] 태그 포함 대화
  - [피싱범] 발화 → label=1 (피싱)
  - 인코딩: cp949

[구조 B] data6.csv
  - 헤더 없음, 컬럼 0 = 라벨(0/1)
  - 나머지 셀이 [상대]/[나] 태그 포함 대화
  - [상대] 발화 추출, label은 컬럼 0에서
  - 인코딩: utf-8-sig

출력 : data/processed/cleaned_messages_kr.csv
"""

import os
import re
import pandas as pd
from sklearn.model_selection import train_test_split

# ── 경로 설정 ───────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW_DIR  = os.path.join(BASE_DIR, "data", "raw")
PROC_DIR = os.path.join(BASE_DIR, "data", "processed")
os.makedirs(PROC_DIR, exist_ok=True)

# 시각 태그 제거 (예: [오후 2:19])
TIME_PATTERN = re.compile(r'\[오[전후]\s*\d+:\d+\]')


# ── 텍스트 정제 ─────────────────────────────────────────────
def clean_text_kr(text: str) -> str:
    """한국어 피싱 메시지 텍스트 정제"""
    text = TIME_PATTERN.sub("", text)                # 시각 태그 제거
    text = re.sub(r"http\S+|www\.\S+", "", text)     # URL 제거
    text = re.sub(r"\S+@\S+", "", text)              # 이메일 제거
    text = re.sub(r"[^가-힣a-zA-Z0-9\s]", "", text)  # 한글·영숫자·공백 유지
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ── CSV 인코딩 자동 감지 ────────────────────────────────────
def _read_csv(path: str, **kwargs) -> pd.DataFrame:
    for enc in ["utf-8-sig", "utf-8", "cp949", "euc-kr", "latin-1"]:
        try:
            df = pd.read_csv(path, encoding=enc, **kwargs)
            # 한글이 정상 읽혔는지 확인
            sample = df.iloc[0, 0] if not df.empty else ""
            if "ÇÇ" in str(sample) or "ÃÃ" in str(sample):
                continue  # 깨진 경우 다음 인코딩 시도
            print(f"  로드 성공 ({enc}): {os.path.basename(path)}  shape={df.shape}")
            return df
        except (UnicodeDecodeError, pd.errors.ParserError):
            continue
    raise ValueError(f"인코딩 감지 실패: {path}")


# ── 구조 A 파싱: data4, data5 ─────────────────────────────
def _parse_type_a(path: str) -> pd.DataFrame:
    """
    [피싱범] 발화 → label=1 추출
    라벨 컬럼이 없으므로 모든 대화가 피싱 데이터 (label=1)
    """
    df_raw = _read_csv(path, header=None)
    texts, labels = [], []

    for _, row in df_raw.iterrows():
        full_text = " ".join(str(c) for c in row if not pd.isna(c))
        # [피싱범] 발화 추출
        utterances = re.findall(
            r'\[피싱범\]\s*(?:\[오[전후]\s*\d+:\d+\])?\s*(.*?)(?=\[피싱범\]|\[피해자\]|$)',
            full_text
        )
        for utt in utterances:
            utt = utt.strip()
            if utt:
                texts.append(utt)
                labels.append(1)  # 모두 피싱 메시지

    return pd.DataFrame({"text": texts, "label": labels})


# ── 구조 B 파싱: data6 ────────────────────────────────────
def _parse_type_b(path: str) -> pd.DataFrame:
    """
    컬럼 0 = 라벨(0/1), [상대] 발화 추출
    """
    df_raw = _read_csv(path, header=None)
    texts, labels = [], []

    for _, row in df_raw.iterrows():
        try:
            label = int(row[0])
        except (ValueError, TypeError):
            continue
        if label not in (0, 1):
            continue

        full_text = " ".join(str(c) for c in row[1:] if not pd.isna(c))
        utterances = re.findall(
            r'(?:\[상대\])\s*(?:\[오[전후]\s*\d+:\d+\])?\s*(.*?)(?=\[상대\]|\[나\]|$)',
            full_text
        )
        for utt in utterances:
            utt = utt.strip()
            if utt:
                texts.append(utt)
                labels.append(label)

    return pd.DataFrame({"text": texts, "label": labels})


# ── 파일별 파서 선택 ─────────────────────────────────────
FILE_PARSERS = {
    "data4.csv": _parse_type_a,
    "data5.csv": _parse_type_a,
    "data6.csv": _parse_type_b,
}


# ── 메인 전처리 파이프라인 ────────────────────────────────────
def preprocess_kr(input_files: list = None,
                  output_file: str = "cleaned_messages_kr.csv") -> pd.DataFrame:

    if input_files is None:
        input_files = list(FILE_PARSERS.keys())

    all_dfs = []
    for fname in input_files:
        fpath = os.path.join(RAW_DIR, fname)
        if not os.path.exists(fpath):
            print(f"  ⚠️  파일 없음, 건너뜀: {fpath}")
            continue

        parser = FILE_PARSERS.get(fname, _parse_type_b)
        df_part = parser(fpath)
        print(f"  {fname}: {len(df_part)} 발화 추출")
        all_dfs.append(df_part)

    if not all_dfs:
        raise FileNotFoundError("처리할 파일이 없습니다.")

    df = pd.concat(all_dfs, ignore_index=True)

    # 결측·중복 제거
    before = len(df)
    df = df.dropna(subset=["text"]).drop_duplicates(subset=["text"])
    print(f"  결측·중복 제거: {before} → {len(df)}")

    # 텍스트 정제
    df["text"] = df["text"].apply(clean_text_kr)
    df = df[df["text"].str.len() > 0].reset_index(drop=True)
    df["label"] = df["label"].astype(int)

    # 라벨 분포
    print("  라벨 분포:")
    print(df["label"].value_counts().to_string())

    # 저장
    out_path = os.path.join(PROC_DIR, output_file)
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"  저장 완료: {out_path}  ({len(df)} rows)")

    # 라벨이 1개뿐이면 stratify 불가 → 경고만 출력
    if df["label"].nunique() > 1:
        X_train, X_test, _, _ = train_test_split(
            df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
        )
        print(f"  학습용: {len(X_train)}, 테스트용: {len(X_test)}")
    else:
        print(f"  ⚠️  라벨 종류가 1개뿐 — 정상(label=0) 데이터를 추가하는 것을 권장합니다.")

    return df


if __name__ == "__main__":
    preprocess_kr()
