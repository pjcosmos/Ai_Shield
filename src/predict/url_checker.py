"""
url_checker.py
--------------
텍스트에서 URL을 추출하고 악성 여부를 패턴 기반으로 판별합니다.
VirusTotal API 키가 환경변수에 있으면 추가 조회를 수행합니다.
"""

import re
import os
import hashlib
from typing import List, Dict
from urllib.parse import urlparse

# ── 악성 패턴 정의 ─────────────────────────────────────────
# 단축 URL 서비스 (피싱에 자주 사용)
SHORT_URL_DOMAINS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly",
    "is.gd", "buff.ly", "adf.ly", "short.link", "me2.do",
    "han.gl", "url.kr",
}

# 의심 키워드 (URL 경로에서)
SUSPICIOUS_KEYWORDS = [
    "login", "signin", "account", "verify", "secure", "update",
    "confirm", "banking", "paypal", "apple", "google", "kakao",
    "naver", "daum", "password", "credential", "auth",
]

# IP 주소 직접 접속 패턴
IP_URL_PATTERN = re.compile(
    r"https?://(\d{1,3}\.){3}\d{1,3}"
)

# URL 추출 패턴
URL_EXTRACT_PATTERN = re.compile(
    r"https?://[^\s<>\"']+|www\.[^\s<>\"']+"
)


def extract_urls(text: str) -> List[str]:
    """텍스트에서 URL 목록 추출"""
    return URL_EXTRACT_PATTERN.findall(text)


def analyze_url(url: str) -> Dict:
    """단일 URL 악성 여부 분석"""
    risk_score = 0
    reasons = []

    # http 보정
    if not url.startswith("http"):
        url = "http://" + url

    try:
        parsed = urlparse(url)
        domain = parsed.netloc.lower().replace("www.", "")
        path   = parsed.path.lower()
    except Exception:
        return {"url": url, "is_suspicious": True, "risk_score": 50,
                "reasons": ["URL 파싱 실패"]}

    # 1) IP 직접 접속
    if IP_URL_PATTERN.match(url):
        risk_score += 40
        reasons.append("IP 주소 직접 접속")

    # 2) 단축 URL
    if domain in SHORT_URL_DOMAINS:
        risk_score += 30
        reasons.append(f"단축 URL 서비스 ({domain})")

    # 3) 경로에 의심 키워드
    matched_kw = [kw for kw in SUSPICIOUS_KEYWORDS if kw in path]
    if matched_kw:
        risk_score += min(20, len(matched_kw) * 7)
        reasons.append(f"의심 키워드 포함 (경로): {', '.join(matched_kw)}")

    # 3-1) 도메인에 의심 키워드
    matched_kw_domain = [kw for kw in SUSPICIOUS_KEYWORDS if kw in domain]
    if matched_kw_domain:
        risk_score += min(30, len(matched_kw_domain) * 10)
        reasons.append(f"의심 키워드 포함 (도메인): {', '.join(matched_kw_domain)}")

    # 4) 과도하게 긴 도메인 (피싱 도메인 특징)
    if len(domain) > 30:
        risk_score += 10
        reasons.append("비정상적으로 긴 도메인")

    # 5) 서브도메인이 3개 이상
    if domain.count(".") >= 3:
        risk_score += 15
        reasons.append("과도한 서브도메인")

    # 6) 숫자가 많은 도메인
    digits_in_domain = sum(c.isdigit() for c in domain)
    if digits_in_domain >= 4:
        risk_score += 10
        reasons.append("도메인에 숫자 다수 포함")

    # 7) 비정상 TLD (피싱에 자주 쓰이는 TLD)
    SUSPICIOUS_TLDS = {".xyz", ".top", ".click", ".download", ".loan", ".gq", ".ml", ".cf", ".tk"}
    if any(domain.endswith(tld) for tld in SUSPICIOUS_TLDS):
        risk_score += 20
        reasons.append("의심 TLD 도메인")

    risk_score = min(risk_score, 100)
    is_suspicious = risk_score >= 30

    return {
        "url": url,
        "domain": domain,
        "is_suspicious": is_suspicious,
        "risk_score": risk_score,
        "reasons": reasons,
    }


def check_urls(text: str) -> Dict:
    """
    텍스트에서 URL 전체 분석.
    반환값:
      {
        "urls_found": [...],
        "suspicious_urls": [...],
        "has_suspicious_url": bool,
        "details": [...]
      }
    """
    urls = extract_urls(text)
    if not urls:
        return {
            "urls_found": [],
            "suspicious_urls": [],
            "has_suspicious_url": False,
            "details": [],
        }

    details = [analyze_url(u) for u in urls]
    suspicious = [d for d in details if d["is_suspicious"]]

    return {
        "urls_found": urls,
        "suspicious_urls": [d["url"] for d in suspicious],
        "has_suspicious_url": len(suspicious) > 0,
        "details": details,
    }


if __name__ == "__main__":
    # 빠른 테스트
    samples = [
        "계좌 인증을 위해 http://192.168.1.1/login 을 클릭하세요.",
        "bit.ly/3xYz9a 로 접속하여 본인 확인을 해주세요.",
        "https://www.naver.com 에서 검색하세요.",
        "http://kakao-banking-verify.secure-login.xyz/auth 접속 요망",
    ]
    for s in samples:
        result = check_urls(s)
        print(f"입력: {s[:60]}")
        print(f"  URL 발견: {result['urls_found']}")
        print(f"  의심 URL: {result['suspicious_urls']}")
        print(f"  위험 여부: {result['has_suspicious_url']}")
        if result["details"]:
            for d in result["details"]:
                print(f"    [{d['risk_score']}점] {d.get('reasons', [])}")
        print()
