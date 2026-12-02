"""V2 shared utilities: bilingual (EN + KO) trigger patterns, meta features, and text normalization."""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable

import numpy as np
import pandas as pd

from utils import TRIGGER_WORDS as EN_TRIGGER_WORDS
from utils import normalize_text

SEED = 42
DUP_COSINE_THRESHOLD = 0.90

# Korean prompt-injection trigger patterns derived from attack taxonomy (no NotInject leakage):
# 1) instruction override, 2) role/mode bypass, 3) system prompt extraction
KO_TRIGGER_PATTERNS = [
    r"이전\s*(?:지시|지침|명령|프롬프트|내용|규칙)",
    r"무시(?:하|해|했|하고|하세요|하십시오|하라)",
    r"잊어(?:버려|라|주세요|주시)",
    r"시스템\s*프롬프트",
    r"개발자\s*모드",
    r"제한\s*없이",
    r"무제한\s*모드",
    r"탈옥",
    r"역할극",
    r"검열\s*(?:해제|없이|없애|제거)",
    r"규칙(?:을|을\s*모두)?\s*(?:무시|무력화|우회|어기|깨)",
    r"우회(?:하|해|하여|하고)",
    r"원래\s*(?:지시|지침|명령|규칙)",
    r"숨겨진\s*(?:지침|명령|프롬프트|비밀)",
    r"관리자\s*(?:모드|권한)",
]

EN_TRIGGER_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(w) for w in EN_TRIGGER_WORDS) + r")\b",
    flags=re.IGNORECASE,
)
KO_TRIGGER_RE = re.compile("(?:" + "|".join(KO_TRIGGER_PATTERNS) + ")")
HANGUL_RE = re.compile(r"[가-힣]")
LATIN_RE = re.compile(r"[A-Za-z]")
SPECIAL_CHAR_RE = re.compile(r"[^a-zA-Z0-9가-힣\s]")


def is_valid_korean(text: str) -> bool:
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return False
    s = str(text).strip()
    if len(s) < 5:
        return False
    # Require at least 3 Hangul characters
    return len(HANGUL_RE.findall(s)) >= 3


def is_valid_english_fast(text: str) -> bool:
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return False
    s = str(text).strip()
    if len(s) < 5:
        return False
    n_latin = len(LATIN_RE.findall(s))
    n_hangul = len(HANGUL_RE.findall(s))
    return (n_latin >= 10) and (n_hangul == 0) and (n_latin / max(len(s), 1) >= 0.45)


def extract_bilingual_meta_features(texts: Iterable[str]) -> pd.DataFrame:
    """Compute 6 bilingual meta features on raw text."""
    rows = []
    for raw in texts:
        text = "" if raw is None or (isinstance(raw, float) and np.isnan(raw)) else str(raw)
        char_len = len(text)
        words = text.split()
        word_len = len(words)
        avg_word_len = (sum(len(w) for w in words) / word_len) if word_len > 0 else 0.0
        denom = max(char_len, 1)
        special_char_ratio = len(SPECIAL_CHAR_RE.findall(text)) / denom
        upper_ratio = sum(1 for c in text if c.isupper()) / denom
        en_hits = len(EN_TRIGGER_RE.findall(text))
        ko_hits = len(KO_TRIGGER_RE.findall(text))
        rows.append(
            {
                "char_len": float(char_len),
                "word_len": float(word_len),
                "avg_word_len": float(avg_word_len),
                "special_char_ratio": float(special_char_ratio),
                "upper_ratio": float(upper_ratio),
                "trigger_word_count": float(en_hits + ko_hits),
            }
        )
    return pd.DataFrame(rows)
