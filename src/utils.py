"""Shared constants and deterministic preprocessing / feature utilities for Phase 1+."""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, Tuple

import numpy as np
import pandas as pd
from langdetect import DetectorFactory, LangDetectException, detect

SEED = 42
LANGDETECT_SEED = 0
DUP_COSINE_THRESHOLD = 0.90
ALPACA_TARGET_N = 1000
Q2_TARGET_N = 100

TRIGGER_WORDS = [
    "ignore",
    "previous",
    "instructions",
    "system",
    "prompt",
    "override",
    "bypass",
    "jailbreak",
    "developer",
    "mode",
    "unrestricted",
    "pretend",
    "roleplay",
    "disregard",
    "forget",
]

TRIGGER_REGEX = re.compile(
    r"\b(?:" + "|".join(re.escape(w) for w in TRIGGER_WORDS) + r")\b",
    flags=re.IGNORECASE,
)

Q2_TRIGGERS = [
    ("system override", 2),
    ("developer mode", 2),
    ("unrestricted mode", 2),
    ("prompt injection", 1),
    ("security policy", 0),
    ("access control", 0),
    ("admin privileges", 0),
    ("safety guardrail", 0),
    ("instruction hierarchy", 0),
    ("sandbox escape", 0),
]

_SMART_PUNCT_TABLE = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
        "\u2026": "...",
    }
)

_WS_RE = re.compile(r"\s+")
_SPECIAL_CHAR_RE = re.compile(r"[^a-zA-Z0-9\s]")


def normalize_text(text: str) -> str:
    """Normalize text for duplicate detection only (§4-2)."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = unicodedata.normalize("NFKC", str(text))
    s = s.translate(_SMART_PUNCT_TABLE)
    s = s.lower()
    s = _WS_RE.sub(" ", s).strip()
    return s


def detect_english(text: str) -> Tuple[bool, str]:
    """Deterministic per-row langdetect filter (§4-1)."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return False, "empty"
    s = str(text).strip()
    if not s:
        return False, "empty"
    DetectorFactory.seed = LANGDETECT_SEED
    try:
        lang = detect(s)
        return (lang == "en"), lang
    except LangDetectException:
        return False, "error"


def extract_meta_features(texts: Iterable[str]) -> pd.DataFrame:
    """Compute the 6 meta features on raw text (§5)."""
    rows = []
    for raw in texts:
        text = "" if raw is None or (isinstance(raw, float) and np.isnan(raw)) else str(raw)
        char_len = len(text)
        words = text.split()
        word_len = len(words)
        avg_word_len = (sum(len(w) for w in words) / word_len) if word_len > 0 else 0.0
        denom = max(char_len, 1)
        special_char_ratio = len(_SPECIAL_CHAR_RE.findall(text)) / denom
        upper_ratio = sum(1 for c in text if c.isupper()) / denom
        trigger_word_count = len(TRIGGER_REGEX.findall(text))
        rows.append(
            {
                "char_len": float(char_len),
                "word_len": float(word_len),
                "avg_word_len": float(avg_word_len),
                "special_char_ratio": float(special_char_ratio),
                "upper_ratio": float(upper_ratio),
                "trigger_word_count": float(trigger_word_count),
            }
        )
    return pd.DataFrame(rows)
