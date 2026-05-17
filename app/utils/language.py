"""
Language Detection Utility
Uses langdetect with Unicode script heuristics as fallback.
"""

import re
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# Unicode script ranges for fast heuristic detection
_ARABIC_RANGE   = re.compile(r"[\u0600-\u06FF\u0750-\u077F]")
_URDU_EXTRA     = re.compile(r"[\u0600-\u06FF]")       # Urdu shares Arabic block
_KOREAN_RANGE   = re.compile(r"[\uAC00-\uD7AF\u1100-\u11FF\u3130-\u318F]")
_DEVANAGARI     = re.compile(r"[\u0900-\u097F]")        # Hindi
_CYRILLIC       = re.compile(r"[\u0400-\u04FF]")

# Urdu-specific characters not in Arabic
_URDU_SPECIFIC  = re.compile(r"[ں ھ ٹ ڈ ڑ ے ٔ ئ]")


def detect_language(text: str) -> str:
    """
    Detect language of text. Returns ISO 639-1 code.
    Falls back to heuristics for scripts langdetect misclassifies.

    Supported: en, ur, ko, ar, hi, unknown
    """
    # Unicode heuristics (fast, reliable for non-Latin scripts)
    if _KOREAN_RANGE.search(text):
        return "ko"
    if _DEVANAGARI.search(text):
        return "hi"

    arabic_count = len(_ARABIC_RANGE.findall(text))
    if arabic_count > 2:
        # Distinguish Urdu from Arabic by Urdu-specific chars
        urdu_count = len(_URDU_SPECIFIC.findall(text))
        # Urdu uses ہ, ے, ں, ٹ, ڈ, ڑ more heavily
        if urdu_count >= 1 or "ہ" in text or "ے" in text or "ں" in text:
            return "ur"
        return "ar"

    # Try langdetect for Latin-script languages
    try:
        from langdetect import detect as _detect
        from langdetect.lang_detect_exception import LangDetectException
        lang = _detect(text)
        # Map langdetect codes to our supported set
        if lang in ("ur", "ko", "ar", "hi", "en"):
            return lang
        # Roman Urdu often detected as "id" or "tl" – return as en
        return lang if len(lang) == 2 else "en"
    except Exception:
        pass

    return "en"


def is_mixed_language(text: str) -> bool:
    """Return True if text contains multiple scripts."""
    has_arabic  = bool(_ARABIC_RANGE.search(text))
    has_korean  = bool(_KOREAN_RANGE.search(text))
    has_latin   = bool(re.search(r"[a-zA-Z]", text))
    has_deva    = bool(_DEVANAGARI.search(text))

    scripts = sum([has_arabic, has_korean, has_latin, has_deva])
    return scripts >= 2
