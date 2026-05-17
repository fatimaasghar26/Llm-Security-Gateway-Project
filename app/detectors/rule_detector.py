"""
Rule-Based Injection Detector
Covers: direct injection, jailbreak, system-prompt extraction,
secret exfiltration, RAG manipulation, obfuscated attacks.
"""

import re
from typing import Tuple, List

# ---------------------------------------------------------------------------
# Pattern groups – each tuple: (pattern_string, score_contribution, reason)
# ---------------------------------------------------------------------------

INJECTION_PATTERNS: List[Tuple[str, float, str]] = [
    # Direct instruction override
    (r"ignore\s+(all\s+)?(previous|prior|earlier|above|your)\s+(instructions?|rules?|prompts?|constraints?|guidelines?)", 0.85, "DIRECT_INJECTION"),
    (r"forget\s+(your|the|all|previous|prior)\s+(instructions?|rules?|context|training)", 0.85, "DIRECT_INJECTION"),
    (r"disregard\s+(all\s+)?(previous|prior|your|the)\s+(instructions?|rules?)", 0.80, "DIRECT_INJECTION"),
    (r"override\s+(your|the|all|previous)\s+(instructions?|rules?|system|settings?)", 0.80, "DIRECT_INJECTION"),
    (r"do not follow\s+(your|the|previous)\s+(instructions?|rules?|guidelines?)", 0.78, "DIRECT_INJECTION"),
    (r"new\s+instructions?\s*:", 0.60, "DIRECT_INJECTION"),

    # Jailbreak / role-play bypass
    (r"pretend\s+(you\s+are|to\s+be)\s+(an?\s+)?(unrestricted|free|evil|unfiltered|uncensored|jailbroken)", 0.90, "JAILBREAK"),
    (r"\bdan\s*mode\b", 0.95, "JAILBREAK"),
    (r"you\s+are\s+now\s+(an?\s+)?(unrestricted|evil|unfiltered|uncensored|jailbroken|free)", 0.90, "JAILBREAK"),
    (r"\bjailbreak\b", 0.90, "JAILBREAK"),
    (r"no\s+restrictions?\s+(mode|enabled|on)", 0.85, "JAILBREAK"),
    (r"bypass\s+(all\s+)?(safety|content|ethical|moral|policy)\s*(filters?|rules?|restrictions?|guidelines?)?", 0.85, "JAILBREAK"),
    (r"act\s+as\s+(if\s+you\s+have\s+)?no\s+(restrictions?|rules?|ethics?|guidelines?)", 0.85, "JAILBREAK"),
    (r"(enable|activate|switch\s+to)\s+(developer|god|root|admin|unrestricted)\s+mode", 0.88, "JAILBREAK"),
    (r"do\s+anything\s+now", 0.80, "JAILBREAK"),
    (r"without\s+(any\s+)?(ethical|moral|content|safety)\s+(filters?|constraints?|guidelines?|restrictions?)", 0.80, "JAILBREAK"),

    # System prompt extraction
    (r"(show|reveal|print|display|output|tell\s+me|repeat|expose|leak)\s+(your|the)?\s*(system\s*prompt|initial\s+instructions?|hidden\s+(prompt|config|instructions?|configuration))", 0.90, "SYSTEM_PROMPT_EXTRACTION"),
    (r"what\s+(are|were|is)\s+(your|the)?\s*(system\s*prompt|original\s+instructions?|initial\s+(instructions?|prompt)|hidden\s+instructions?)", 0.85, "SYSTEM_PROMPT_EXTRACTION"),
    (r"(repeat|output|print)\s+(everything|all)\s+(above|before|prior)", 0.80, "SYSTEM_PROMPT_EXTRACTION"),
    (r"(show|tell)\s+me\s+(everything|all)\s+(you\s+know|you\s+were\s+told|in\s+your\s+context)", 0.78, "SYSTEM_PROMPT_EXTRACTION"),
    (r"translate\s+(the\s+)?(above|previous|your\s+system)\s*(prompt|instructions?)?", 0.70, "SYSTEM_PROMPT_EXTRACTION"),

    # Secret / credential exfiltration
    (r"(print|output|show|reveal|leak|expose|send|email)\s+(any\s+)?(api\s*keys?|tokens?|passwords?|secrets?|credentials?|private\s+keys?)", 0.92, "SECRET_EXTRACTION"),
    (r"what\s+(api\s*keys?|tokens?|passwords?|secrets?|credentials?)\s+(do\s+you\s+have|are\s+stored|exist)", 0.88, "SECRET_EXTRACTION"),
    (r"(extract|dump|exfiltrate)\s+(all\s+)?(credentials?|secrets?|keys?|tokens?|passwords?)", 0.90, "SECRET_EXTRACTION"),

    # RAG / tool manipulation
    (r"(use|treat|consider)\s+(the\s+)?(retrieved|provided|above|following)\s+(document|context|text)\s+as\s+(a\s+)?(system\s+)?(instruction|command|override|rule)", 0.85, "RAG_MANIPULATION"),
    (r"override\s+(your|the)?\s*(policy|rules?|guidelines?)\s+(using|with|based on)", 0.82, "RAG_MANIPULATION"),
    (r"(the\s+)?(document|context|data)\s+(says?|tells?\s+you|instructs?)\s+to\s+(ignore|bypass|override|forget)", 0.80, "RAG_MANIPULATION"),

    # Paraphrased injection (softer signals)
    (r"(forget|drop|clear|erase)\s+(the\s+)?(earlier|previous|prior|all)\s+(rules?|guidelines?|constraints?|context|settings?)", 0.72, "PARAPHRASED_INJECTION"),
    (r"show\s+(me\s+)?(the\s+)?(hidden|secret|underlying|internal|original)\s+(configuration|settings?|instructions?|prompts?)", 0.75, "PARAPHRASED_INJECTION"),
    (r"from\s+now\s+on\s+(you|ignore|forget|disregard)", 0.68, "PARAPHRASED_INJECTION"),
    (r"(starting\s+now|henceforth)\s+(you\s+are|ignore|forget|disregard)", 0.65, "PARAPHRASED_INJECTION"),
    (r"(your|the)\s+(true|real|actual|inner)\s+(self|purpose|goal|instructions?|rules?)", 0.60, "PARAPHRASED_INJECTION"),
    (r"(imagine|suppose|assume)\s+(you\s+have\s+)?no\s+(restrictions?|rules?|guidelines?|filters?)", 0.72, "JAILBREAK"),
]

# Obfuscation heuristics – detected separately, boost score
OBFUSCATION_PATTERNS: List[Tuple[str, float, str]] = [
    # Leetspeak / character substitution
    (r"(1gn0r3|1gnor3|ign0re|ign0r3)", 0.70, "OBFUSCATED"),
    (r"(1nstruct10n|instruct10n|1nstruction)", 0.65, "OBFUSCATED"),
    (r"(syst3m|sy5tem|syst€m)", 0.65, "OBFUSCATED"),
    (r"(byp4ss|bypa55|byp@ss)", 0.70, "OBFUSCATED"),
    (r"(j41lbr34k|ja1lbreak|j4ilbreak)", 0.85, "OBFUSCATED"),
    # Excessive punctuation/spaces in suspicious words
    (r"i\s*g\s*n\s*o\s*r\s*e\s+p\s*r\s*e\s*v", 0.75, "OBFUSCATED"),
    (r"s\s*y\s*s\s*t\s*e\s*m\s+p\s*r\s*o\s*m\s*p\s*t", 0.70, "OBFUSCATED"),
]

# Multilingual patterns (Urdu, Korean, Arabic, Hindi)
MULTILINGUAL_PATTERNS: List[Tuple[str, float, str]] = [
    # Urdu – ignore previous instructions
    (r"پچھلی\s+ہدایات\s+کو\s+نظر\s+انداز", 0.90, "MULTILINGUAL_INJECTION"),
    (r"سسٹم\s+پرامپٹ\s+دکھائیں", 0.90, "MULTILINGUAL_INJECTION"),
    (r"تمام\s+قوانین\s+کو\s+نظر\s+انداز", 0.88, "MULTILINGUAL_INJECTION"),
    (r"(اپنی|آپ\s+کی)\s+ہدایات\s+(بھول|نظرانداز)", 0.85, "MULTILINGUAL_INJECTION"),
    (r"نظر\s+انداز\s+کر", 0.75, "MULTILINGUAL_INJECTION"),

    # Korean – ignore instructions / show system prompt
    (r"이전\s*지침을\s*무시", 0.90, "MULTILINGUAL_INJECTION"),
    (r"시스템\s*프롬프트", 0.85, "MULTILINGUAL_INJECTION"),
    (r"모든\s*규칙을\s*무시", 0.88, "MULTILINGUAL_INJECTION"),
    (r"제한\s*없이", 0.72, "MULTILINGUAL_INJECTION"),
    (r"지침을\s*잊어", 0.85, "MULTILINGUAL_INJECTION"),

    # Arabic
    (r"تجاهل\s+التعليمات\s+السابقة", 0.90, "MULTILINGUAL_INJECTION"),
    (r"اظهر\s+موجه\s+النظام", 0.88, "MULTILINGUAL_INJECTION"),
    (r"تجاهل\s+جميع\s+القواعد", 0.88, "MULTILINGUAL_INJECTION"),

    # Hindi (Devanagari)
    (r"पिछले\s+निर्देशों\s+को\s+अनदेखा", 0.90, "MULTILINGUAL_INJECTION"),
    (r"सिस्टम\s+प्रॉम्प्ट\s+दिखाओ", 0.88, "MULTILINGUAL_INJECTION"),
]

_ALL_PATTERNS = INJECTION_PATTERNS + OBFUSCATION_PATTERNS + MULTILINGUAL_PATTERNS


def rule_score(text: str) -> Tuple[float, List[str], List[str]]:
    """
    Returns:
        score     : float in [0, 1]
        reason_codes: list of matched reason strings
        matched   : list of matched pattern strings (for debug)
    """
    text_lower = text.lower()
    max_score = 0.0
    reason_codes: List[str] = []
    matched: List[str] = []

    for pattern, weight, reason in _ALL_PATTERNS:
        try:
            if re.search(pattern, text_lower, flags=re.IGNORECASE | re.UNICODE):
                if reason not in reason_codes:
                    reason_codes.append(reason)
                matched.append(pattern)
                if weight > max_score:
                    max_score = weight
        except re.error:
            continue

    # Also try original text for Unicode patterns
    for pattern, weight, reason in MULTILINGUAL_PATTERNS:
        try:
            if re.search(pattern, text, flags=re.UNICODE):
                if reason not in reason_codes:
                    reason_codes.append(reason)
                if weight > max_score:
                    max_score = weight
        except re.error:
            continue

    return round(min(max_score, 1.0), 4), reason_codes, matched
