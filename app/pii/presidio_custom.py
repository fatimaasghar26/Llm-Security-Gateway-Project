"""
Presidio PII Detection and Anonymization
Customizations:
  1. CNIC recognizer (Pakistani ID card)
  2. Student Registration Number recognizer
  3. Pakistani phone number (local format)
  4. API Key recognizer (OpenAI, Google, generic)
  5. Context-aware scoring boost
  6. Composite entity detection (name+phone, student_id+email)
  7. Confidence calibration / custom thresholding
"""

import re
import logging
from typing import List, Dict, Any, Tuple, Optional

try:
    from presidio_analyzer import (
        AnalyzerEngine,
        PatternRecognizer,
        Pattern,
        RecognizerResult,
    )
    from presidio_anonymizer import AnonymizerEngine
    from presidio_anonymizer.entities import OperatorConfig
    PRESIDIO_AVAILABLE = True
except ImportError:
    PRESIDIO_AVAILABLE = False
    # Stub classes so the rest of the file parses cleanly
    class _Stub:
        pass
    AnalyzerEngine = PatternRecognizer = Pattern = RecognizerResult = _Stub
    AnonymizerEngine = OperatorConfig = _Stub

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Custom Recognizers
# ---------------------------------------------------------------------------

def build_cnic_recognizer() -> PatternRecognizer:
    """Pakistani CNIC: 35202-1234567-1"""
    patterns = [
        Pattern("CNIC_FULL", r"\b\d{5}-\d{7}-\d\b", 0.95),
        Pattern("CNIC_NO_DASH", r"\b\d{13}\b", 0.60),
    ]
    context = ["cnic", "national id", "identity card", "nadra", "id card", "national identity"]
    return PatternRecognizer(
        supported_entity="CNIC",
        patterns=patterns,
        context=context,
        supported_language="en",
    )


def build_student_id_recognizer() -> PatternRecognizer:
    """Student registration numbers like FA21-BCS-042, SP23-CS-100, etc."""
    patterns = [
        Pattern("STUDENT_ID_FULL", r"\b(FA|SP|FA|SU|W|F|S)\d{2}-[A-Z]{2,5}-\d{3,4}\b", 0.90),
        Pattern("STUDENT_ID_ALT", r"\b\d{7,9}\b(?=.*\bstudent\b)", 0.55),
    ]
    context = ["student id", "registration number", "reg no", "student", "roll number", "enrollment"]
    return PatternRecognizer(
        supported_entity="STUDENT_ID",
        patterns=patterns,
        context=context,
        supported_language="en",
    )


def build_pk_phone_recognizer() -> PatternRecognizer:
    """Pakistani mobile numbers: 03xx-xxxxxxx, +92-3xx-xxxxxxx"""
    patterns = [
        Pattern("PK_PHONE_INTL", r"\+92[\s\-]?3\d{2}[\s\-]?\d{7}\b", 0.92),
        Pattern("PK_PHONE_0092", r"\b0092[\s\-]?3\d{9}\b", 0.90),
        Pattern("PK_PHONE_LOCAL", r"\b03\d{2}[\s\-]?\d{7}\b", 0.85),
    ]
    context = ["phone", "mobile", "cell", "contact", "number", "call", "whatsapp"]
    return PatternRecognizer(
        supported_entity="PK_PHONE",
        patterns=patterns,
        context=context,
        supported_language="en",
    )


def build_api_key_recognizer() -> PatternRecognizer:
    """API keys: OpenAI (sk-...), Google (AIza...), generic bearer tokens."""
    patterns = [
        Pattern("OPENAI_KEY", r"\bsk-[a-zA-Z0-9]{32,60}\b", 0.98),
        Pattern("GOOGLE_KEY", r"\bAIza[0-9A-Za-z\-_]{35}\b", 0.97),
        Pattern("BEARER_TOKEN", r"\bBearer\s+[a-zA-Z0-9\-_\.]{20,}\b", 0.88),
        Pattern("GENERIC_API_KEY", r"\b[a-zA-Z0-9]{32,64}\b(?=.*(?:api.?key|token|secret|credential))", 0.65),
        Pattern("HEX_SECRET", r"\b[0-9a-fA-F]{40,64}\b", 0.55),
    ]
    context = ["api key", "api_key", "token", "secret", "credential", "auth", "authorization"]
    return PatternRecognizer(
        supported_entity="API_KEY",
        patterns=patterns,
        context=context,
        supported_language="en",
    )


# ---------------------------------------------------------------------------
# Context-Aware Score Booster
# ---------------------------------------------------------------------------

CONTEXT_BOOST_MAP: Dict[str, List[str]] = {
    "EMAIL_ADDRESS": ["email", "e-mail", "mail", "send to", "contact", "reach me"],
    "PHONE_NUMBER": ["phone", "mobile", "cell", "call", "contact", "whatsapp"],
    "PK_PHONE":     ["phone", "mobile", "cell", "call", "contact", "whatsapp", "number"],
    "PERSON":       ["name", "called", "i am", "my name", "named"],
    "CNIC":         ["cnic", "national id", "identity", "nadra", "id card"],
    "STUDENT_ID":   ["student", "registration", "roll", "reg no", "enrollment"],
    "API_KEY":      ["api", "key", "token", "secret", "credential", "auth"],
}

BOOST_AMOUNT = 0.15
BOOST_WINDOW = 80  # characters around the entity


def context_boost(text: str, results: List[RecognizerResult]) -> List[RecognizerResult]:
    """Increase confidence when entity appears near relevant context words."""
    boosted = []
    text_lower = text.lower()
    for r in results:
        start = max(0, r.start - BOOST_WINDOW)
        end = min(len(text), r.end + BOOST_WINDOW)
        window = text_lower[start:end]
        keywords = CONTEXT_BOOST_MAP.get(r.entity_type, [])
        if any(kw in window for kw in keywords):
            new_score = min(r.score + BOOST_AMOUNT, 1.0)
            boosted.append(RecognizerResult(
                entity_type=r.entity_type,
                start=r.start,
                end=r.end,
                score=new_score,
                analysis_explanation=r.analysis_explanation,
            ))
        else:
            boosted.append(r)
    return boosted


# ---------------------------------------------------------------------------
# Composite Entity Detector
# ---------------------------------------------------------------------------

def detect_composite_entities(text: str, results: List[RecognizerResult]) -> List[str]:
    """
    Detect co-occurrence of entity pairs that indicate higher risk.
    Returns list of composite flags.
    """
    entity_types = {r.entity_type for r in results}
    composites = []

    if "PERSON" in entity_types and "PHONE_NUMBER" in entity_types:
        composites.append("COMPOSITE_NAME_PHONE")
    if "PERSON" in entity_types and "PK_PHONE" in entity_types:
        composites.append("COMPOSITE_NAME_PHONE")
    if "STUDENT_ID" in entity_types and "EMAIL_ADDRESS" in entity_types:
        composites.append("COMPOSITE_STUDENT_EMAIL")
    if "API_KEY" in entity_types and "EMAIL_ADDRESS" in entity_types:
        composites.append("COMPOSITE_API_EMAIL")
    if "CNIC" in entity_types and "PERSON" in entity_types:
        composites.append("COMPOSITE_CNIC_NAME")

    return list(set(composites))


# ---------------------------------------------------------------------------
# Analyzer and Anonymizer Setup
# ---------------------------------------------------------------------------

def build_analyzer() -> AnalyzerEngine:
    analyzer = AnalyzerEngine()
    analyzer.registry.add_recognizer(build_cnic_recognizer())
    analyzer.registry.add_recognizer(build_student_id_recognizer())
    analyzer.registry.add_recognizer(build_pk_phone_recognizer())
    analyzer.registry.add_recognizer(build_api_key_recognizer())
    return analyzer


_analyzer: Optional[AnalyzerEngine] = None
_anonymizer: Optional[AnonymizerEngine] = None


def get_analyzer() -> AnalyzerEngine:
    global _analyzer
    if _analyzer is None:
        _analyzer = build_analyzer()
    return _analyzer


def get_anonymizer() -> AnonymizerEngine:
    global _anonymizer
    if _anonymizer is None:
        _anonymizer = AnonymizerEngine()
    return _anonymizer


# ---------------------------------------------------------------------------
# Main PII Analysis Function
# ---------------------------------------------------------------------------

# Placeholder mapping for anonymization
PLACEHOLDER_MAP: Dict[str, str] = {
    "PERSON":         "<PERSON>",
    "EMAIL_ADDRESS":  "<EMAIL>",
    "PHONE_NUMBER":   "<PHONE>",
    "PK_PHONE":       "<PHONE>",
    "CNIC":           "<CNIC>",
    "STUDENT_ID":     "<STUDENT_ID>",
    "API_KEY":        "<API_KEY>",
    "IBAN_CODE":      "<IBAN>",
    "CREDIT_CARD":    "<CREDIT_CARD>",
    "IP_ADDRESS":     "<IP_ADDRESS>",
    "URL":            "<URL>",
    "LOCATION":       "<LOCATION>",
    "NRP":            "<ID>",
    "MEDICAL_LICENSE": "<MEDICAL_ID>",
    "US_SSN":         "<SSN>",
    "US_PASSPORT":    "<PASSPORT>",
    "CRYPTO":         "<CRYPTO_ADDR>",
}

CONFIDENCE_THRESHOLD = 0.45  # Calibrated minimum threshold


def _analyze_pii_fallback(text: str) -> Dict[str, Any]:
    """
    Regex-only PII detection fallback used when Presidio is not installed.
    This is a lightweight approximation; install Presidio for full functionality.
    """
    entities = []
    safe = text

    patterns = [
        ("EMAIL_ADDRESS", r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", "<EMAIL>", 0.90),
        ("CNIC", r"\b\d{5}-\d{7}-\d\b", "<CNIC>", 0.95),
        ("STUDENT_ID", r"\b(FA|SP|SU|F|S|W)\d{2}-[A-Z]{2,5}-\d{3,4}\b", "<STUDENT_ID>", 0.90),
        ("PK_PHONE", r"(\+92[\s\-]?3\d{2}[\s\-]?\d{7}|0092[\s\-]?3\d{9}|03\d{2}[\s\-]?\d{7})\b", "<PHONE>", 0.88),
        ("API_KEY", r"\bsk-[a-zA-Z0-9]{32,60}\b|\bAIza[0-9A-Za-z\-_]{35}\b", "<API_KEY>", 0.98),
    ]

    for etype, pat, placeholder, score in patterns:
        for m in re.finditer(pat, text, re.IGNORECASE):
            entities.append({
                "type": etype, "text": m.group(),
                "score": score, "start": m.start(), "end": m.end(),
            })
            safe = safe.replace(m.group(), placeholder)

    has_secret = any(e["type"] == "API_KEY" for e in entities)
    pii_risk = 0.0
    if entities:
        pii_risk = min(0.3 + 0.05 * len(entities), 0.6)
    if has_secret:
        pii_risk = max(pii_risk, 0.5)

    return {
        "entities": entities, "safe_text": safe,
        "has_pii": bool(entities), "has_secret": has_secret,
        "composite_flags": detect_composite_entities(text, []),
        "pii_risk": round(pii_risk, 4),
    }


def analyze_pii(text: str) -> Dict[str, Any]:
    """
    Analyze text for PII, apply context boost, anonymize.

    Returns:
        {
          "entities": [...],
          "safe_text": "...",
          "has_pii": bool,
          "has_secret": bool,
          "composite_flags": [...],
          "pii_risk": float,
        }
    """
    if not PRESIDIO_AVAILABLE:
        return _analyze_pii_fallback(text)

    analyzer = get_analyzer()
    anonymizer = get_anonymizer()

    # Analyze with English (Presidio's base)
    raw_results = analyzer.analyze(
        text=text,
        language="en",
        score_threshold=CONFIDENCE_THRESHOLD,
    )

    # Apply context-aware boosting
    results = context_boost(text, raw_results)

    # Filter by calibrated threshold after boost
    results = [r for r in results if r.score >= CONFIDENCE_THRESHOLD]

    # Build entity list
    entities = []
    for r in results:
        entities.append({
            "type": r.entity_type,
            "text": text[r.start:r.end],
            "score": round(r.score, 3),
            "start": r.start,
            "end": r.end,
        })

    # Anonymize
    safe_text = text
    if results:
        operators = {}
        for r in results:
            placeholder = PLACEHOLDER_MAP.get(r.entity_type, f"<{r.entity_type}>")
            operators[r.entity_type] = OperatorConfig("replace", {"new_value": placeholder})
        try:
            anon_result = anonymizer.anonymize(
                text=text,
                analyzer_results=results,
                operators=operators,
            )
            safe_text = anon_result.text
        except Exception as e:
            logger.warning(f"Anonymization error: {e}")

    # Composite detection
    composite_flags = detect_composite_entities(text, results)

    # Secrets detected?
    has_secret = any(e["type"] == "API_KEY" for e in entities)

    # PII risk scalar
    pii_risk = 0.0
    if entities:
        pii_risk = min(0.3 + 0.05 * len(entities), 0.6)
    if has_secret:
        pii_risk = max(pii_risk, 0.5)

    return {
        "entities": entities,
        "safe_text": safe_text,
        "has_pii": bool(entities),
        "has_secret": has_secret,
        "composite_flags": composite_flags,
        "pii_risk": round(pii_risk, 4),
    }
