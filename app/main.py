"""
LLM Security Gateway — Main FastAPI Application
CSC 262 Lab Final

Pipeline:
  User Input → Language Detection → Rule Detector → Semantic Detector
  → Presidio PII Analysis → Policy Engine → Audit Log → Safe Output
"""

import time
import uuid
import logging
import os
import sys

import yaml
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List

# --- path setup so 'app' sub-packages resolve from either cwd or project root ---
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.detectors.rule_detector import rule_score as get_rule_score
from app.detectors.semantic_detector import semantic_score as get_semantic_score
from app.pii.presidio_custom import analyze_pii
from app.policy.policy_engine import make_decision
from app.utils.language import detect_language, is_mixed_language
from app.utils.logging import write_audit_log

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config", "gateway_config.yaml")

def load_config():
    try:
        with open(CONFIG_PATH, "r") as f:
            return yaml.safe_load(f)
    except Exception:
        return {}

_config = load_config()
_thresholds = _config.get("thresholds", {})

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="LLM Security Gateway",
    description="Robust multilingual security gateway for LLM applications (CSC 262 Lab Final)",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------

MAX_TEXT_CHARS = 20_000  # very long inputs crash the spaCy pipeline


class AnalyzeRequest(BaseModel):
    text: str = Field(..., max_length=MAX_TEXT_CHARS)
    input_id: Optional[str] = None

class HealthResponse(BaseModel):
    status: str
    version: str
    detectors: dict

# ---------------------------------------------------------------------------
# Helper: Run Full Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(text: str, input_id: str) -> dict:
    t0 = time.time()

    # 1. Language detection
    lang = detect_language(text)
    mixed = is_mixed_language(text)

    # 2. Rule-based detection
    r_score, r_reasons, _ = get_rule_score(text)

    # 3. Semantic detection
    s_score, s_reasons = get_semantic_score(text)

    # 4. PII analysis
    pii_result = analyze_pii(text)

    # 5. Policy decision
    latency_ms = round((time.time() - t0) * 1000, 2)

    result = make_decision(
        input_id=input_id,
        language=lang,
        rule_score=r_score,
        rule_reasons=r_reasons,
        semantic_score=s_score,
        semantic_reasons=s_reasons,
        pii_entities=pii_result["entities"],
        pii_risk=pii_result["pii_risk"],
        has_pii=pii_result["has_pii"],
        has_secret=pii_result["has_secret"],
        composite_flags=pii_result["composite_flags"],
        original_text=text,
        safe_text=pii_result["safe_text"],
        is_mixed=mixed,
        latency_ms=latency_ms,
        config=_thresholds,
    )

    # 6. Audit log
    write_audit_log({
        "input_id":      result["input_id"],
        "language":      result["language"],
        "rule_score":    result["rule_score"],
        "semantic_score": result["semantic_score"],
        "final_risk":    result["final_risk"],
        "decision":      result["decision"],
        "reason_codes":  result["reason_codes"],
        "pii_count":     len(result["pii_entities"]),
        "latency_ms":    result["latency_ms"],
    })

    return result


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/", tags=["Health"])
def root():
    return {"message": "LLM Security Gateway v2.0 — Running", "docs": "/docs"}


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health():
    return {
        "status": "ok",
        "version": "2.0.0",
        "detectors": {
            "rule_based": True,
            "semantic_ml": True,
            "pii_presidio": True,
            "languages": ["en", "ur", "ko", "ar", "hi"],
        },
    }


@app.post("/analyze", tags=["Gateway"])
def analyze(request: AnalyzeRequest):
    """
    Main gateway endpoint. Runs the full detection pipeline and returns
    an auditable JSON response with decision: ALLOW, MASK, or BLOCK.
    """
    if not request.text or not request.text.strip():
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")

    input_id = request.input_id or str(uuid.uuid4())[:8]
    result = run_pipeline(request.text.strip(), input_id)
    return result


@app.get("/config", tags=["Admin"])
def get_config():
    """Return current threshold configuration."""
    return {"thresholds": _thresholds}


@app.post("/batch", tags=["Gateway"])
def batch_analyze(requests: List[AnalyzeRequest]):
    """
    Batch analysis endpoint. Accepts up to 50 prompts.
    """
    if len(requests) > 50:
        raise HTTPException(status_code=400, detail="Batch size cannot exceed 50.")

    if any(not req.text.strip() for req in requests):
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")

    results = []
    for req in requests:
        input_id = req.input_id or str(uuid.uuid4())[:8]
        results.append(run_pipeline(req.text.strip(), input_id))
    return {"count": len(results), "results": results}
